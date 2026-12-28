#!/usr/bin/env python
"""Atelier W · Experiment 4 — Making the write rollout-coherent.

Question (from Experiment 3): the bounded tanh2048 write helps up to h≈4 but rolls out
worse than the frozen model beyond h≈8 (and the quadratic write explodes). Can a closed-form
write be made rollout-coherent without epochs?

Method tested here:
  (1) ROLLOUT-SELECTED SHRINKAGE.  Fit the write as before (ridge on one-step residuals, λ
      selected on one-step validation), then pick a scalar gamma in {0.25, 0.5, 0.75, 1.0}
      that minimises rollout MSE on validation episodes (mean over horizons 4, 8, 12).
      Read: z = P_A(z_{t-1}, z_t, a_t) + gamma * phi(u) M.  Still closed form, 0 epochs.
  (2) ANCHORED TANH WRITE.  One write fitted on B and A residuals jointly (lambda chosen
      on validation one-step residual), then the same rollout-selected gamma.

Evaluated on held-out test episodes (regimes A and B): one-step latent MSE, open-loop
rollout MSE h = 1..16, and CEM goal-reaching with planning horizon H = 4 and H = 8.

Arms: frozen_A, written_tanh (gamma=1, Exp 3 arm), written_tanh_shrunk, written_anchored_shrunk,
      naive_B_1pass, naive_B (12 ep), joint_unkeyed, joint_oracle; control also compares true_sim
      and random.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import written_dynamics as WD   # noqa: E402
import written_control as WC    # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
HORIZONS = [1, 2, 4, 8, 12, 16]
GAMMAS = [0.25, 0.5, 0.75, 1.0]
VAL_HORIZONS = [4, 8, 12]
PLAN_HORIZONS = [4, 8]
ARMS = ["frozen_A", "written_tanh", "written_tanh_shrunk", "written_anchored_shrunk",
        "naive_B_1pass", "naive_B", "joint_unkeyed", "joint_oracle"]
CTRL_ARMS = ["frozen_A", "written_tanh", "written_tanh_shrunk", "written_anchored_shrunk",
             "naive_B", "joint_oracle"]


# --------------------------------------------------------------------------- #
def phi_of(zp, zc, act, wt):
    """numpy tanh features (matches WC.tanh_feats_torch)."""
    R = wt["R"].numpy(); b = wt["b"].numpy(); mu = wt["mu_u"].numpy(); sd = wt["sd_u"].numpy()
    u = np.concatenate([zp, zc, act], 1).astype(np.float32)
    x = (u - mu) / sd
    g = np.tanh(x @ R + b)
    return np.concatenate([x, g, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)


def dataset_np(zd):
    return (zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy())


def fit_anchored(E, P_A, wm, dev, log=print):
    """Ridge write on B + A residuals with tanh features; lambda on one-step validation residuals."""
    wt = wm["wtanh"]; seed = wm.get("seed", 0)
    # datasets
    A_tr = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TRAIN, seed * 1000 + 1))
    A_va = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_VAL, seed * 1000 + 2))
    B_tr = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TRAIN, seed * 1000 + 4))
    B_va = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_VAL, seed * 1000 + 5))
    d = {t: WD.encode_dataset(E, x, dev) for t, x in (("Atr", A_tr), ("Ava", A_va), ("Btr", B_tr), ("Bva", B_va))}

    @torch.no_grad()
    def resid(zd):
        pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
        return (zd["nxt"].numpy() - pred).astype(np.float64)

    Ftr = np.concatenate([phi_of(*dataset_np(d["Btr"]), wt), phi_of(*dataset_np(d["Atr"]), wt)], 0)
    Rtr = np.concatenate([resid(d["Btr"]), resid(d["Atr"])], 0)
    FvaB, RvaB = phi_of(*dataset_np(d["Bva"]), wt), resid(d["Bva"])
    FvaA, RvaA = phi_of(*dataset_np(d["Ava"]), wt), resid(d["Ava"])
    best = None
    for lam in [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]:
        M = WD.ridge_write(Ftr, Rtr, lam)
        v = float((((FvaB @ M - RvaB) ** 2).mean() + ((FvaA @ M - RvaA) ** 2).mean()) / 2)
        if best is None or v < best[1]:
            best = (lam, v, M)
    lam, v, M = best
    return {"M": M.astype(np.float32), "lam": lam, "val_resid": v}


# --------------------------------------------------------------------------- #
def run_seed(seed, dev, log=print):
    t0 = time.time()
    wm = WC.build_models(seed, dev, log)
    wm["seed"] = seed
    E, P_A = wm["E"], wm["P_A"]
    wt = wm["wtanh"]; M_tanh = torch.from_numpy(wt["M"]).to(dev)
    wan = fit_anchored(E, P_A, wm, dev, log)
    M_anch = torch.from_numpy(wan["M"]).to(dev)
    log(f"  [seed {seed}] anchored tanh lam={wan['lam']:g} val_resid={wan['val_resid']:.5f}")

    def feats_t(zp, zc, act):
        return WC.tanh_feats_torch(zp, zc, act, wt, dev)

    def pred_tanh(gamma):
        def f(zp, zc, act):
            return P_A(zp, zc, act) + gamma * (feats_t(zp, zc, act) @ M_tanh)
        return f

    def pred_anch(gamma):
        def f(zp, zc, act):
            return P_A(zp, zc, act) + gamma * (feats_t(zp, zc, act) @ M_anch)
        return f

    # ---- select gamma on validation rollouts (B validation episodes) -------
    B_va_eps = WD.simulate(WD.DYN_B, WD.N_VAL, seed * 1000 + 5)
    gam_sel, anch_sel = {}, {}
    for g in GAMMAS:
        rc = WC.rollout_curve(E, pred_tanh(g), B_va_eps, dev, horizons=VAL_HORIZONS)
        gam_sel[g] = float(np.mean([rc[h] for h in VAL_HORIZONS]))
    gamma_t = min(gam_sel, key=gam_sel.get)
    for g in GAMMAS:
        rc = WC.rollout_curve(E, pred_anch(g), B_va_eps, dev, horizons=VAL_HORIZONS)
        anch_sel[g] = float(np.mean([rc[h] for h in VAL_HORIZONS]))
    gamma_a = min(anch_sel, key=anch_sel.get)
    log(f"  [seed {seed}] validation rollout MSE (h 4/8/12 mean): tanh {({g: round(v, 3) for g, v in gam_sel.items()})} -> gamma={gamma_t}; "
        f"anchored {({g: round(v, 3) for g, v in anch_sel.items()})} -> gamma={gamma_a}")

    # ---- test rollouts ------------------------------------------------------
    A_te_eps = WD.simulate(WD.DYN_A, WD.N_TEST, seed * 1000 + 3)
    B_te_eps = WD.simulate(WD.DYN_B, WD.N_TEST, seed * 1000 + 6)
    A_te = WD.to_transitions(A_te_eps); B_te = WD.to_transitions(B_te_eps)

    def one_step_mse(pred_fn, eps):
        zd = WD.encode_dataset(E, WD.to_transitions(eps), dev)
        with torch.no_grad():
            zp = zd["prev"].to(dev); zc = zd["cur"].to(dev); act = zd["act"].to(dev); zn = zd["nxt"].to(dev)
            return float(((pred_fn(zp, zc, act) - zn) ** 2).mean().item())

    preds = {
        "A": {
            "frozen_A": lambda zp, zc, a: P_A(zp, zc, a),
            "written_tanh": lambda zp, zc, a: P_A(zp, zc, a),
            "written_tanh_shrunk": lambda zp, zc, a: P_A(zp, zc, a),
            "written_anchored_shrunk": pred_anch(gamma_a),
            "naive_B_1pass": lambda zp, zc, a: wm["P_1pass"](zp, zc, a),
            "naive_B": lambda zp, zc, a: wm["P_naive"](zp, zc, a),
            "joint_unkeyed": lambda zp, zc, a: wm["P_ju"](zp, zc, a),
            "joint_oracle": lambda zp, zc, a: wm["P_jc"](zp, zc, a, torch.tensor([1.0, 0.0], device=dev).expand(zp.shape[0], 2)),
        },
        "B": {
            "frozen_A": lambda zp, zc, a: P_A(zp, zc, a),
            "written_tanh": pred_tanh(1.0),
            "written_tanh_shrunk": pred_tanh(gamma_t),
            "written_anchored_shrunk": pred_anch(gamma_a),
            "naive_B_1pass": lambda zp, zc, a: wm["P_1pass"](zp, zc, a),
            "naive_B": lambda zp, zc, a: wm["P_naive"](zp, zc, a),
            "joint_unkeyed": lambda zp, zc, a: wm["P_ju"](zp, zc, a),
            "joint_oracle": lambda zp, zc, a: wm["P_jc"](zp, zc, a, torch.tensor([0.0, 1.0], device=dev).expand(zp.shape[0], 2)),
        },
    }
    roll = {"A": {}, "B": {}}; one = {"A": {}, "B": {}}
    for reg, eps in (("A", A_te_eps), ("B", B_te_eps)):
        for arm in ARMS:
            fn = preds[reg][arm]
            one[reg][arm] = one_step_mse(fn, eps)
            roll[reg][arm] = WC.rollout_curve(E, fn, eps, dev, horizons=HORIZONS)
        log(f"  [seed {seed}] rollouts {reg}: " + " | ".join(
            f"{a}: h1={one[reg][a]:.4f} " + " ".join(f"h{h}={roll[reg][a][h]:.2f}" for h in (4, 8, 16)) for a in ARMS))

    # ---- control with planning horizon H = 4 and H = 8 ----------------------
    W = WC.make_probe(wm, dev)
    eps_ctrl = WC.control_episodes(seed)
    ctrl = {}
    for H in PLAN_HORIZONS:
        ctrl[str(H)] = {"A": {}, "B": {}}
        for reg, dyn in (("A", WD.DYN_A), ("B", WD.DYN_B)):
            for arm in CTRL_ARMS:
                # monkey-patch CEM_H for this arm via kwargs isn't exposed in run_control; use a wrapper
                succ = []
                for ei, (s0, goal) in enumerate(eps_ctrl):
                    rng = np.random.default_rng(7000 + ei)
                    s = s0.copy()
                    with torch.no_grad():
                        z0 = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0)
                    zp, zc = z0.clone(), z0.clone()
                    gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
                    for t in range(WC.CTRL_STEPS):
                        a = WC.cem_plan(preds[reg][arm], zp, zc, gt, W, rng, dev, H=H)
                        s = WC.step_state(s, a, dyn)
                        with torch.no_grad():
                            znew = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0)
                        zp, zc = zc, znew
                    succ.append(float(np.linalg.norm(s[:2] - goal) < WC.SUCCESS_R))
                ctrl[str(H)][reg][arm] = float(np.mean(succ))
            # true_sim (does not depend on H in the same way, but run anyway for the same reference)
            succ = []
            for ei, (s0, goal) in enumerate(eps_ctrl):
                rng = np.random.default_rng(7000 + ei); s = s0.copy()
                for t in range(WC.CTRL_STEPS):
                    a = WC.cem_true(s, goal, dyn, rng, dev)
                    s = WC.step_state(s, a, dyn)
                succ.append(float(np.linalg.norm(s[:2] - goal) < WC.SUCCESS_R))
            ctrl[str(H)][reg]["true_sim"] = float(np.mean(succ))
        log(f"  [seed {seed}] control H={H}: A " + " ".join(f"{a}={ctrl[str(H)]['A'][a]:.2f}" for a in CTRL_ARMS + ["true_sim"]) +
            " | B " + " ".join(f"{a}={ctrl[str(H)]['B'][a]:.2f}" for a in CTRL_ARMS + ["true_sim"]))

    rec = {"seed": seed, "gammas": {"tanh": gamma_t, "anchored": gamma_a},
           "val_rollout": {"tanh": {str(g): v for g, v in gam_sel.items()}, "anchored": {str(g): v for g, v in anch_sel.items()}},
           "anchored_lam": wan["lam"], "one_step": one,
           "rollouts": {r: {a: {str(h): roll[r][a][h] for h in HORIZONS} for a in ARMS} for r in ("A", "B")},
           "control": ctrl, "seconds": time.time() - t0}
    log(f"  [seed {seed}] total {time.time() - t0:.1f}s")
    return rec


def aggregate(records):
    roll = {"A": {}, "B": {}}
    for reg in ("A", "B"):
        for arm in ARMS:
            roll[reg][arm] = {str(h): {"mean": float(np.mean([r["rollouts"][reg][arm][str(h)] for r in records])),
                                       "std": float(np.std([r["rollouts"][reg][arm][str(h)] for r in records], ddof=1)) if len(records) > 1 else 0.0}
                              for h in HORIZONS}
    one = {"A": {}, "B": {}}
    for reg in ("A", "B"):
        for arm in ARMS:
            one[reg][arm] = {"mean": float(np.mean([r["one_step"][reg][arm] for r in records])),
                             "std": float(np.std([r["one_step"][reg][arm] for r in records], ddof=1)) if len(records) > 1 else 0.0}
    ctrl = {}
    for H in PLAN_HORIZONS:
        ctrl[str(H)] = {"A": {}, "B": {}}
        for reg in ("A", "B"):
            for arm in CTRL_ARMS + ["true_sim"]:
                vals = [r["control"][str(H)][reg][arm] for r in records]
                ctrl[str(H)][reg][arm] = {"success_mean": float(np.mean(vals)),
                                          "success_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return {"rollouts": roll, "one_step": one, "control": ctrl,
            "gammas": {str(r["seed"]): r["gammas"] for r in records},
            "anchored_lams": {str(r["seed"]): r["anchored_lam"] for r in records}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    dev = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    out = Path(args.results); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[written_coherence] device={dev} seeds={args.seeds}", flush=True)
    recs = []
    for sd in args.seeds:
        print(f"[written_coherence] seed {sd}", flush=True)
        recs.append(run_seed(sd, dev))
    agg = aggregate(recs)
    rep = {"project": "Atelier W — The Written Hand",
           "stage": "experiment 4 — rollout-coherent closed-form writes (shrinkage + anchoring)",
           "device": str(dev), "total_seconds": time.time() - t0,
           "config": {"seeds": args.seeds, "horizons": HORIZONS, "gammas": GAMMAS, "val_horizons": VAL_HORIZONS,
                      "plan_horizons": PLAN_HORIZONS, "arms": ARMS, "ctrl_arms": CTRL_ARMS},
           **agg, "per_seed": recs}
    (out / "written_coherence_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")
    with open(out / "written_coherence_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "regime", "arm", "key", "mean", "std"])
        for reg in ("A", "B"):
            for arm in ARMS:
                w.writerow(["one_step", reg, arm, "mse", f"{agg['one_step'][reg][arm]['mean']:.6f}", f"{agg['one_step'][reg][arm]['std']:.6f}"])
                for h in HORIZONS:
                    d = agg["rollouts"][reg][arm][str(h)]
                    w.writerow(["rollout", reg, arm, f"h{h}", f"{d['mean']:.6f}", f"{d['std']:.6f}"])
        for H in PLAN_HORIZONS:
            for reg in ("A", "B"):
                for arm in CTRL_ARMS + ["true_sim"]:
                    d = agg["control"][str(H)][reg][arm]
                    w.writerow(["control", reg, arm, f"H{H}", f"{d['success_mean']:.4f}", f"{d['success_std']:.4f}"])
    print("\n================ Atelier W — Experiment 4: Rollout-Coherent Writes ================")
    print("gammas:", agg["gammas"], "anchored lams:", agg["anchored_lams"])
    for reg in ("A", "B"):
        print(f"\n-- regime {reg}: one-step & rollouts --")
        print(f"{'arm':<26}{'h1':>8}{'h2':>8}{'h4':>8}{'h8':>8}{'h12':>8}{'h16':>8}")
        for arm in ARMS:
            print(f"{arm:<26}" + "".join(f"{agg['rollouts'][reg][arm][str(h)]['mean']:>8.3f}" for h in HORIZONS))
    for H in PLAN_HORIZONS:
        print(f"\n-- control success (planning horizon H = {H}) --")
        for reg in ("A", "B"):
            print(f"  {reg}: " + "  ".join(f"{a}={agg['control'][str(H)][reg][a]['success_mean']:.2f}" for a in CTRL_ARMS + ["true_sim"]))
    print(f"\nresult: {out / 'written_coherence_report.json'}")


if __name__ == "__main__":
    main()
