#!/usr/bin/env python
"""Atelier W · Experiment 9 — An ensemble of written world models, and pessimism in the planner.

Experiment 6 left the H = 12 gap: every learned model plateaus at ~0.84 (B) and 0.57–0.63 (A)
while true_sim reaches 1.00, even the joint oracle whose 12-step rollouts are twice as accurate
as the written model's.  Diagnosis: CEM exploits model error over a 12-step lookahead.

Tested here: replace the single closed-form write by an ENSEMBLE of K written hands (same tanh
features, different feature draws; each ridge fit on B + A residuals, lambda = 3), and plan with
a pessimistic cost = mean_k C_k + beta * std_k C_k, where C_k is member k's own H-step running
goal cost for a candidate action sequence.  beta = 0 is the ensemble-mean cost; beta = 1 is the
canonical one-sigma pessimism; larger beta is more conservative.

Arms (running-cost CEM, same planner as Exp 6: S = 128, 10 iters, top-16, 14 steps):
  written_single   single anchored write (member feature seed 777 == Exp 6 write)
  ens_b0, ens_b1   K-member ensemble, beta = 0 and beta = 1 (or --betas)
  frozen_A         P_A (baseline; optional, --include-baselines)
  joint_oracle     A+B keyed predictor from Experiment 2 (optional, --include-baselines)
  true_sim         CEM on the true simulator
  random           uniform actions

Primary horizon H = 12 (the gap); --horizons 8 12 also runs H = 8.
Episodes: 30 per regime per seed (same episode stream / CEM noise as Experiment 6), seeds 0 1 2.

Usage:
  ../atelier/.venv/bin/python experiments/written_ensemble.py --seeds 0 1 2 --horizons 12 --episodes 30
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
import written_dynamics as WD            # noqa: E402
import written_control as WC             # noqa: E402
import written_longhorizon as WL         # noqa: E402
import written_coherence as WCO          # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
LAM = 3.0
MEMBER_SEEDS = [777, 778, 779]
S_PLAN, ITERS_PLAN, TOPK_PLAN = 128, 10, 16


# --------------------------------------------------------------------------- #
# ensemble of written hands
# --------------------------------------------------------------------------- #
def build_ensemble(E, P_A, seed, dev, member_seeds, log=print):
    """Fit K closed-form anchored writes (B+A residuals, feature seed per member) + diagnostics."""
    A_tr = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TRAIN, seed * 1000 + 1))
    A_va = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_VAL, seed * 1000 + 2))
    B_tr = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TRAIN, seed * 1000 + 4))
    B_va = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_VAL, seed * 1000 + 5))
    d = {t: WD.encode_dataset(E, x, dev) for t, x in (("Atr", A_tr), ("Ava", A_va), ("Btr", B_tr), ("Bva", B_va))}

    @torch.no_grad()
    def resid(zd):
        pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
        return (zd["nxt"].numpy() - pred).astype(np.float64)

    def u_raw(zd):
        return np.concatenate([zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy()], 1).astype(np.float32)

    U_A = u_raw(d["Atr"])
    mu = U_A.mean(0).astype(np.float32)
    sd = (U_A.std(0) + 1e-6).astype(np.float32)
    u_dim = mu.shape[0]
    Rva_tr = np.concatenate([resid(d["Btr"]), resid(d["Atr"])], 0)
    Fva = {t: u_raw(d[t]) for t in ("Ava", "Bva")}
    Rva = {t: resid(d[t]) for t in ("Ava", "Bva")}
    Utr = {t: u_raw(d[t]) for t in ("Atr", "Btr")}

    members = []
    for ms in member_seeds:
        rng = np.random.default_rng(ms)
        R_np = rng.normal(0, 1 / math.sqrt(u_dim), (u_dim, 2048)).astype(np.float32)
        b_np = rng.normal(0, 0.5, (2048,)).astype(np.float32)

        def feat(u):
            x = (u - mu) / sd
            return np.concatenate([x, np.tanh(x @ R_np + b_np), np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

        Ftr = np.concatenate([feat(Utr["Btr"]), feat(Utr["Atr"])], 0)
        M = WD.ridge_write(Ftr, Rva_tr, LAM).astype(np.float32)
        # validation residual MSE (mean of B-val and A-val) for logging
        vm = 0.5 * (float(((feat(Fva["Bva"]) @ M - Rva["Bva"]) ** 2).mean()) +
                    float(((feat(Fva["Ava"]) @ M - Rva["Ava"]) ** 2).mean()))
        wt_dev = {"R": torch.from_numpy(R_np).to(dev), "b": torch.from_numpy(b_np).to(dev),
                  "mu_u": torch.from_numpy(mu).to(dev), "sd_u": torch.from_numpy(sd).to(dev)}
        members.append({"seed": int(ms), "wt_dev": wt_dev, "M": torch.from_numpy(M).to(dev),
                        "M_np": M, "val_resid": vm})
        log(f"    [seed {seed}] member feature seed {ms} lambda={LAM:g}  val residual MSE {vm:.5f}")
    return members


def member_step(P_A, mem, zp, zc, act, dev):
    u = torch.cat([zp, zc, act], -1)
    x = (u - mem["wt_dev"]["mu_u"]) / mem["wt_dev"]["sd_u"]
    g = torch.tanh(x @ mem["wt_dev"]["R"] + mem["wt_dev"]["b"])
    ones = torch.ones((x.shape[0], 1), device=dev)
    return P_A(zp, zc, act) + torch.cat([x, g, ones], 1) @ mem["M"]


def ens_mean_pred(P_A, members, dev):
    """Mean of the members' one-step predictions (for rollout diagnostics)."""
    def f(zp, zc, act):
        acc = None
        for mem in members:
            z = member_step(P_A, mem, zp, zc, act, dev)
            acc = z if acc is None else acc + z
        return acc / len(members)
    return f


def single_pred(P_A, mem, dev):
    def f(zp, zc, act):
        return member_step(P_A, mem, zp, zc, act, dev)
    return f


# --------------------------------------------------------------------------- #
# ensemble CEM with pessimism
# --------------------------------------------------------------------------- #
def cem_plan_ensemble(P_A, members, W, zp, zc, goal_t, rng, dev, S=S_PLAN, iters=ITERS_PLAN,
                      H=12, topk=TOPK_PLAN, beta=0.0):
    K = len(members)
    mean = torch.zeros(H, 2, device=dev)
    std = torch.ones(H, 2, device=dev) * 0.7
    for _ in range(iters):
        noise = torch.from_numpy(rng.normal(size=(S, H, 2)).astype(np.float32)).to(dev)
        A = torch.clamp(mean[None] + std[None] * noise, -1.0, 1.0)
        C = torch.empty(S, K, device=dev)
        for k, mem in enumerate(members):
            zps = zp[None].expand(S, -1).contiguous()
            zcs = zc[None].expand(S, -1).contiguous()
            ck = torch.zeros(S, device=dev)
            for j in range(H):
                zn = member_step(P_A, mem, zps, zcs, A[:, j], dev)
                zps, zcs = zcs, zn
                pos = WC.probe_pos(zcs, W)
                ck = ck + ((pos - goal_t[None]) ** 2).sum(1)
            C[:, k] = ck
        cost = C.mean(1)
        if beta > 0.0 and K > 1:
            cost = cost + beta * C.std(1, unbiased=True)
        idx = torch.argsort(cost)[:topk]
        el = A[idx]
        mean = el.mean(0); std = el.std(0) + 1e-2
    return mean[0].detach().cpu().numpy()


def control_ensemble(wm, P_A, members, W, dev, episodes, dyn, H, beta):
    E = wm["E"]
    succ, dists = [], []
    for ei, (s0, goal) in enumerate(episodes):
        rng = np.random.default_rng(7000 + ei)
        s = s0.copy()
        z0 = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0).cpu()
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        for _ in range(WC.CTRL_STEPS):
            with torch.no_grad():
                a = cem_plan_ensemble(P_A, members, W, zp.to(dev), zc.to(dev), gt, rng, dev,
                                      S=S_PLAN, iters=ITERS_PLAN, H=H, topk=TOPK_PLAN, beta=beta)
            s = WC.step_state(s, a, dyn)
            with torch.no_grad():
                znew = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0).cpu()
            zp, zc = zc, znew
        d = float(np.linalg.norm(s[:2] - goal))
        succ.append(float(d < WC.SUCCESS_R)); dists.append(d)
    return {"success": float(np.mean(succ)), "final_dist": float(np.mean(dists))}


def control_single(wm, pred_fn, W, dev, episodes, dyn, H):
    E = wm["E"]
    succ, dists = [], []
    for ei, (s0, goal) in enumerate(episodes):
        rng = np.random.default_rng(7000 + ei)
        s = s0.copy()
        z0 = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0).cpu()
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        for _ in range(WC.CTRL_STEPS):
            with torch.no_grad():
                a = WL.cem_plan_cost(pred_fn, zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                     S=S_PLAN, iters=ITERS_PLAN, H=H, topk=TOPK_PLAN, cost_mode="run")
            s = WC.step_state(s, a, dyn)
            with torch.no_grad():
                znew = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0).cpu()
            zp, zc = zc, znew
        d = float(np.linalg.norm(s[:2] - goal))
        succ.append(float(d < WC.SUCCESS_R)); dists.append(d)
    return {"success": float(np.mean(succ)), "final_dist": float(np.mean(dists))}


def control_true(episodes, dyn, H):
    succ, dists = [], []
    for ei, (s0, goal) in enumerate(episodes):
        rng = np.random.default_rng(7000 + ei)
        s = s0.copy()
        for _ in range(WC.CTRL_STEPS):
            a = WL.cem_true_cost(s, goal, dyn, rng, S=S_PLAN, iters=ITERS_PLAN, H=H, topk=TOPK_PLAN, cost_mode="run")
            s = WC.step_state(s, a, dyn)
        d = float(np.linalg.norm(s[:2] - goal))
        succ.append(float(d < WC.SUCCESS_R)); dists.append(d)
    return {"success": float(np.mean(succ)), "final_dist": float(np.mean(dists))}


def control_random(episodes, dyn):
    succ, dists = [], []
    for ei, (s0, goal) in enumerate(episodes):
        rng = np.random.default_rng(9000 + ei)
        s = s0.copy()
        for _ in range(WC.CTRL_STEPS):
            s = WC.step_state(s, rng.uniform(-1, 1, 2).astype(np.float32), dyn)
        d = float(np.linalg.norm(s[:2] - goal))
        succ.append(float(d < WC.SUCCESS_R)); dists.append(d)
    return {"success": float(np.mean(succ)), "final_dist": float(np.mean(dists))}


# --------------------------------------------------------------------------- #
# predictive diagnostics (rollouts on test episodes)
# --------------------------------------------------------------------------- #
def rollout_diag(E, pred_fns, episodes, dev, horizons=(1, 4, 8, 12, 16)):
    obs = torch.from_numpy(episodes["obs"]).unsqueeze(2)
    acts = episodes["actions"]
    n, T1 = obs.shape[0], obs.shape[1]
    with torch.no_grad():
        Z = E(obs.reshape(-1, 1, WD.IMG, WD.IMG).to(dev)).reshape(n, T1, WD.LATENT).cpu()
    out = {name: {} for name in pred_fns}
    with torch.no_grad():
        for name, fn in pred_fns.items():
            zp, zc = Z[:, 0].to(dev), Z[:, 1].to(dev)
            for t in range(1, max(horizons) + 1):
                act = torch.from_numpy(acts[:, t]).float().to(dev)
                pred = fn(zp, zc, act)
                if t in horizons:
                    out[name][str(t)] = float(((pred - Z[:, t + 1].to(dev)) ** 2).mean().item())
                zp, zc = zc, pred
    return out


def ens_disagreement_diag(E, P_A, members, episodes, dev, horizons=(1, 4, 8, 12)):
    """Spread of member one-step predictions along the true-context rollout (mean over latent dims)."""
    obs = torch.from_numpy(episodes["obs"]).unsqueeze(2)
    acts = episodes["actions"]
    n, T1 = obs.shape[0], obs.shape[1]
    with torch.no_grad():
        Z = E(obs.reshape(-1, 1, 32, 32).to(dev)).reshape(n, T1, 32).cpu()
        out = {}
        # teacher-forced context: spread at each horizon step from true frames
        for h in horizons:
            zp, zc = Z[:, h - 1].to(dev), Z[:, h].to(dev)
            act = torch.from_numpy(acts[:, h]).float().to(dev)
            stack = torch.stack([member_step(P_A, mem, zp, zc, act, dev) for mem in members], 0)  # (K,n,32)
            out[str(h)] = float(stack.std(0).mean().item())
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--horizons", type=int, nargs="+", default=[12])
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--member-seeds", type=int, nargs="+", default=MEMBER_SEEDS)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--include-baselines", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    dev = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    out = Path(args.results); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[written_ensemble] device={dev} seeds={args.seeds} horizons={args.horizons} episodes={args.episodes} "
          f"K={len(args.member_seeds)} member_seeds={args.member_seeds} betas={args.betas} lam={LAM}", flush=True)

    recs = []
    for sd in args.seeds:
        ts = time.time()
        torch.manual_seed(sd); np.random.seed(sd)
        wm = WC.build_models(sd, dev, log=print)
        wm["seed"] = sd
        E, P_A = wm["E"], wm["P_A"]
        members = build_ensemble(E, P_A, sd, dev, args.member_seeds)
        W = WC.make_probe(wm, dev)
        pred_single = single_pred(P_A, members[0], dev)
        pred_ens = ens_mean_pred(P_A, members, dev)

        # single anchored write from Exp 6's protocol should equal member 0 (seed 777)
        wan = WCO.fit_anchored(E, P_A, wm, dev, lambda *a: None)
        m0_err = float(np.abs(np.asarray(wan["M"]) - members[0]["M_np"]).max())
        print(f"  [seed {sd}] Exp-6 single write vs ensemble member 0: lambda={wan['lam']:g} max|dM|={m0_err:.2e}", flush=True)

        # ---- predictive diagnostics -----------------------------------------
        A_te_eps = WD.simulate(WD.DYN_A, WD.N_TEST, sd * 1000 + 3)
        B_te_eps = WD.simulate(WD.DYN_B, WD.N_TEST, sd * 1000 + 6)
        cA = torch.tensor([1.0, 0.0], device=dev)
        cB = torch.tensor([0.0, 1.0], device=dev)

        def pred_oracle(c):
            def f(zp, zc, act):
                return wm["P_jc"](zp, zc, act, c.expand(zp.shape[0], 2))
            return f

        diag = {"A": {}, "B": {}}
        for reg, eps_te, c in (("A", A_te_eps, cA), ("B", B_te_eps, cB)):
            fns = {"frozen_A": lambda zp, zc, a: P_A(zp, zc, a), "written_single": pred_single,
                   "ens_mean": pred_ens, "joint_oracle": pred_oracle(c)}
            diag[reg]["rollout"] = rollout_diag(E, fns, eps_te, dev)
            if len(members) > 1:
                diag[reg]["ens_spread"] = ens_disagreement_diag(E, P_A, members, eps_te, dev)
        print(f"  [seed {sd}] diag A/B h12 rollout MSE: single {diag['A']['rollout']['written_single']['12']:.3f}/"
              f"{diag['B']['rollout']['written_single']['12']:.3f}  ens_mean {diag['A']['rollout']['ens_mean']['12']:.3f}/"
              f"{diag['B']['rollout']['ens_mean']['12']:.3f}  oracle {diag['A']['rollout']['joint_oracle']['12']:.3f}/"
              f"{diag['B']['rollout']['joint_oracle']['12']:.3f}", flush=True)

        # ---- control ----------------------------------------------------------
        episodes = WL.control_episodes_n(sd, args.episodes)
        arms = ["written_single"] + [f"ens_b{str(b).replace('.', 'p')}" for b in args.betas] + ["true_sim", "random"]
        if args.include_baselines:
            arms += ["frozen_A", "joint_oracle"]
        rec = {"seed": sd, "member_val_resid": [m["val_resid"] for m in members],
               "member_dM0": m0_err, "diag": diag, "control": {}}
        for H in args.horizons:
            rec["control"][str(H)] = {"A": {}, "B": {}}
            for reg, dyn in (("A", WD.DYN_A), ("B", WD.DYN_B)):
                for arm in arms:
                    t1 = time.time()
                    if arm == "written_single":
                        r = control_single(wm, pred_single, W, dev, episodes, dyn, H)
                    elif arm.startswith("ens_b"):
                        beta = float(arm[5:].replace("p", "."))
                        r = control_ensemble(wm, P_A, members, W, dev, episodes, dyn, H, beta)
                    elif arm == "true_sim":
                        r = control_true(episodes, dyn, H)
                    elif arm == "random":
                        r = control_random(episodes, dyn)
                    elif arm == "frozen_A":
                        r = control_single(wm, lambda zp, zc, a: P_A(zp, zc, a), W, dev, episodes, dyn, H)
                    elif arm == "joint_oracle":
                        c = cA if reg == "A" else cB
                        r = control_single(wm, pred_oracle(c), W, dev, episodes, dyn, H)
                    else:
                        raise ValueError(arm)
                    rec["control"][str(H)][reg][arm] = r
                    print(f"    [seed {sd}] H={H} {reg} {arm:<15} success {r['success']:.3f} dist {r['final_dist']:.3f} "
                          f"({time.time()-t1:.1f}s)", flush=True)
        rec["seconds"] = time.time() - ts
        print(f"  [seed {sd}] total {rec['seconds']:.1f}s", flush=True)
        recs.append(rec)
        (out / "written_ensemble_partial.json").write_text(json.dumps({"per_seed": recs}, indent=2, default=float) + "\n")

    # ---- aggregate -------------------------------------------------------------
    arms_all = ["written_single"] + [f"ens_b{str(b).replace('.', 'p')}" for b in args.betas] + ["true_sim", "random"]
    if args.include_baselines:
        arms_all += ["frozen_A", "joint_oracle"]
    agg = {"control": {}}
    for H in args.horizons:
        agg["control"][str(H)] = {"A": {}, "B": {}}
        for reg in ("A", "B"):
            for arm in arms_all:
                ss = [r["control"][str(H)][reg][arm]["success"] for r in recs]
                dd = [r["control"][str(H)][reg][arm]["final_dist"] for r in recs]
                agg["control"][str(H)][reg][arm] = {
                    "success_mean": float(np.mean(ss)),
                    "success_std": float(np.std(ss, ddof=1)) if len(ss) > 1 else 0.0,
                    "final_dist_mean": float(np.mean(dd)),
                    "final_dist_std": float(np.std(dd, ddof=1)) if len(dd) > 1 else 0.0,
                    "success_per_seed": [float(x) for x in ss]}
    diag_agg = {"A": {}, "B": {}}
    for reg in ("A", "B"):
        for name in ("frozen_A", "written_single", "ens_mean", "joint_oracle"):
            diag_agg[reg][name] = {h: float(np.mean([r["diag"][reg]["rollout"][name][h] for r in recs]))
                                   for h in recs[0]["diag"][reg]["rollout"][name]}
        if "ens_spread" in recs[0]["diag"][reg]:
            diag_agg[reg]["ens_spread"] = {h: float(np.mean([r["diag"][reg]["ens_spread"][h] for r in recs]))
                                           for h in recs[0]["diag"][reg]["ens_spread"]}

    rep = {"project": "Atelier W — The Written Hand",
           "stage": "experiment 9 — ensemble of written world models + pessimistic CEM",
           "device": str(dev), "total_seconds": time.time() - t0,
           "config": {"seeds": args.seeds, "horizons": args.horizons, "episodes": args.episodes,
                      "member_seeds": args.member_seeds, "K": len(args.member_seeds), "lam": LAM,
                      "betas": args.betas, "plan_S": S_PLAN, "plan_iters": ITERS_PLAN, "plan_topk": TOPK_PLAN,
                      "ctrl_steps": WC.CTRL_STEPS, "success_r": WC.SUCCESS_R,
                      "cost": "running stage cost; pessimistic penalty = beta * std_k(total H-step cost)",
                      "arms": arms_all, "dyn_A": WD.DYN_A, "dyn_B": WD.DYN_B},
           "diagnostics": diag_agg, "control": agg["control"],
           "member_val_resid": {str(r["seed"]): r["member_val_resid"] for r in recs},
           "per_seed": recs}
    (out / "written_ensemble_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")
    with open(out / "written_ensemble_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["horizon", "regime", "arm", "success_mean", "success_std", "dist_mean", "dist_std"])
        for H in args.horizons:
            for reg in ("A", "B"):
                for arm in arms_all:
                    d = agg["control"][str(H)][reg][arm]
                    w.writerow([H, reg, arm, f"{d['success_mean']:.4f}", f"{d['success_std']:.4f}",
                                f"{d['final_dist_mean']:.4f}", f"{d['final_dist_std']:.4f}"])

    print("\n================ Atelier W — Experiment 9: Ensemble of written world models + pessimistic CEM ================")
    print(f"K={len(args.member_seeds)} members {args.member_seeds}; lambda={LAM}; episodes={args.episodes}; seeds={args.seeds}")
    print("\nPredictive diagnostics (test rollouts, mean over seeds):")
    for reg in ("A", "B"):
        for name in ("frozen_A", "written_single", "ens_mean", "joint_oracle"):
            if name in diag_agg[reg]:
                print(f"  {reg} {name:<14} " + " ".join(f"h{h}={diag_agg[reg][name][h]:.3f}" for h in ("1", "4", "8", "12", "16") if h in diag_agg[reg][name]))
        if "ens_spread" in diag_agg[reg]:
            print(f"  {reg} ens_spread     " + " ".join(f"h{h}={diag_agg[reg]['ens_spread'][h]:.4f}" for h in diag_agg[reg]["ens_spread"]))
    for H in args.horizons:
        print(f"\n-- planning horizon H = {H}, running cost --")
        for reg in ("A", "B"):
            print(f"  {reg}: " + "  ".join(f"{a}={agg['control'][str(H)][reg][a]['success_mean']:.2f}"
                                          f"±{agg['control'][str(H)][reg][a]['success_std']:.2f}" for a in arms_all))
    print(f"\nresult: {out / 'written_ensemble_report.json'}")


if __name__ == "__main__":
    main()
