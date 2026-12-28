#!/usr/bin/env python
"""Atelier W · Experiment 6 — Longer-horizon control with a real CEM budget.

Experiment 4's H = 8 control looked under-powered. A seed-0 probe
(written_longhorizon_probe.py) showed two separate defects in that long-horizon test:
  (1) the old CEM objective scored only the terminal position after H steps; at H >= 8
      that objective is degenerate even for the TRUE simulator on B (0.64–0.79 success
      at H=8 and 0.21–0.43 at H=12 across budgets/RNG, while a running stage cost
      restores 1.00 at both horizons);
  (2) the old budget (S=48, 5 iters) was tiny.

This experiment fixes both: running stage cost = sum of squared probe-position errors
over the horizon, S=128, iters=10, top-16.  We compare the Exp-4 rollout-coherent writes
(written_anchored, written_tanh_shrunk) against frozen_A, naive_B (12 epochs),
joint_oracle, true_sim and random at planning horizons H = 8 and H = 12
(14 episodes × 14 steps per regime, 3 seeds).

Terminal-cost CEM at H = 8 with the same big budget is kept as a diagnostic
(--terminal-diag), to separate “bigger budget” from “better objective”.

Usage:
  ../atelier/.venv/bin/python experiments/written_longhorizon.py --seeds 0 1 2 --horizons 8 12 --terminal-diag
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import written_dynamics as WD   # noqa: E402
import written_control as WC    # noqa: E402
import written_coherence as WCO  # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
S_BIG, ITERS_BIG, TOPK_BIG = 128, 10, 16
GAMMAS = [0.25, 0.5, 0.75, 1.0]
VAL_HORIZONS = [4, 8, 12]
CTRL_ARMS = ["frozen_A", "written_tanh_shrunk", "written_anchored", "naive_B", "joint_oracle"]
ALL_ARMS = CTRL_ARMS + ["true_sim", "random"]


# --------------------------------------------------------------------------- #
# CEM with a configurable objective
# --------------------------------------------------------------------------- #
def step_states_vec(S: np.ndarray, A: np.ndarray, dyn) -> np.ndarray:
    damp, gain, dt = dyn
    vel = damp * S[:, 2:4] + gain * A
    pos = S[:, 0:2] + dt * vel
    pos = pos.copy(); vel = vel.copy()
    for k in range(2):
        lo = pos[:, k] < 0.04; hi = pos[:, k] > 0.96
        pos[lo, k] = 0.04; vel[lo, k] = -0.5 * vel[lo, k]
        pos[hi, k] = 0.96; vel[hi, k] = -0.5 * vel[hi, k]
    return np.concatenate([pos, vel], 1).astype(np.float32)


def cem_plan_cost(pred_fn, zp, zc, goal_t, W, rng, dev, S=S_BIG, iters=ITERS_BIG, H=8,
                  topk=TOPK_BIG, cost_mode="run"):
    """CEM in latent space. cost_mode='run' = sum of stage squared probe errors;
    'terminal' = squared probe error at step H only (the Exp 3/4 objective)."""
    mean = torch.zeros(H, 2, device=dev)
    std = torch.ones(H, 2, device=dev) * 0.7
    for _ in range(iters):
        noise = torch.from_numpy(rng.normal(size=(S, H, 2)).astype(np.float32)).to(dev)
        A = torch.clamp(mean[None] + std[None] * noise, -1.0, 1.0)
        zps = zp[None].expand(S, -1).contiguous(); zcs = zc[None].expand(S, -1).contiguous()
        run = torch.zeros(S, device=dev)
        for j in range(H):
            zn = pred_fn(zps, zcs, A[:, j])
            zps, zcs = zcs, zn
            if cost_mode == "run":
                pos = WC.probe_pos(zcs, W)
                run = run + ((pos - goal_t[None]) ** 2).sum(1)
        if cost_mode == "run":
            cost = run
        else:
            pos = WC.probe_pos(zcs, W)
            cost = ((pos - goal_t[None]) ** 2).sum(1)
        idx = torch.argsort(cost)[:topk]
        el = A[idx]
        mean = el.mean(0); std = el.std(0) + 1e-2
    return mean[0].detach().cpu().numpy()


def cem_true_cost(s, goal, dyn, rng, S=S_BIG, iters=ITERS_BIG, H=8, topk=TOPK_BIG, cost_mode="run"):
    """CEM on the true simulator using true positions."""
    mean = np.zeros((H, 2), np.float32); std = np.ones((H, 2), np.float32) * 0.7
    for _ in range(iters):
        A = np.clip(mean[None] + std[None] * rng.normal(size=(S, H, 2)).astype(np.float32), -1, 1)
        state = np.tile(s[None, :].astype(np.float32), (S, 1))
        run = np.zeros(S, np.float32)
        for j in range(H):
            state = step_states_vec(state, A[:, j], dyn)
            if cost_mode == "run":
                run += ((state[:, :2] - goal[None]) ** 2).sum(1)
        if cost_mode == "run":
            cost = run
        else:
            cost = ((state[:, :2] - goal[None]) ** 2).sum(1)
        idx = np.argsort(cost)[:topk]
        el = A[idx]; mean = el.mean(0); std = el.std(0) + 1e-2
    return mean[0]


def control_arm(wm, pred_fn, dyn, episodes, W, dev, H, S, iters, topk, cost_mode="run", true_sim=False):
    E = wm["E"]
    succ = []; dists = []
    for ei, (s0, goal) in enumerate(episodes):
        rng = np.random.default_rng(7000 + ei)
        s = s0.copy()
        with torch.no_grad():
            z0 = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        for t in range(WC.CTRL_STEPS):
            if true_sim:
                a = cem_true_cost(s, goal, dyn, rng, S=S, iters=iters, H=H, topk=topk, cost_mode=cost_mode)
            else:
                a = cem_plan_cost(pred_fn, zp, zc, gt, W, rng, dev, S=S, iters=iters, H=H, topk=topk, cost_mode=cost_mode)
            s = WC.step_state(s, a, dyn)
            if not true_sim:
                with torch.no_grad():
                    znew = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0)
                zp, zc = zc, znew
        d = float(np.linalg.norm(s[:2] - goal))
        dists.append(d); succ.append(float(d < WC.SUCCESS_R))
    return {"success": float(np.mean(succ)), "final_dist": float(np.mean(dists))}


def random_arm(dyn, episodes):
    succ = []; dists = []
    for ei, (s0, goal) in enumerate(episodes):
        rng = np.random.default_rng(9000 + ei)
        s = s0.copy()
        for _ in range(WC.CTRL_STEPS):
            s = WC.step_state(s, rng.uniform(-1, 1, 2).astype(np.float32), dyn)
        d = float(np.linalg.norm(s[:2] - goal))
        dists.append(d); succ.append(float(d < WC.SUCCESS_R))
    return {"success": float(np.mean(succ)), "final_dist": float(np.mean(dists))}


def control_episodes_n(seed, n):
    """Same RNG stream as WC.control_episodes(seed); first 14 are identical."""
    rng = np.random.default_rng(seed * 991 + 5)
    eps = []
    for _ in range(n):
        while True:
            s0 = np.array([rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85), 0, 0], np.float32)
            g = rng.uniform(0.15, 0.85, size=2).astype(np.float32)
            if np.linalg.norm(g - s0[:2]) >= 0.3:
                break
        eps.append((s0, g))
    return eps


# --------------------------------------------------------------------------- #
# per-seed
# --------------------------------------------------------------------------- #
def device_w(wt, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in wt.items()}


def select_gamma(wm, E, P_A, dev, seed, M, wt_dev, name, log=print):
    """Exp 4 protocol: choose gamma on B validation rollouts (mean over h=4,8,12)."""
    M_t = torch.from_numpy(M).to(dev)

    def pred(g):
        def f(zp, zc, act):
            return P_A(zp, zc, act) + g * (WC.tanh_feats_torch(zp, zc, act, wt_dev, dev) @ M_t)
        return f

    B_va_eps = WD.simulate(WD.DYN_B, WD.N_VAL, seed * 1000 + 5)
    sel = {}
    for g in GAMMAS:
        rc = WC.rollout_curve(E, pred(g), B_va_eps, dev, horizons=VAL_HORIZONS)
        sel[g] = float(np.mean([rc[h] for h in VAL_HORIZONS]))
    g = min(sel, key=sel.get)
    log(f"    [seed {seed}] {name} validation rollout MSE {({k: round(v, 3) for k, v in sel.items()})} -> gamma={g}")
    return g, pred


def run_seed(seed, dev, horizons, episodes=30, terminal_diag=False, terminal_episodes=14, log=print):
    t0 = time.time()
    wm = WC.build_models(seed, dev, log)
    wm["seed"] = seed
    E, P_A = wm["E"], wm["P_A"]
    wt = wm["wtanh"]
    wt_dev = device_w(wt, dev)
    wan = WCO.fit_anchored(E, P_A, wm, dev, log)
    log(f"  [seed {seed}] anchored lam={wan['lam']:g} val_resid={wan['val_resid']:.5f}")

    gamma_t, pred_tanh = select_gamma(wm, E, P_A, dev, seed, wt["M"], wt_dev, "tanh", log)
    gamma_a, pred_anch = select_gamma(wm, E, P_A, dev, seed, wan["M"], wt_dev, "anchored", log)

    def make_preds(reg):
        c = torch.tensor([1.0, 0.0] if reg == "A" else [0.0, 1.0], device=dev)
        return {
            "frozen_A": lambda zp, zc, a: P_A(zp, zc, a),
            # keyed B-only write: A path untouched
            "written_tanh_shrunk": pred_tanh(gamma_t) if reg == "B" else (lambda zp, zc, a: P_A(zp, zc, a)),
            # anchored on B+A residuals: used on both regimes (gamma_a selected; =1.0 in Exp 4)
            "written_anchored": pred_anch(gamma_a),
            "naive_B": lambda zp, zc, a: wm["P_naive"](zp, zc, a),
            "joint_oracle": lambda zp, zc, a: wm["P_jc"](zp, zc, a, c.expand(zp.shape[0], 2)),
        }

    W = WC.make_probe(wm, dev)
    eps_ctrl = control_episodes_n(seed, episodes)
    rec = {"seed": seed, "n_episodes": episodes, "gammas": {"tanh": gamma_t, "anchored": gamma_a},
           "anchored_lam": wan["lam"], "control": {}}

    def run_block(H, cost_mode, tag, eps):
        res = {"A": {}, "B": {}}
        for REG, dyn in (("A", WD.DYN_A), ("B", WD.DYN_B)):
            preds = make_preds(REG)
            for arm in CTRL_ARMS:
                t1 = time.time()
                res[REG][arm] = control_arm(wm, preds[arm], dyn, eps, W, dev, H, S_BIG, ITERS_BIG, TOPK_BIG,
                                            cost_mode=cost_mode)
                log(f"    [seed {seed}] {tag} {REG} {arm:<20} {res[REG][arm]['success']:.3f} "
                    f"dist={res[REG][arm]['final_dist']:.3f} ({time.time()-t1:.1f}s)")
            res[REG]["true_sim"] = control_arm(wm, None, dyn, eps, W, dev, H, S_BIG, ITERS_BIG, TOPK_BIG,
                                               cost_mode=cost_mode, true_sim=True)
            res[REG]["random"] = random_arm(dyn, eps)
            log(f"    [seed {seed}] {tag} {REG} {'true_sim':<20} {res[REG]['true_sim']['success']:.3f}   "
                f"random {res[REG]['random']['success']:.3f}")
        return res

    for H in horizons:
        log(f"  [seed {seed}] H={H} running-cost CEM ({episodes} episodes)")
        rec["control"][str(H)] = run_block(H, "run", f"H={H} run", eps_ctrl)

    if terminal_diag:
        te = eps_ctrl[:terminal_episodes]
        log(f"  [seed {seed}] H=8 terminal-cost CEM diagnostic (same big budget, {len(te)} episodes)")
        rec["terminal_diag_H8"] = run_block(8, "terminal", "H=8 term", te)
        rec["n_episodes_terminal"] = len(te)

    rec["seconds"] = time.time() - t0
    log(f"  [seed {seed}] total {time.time() - t0:.1f}s")
    return rec


def _agg_block(recs, getter, arms=ALL_ARMS):
    out = {"A": {}, "B": {}}
    for REG in ("A", "B"):
        for arm in arms:
            ss = [getter(r, REG, arm, "success") for r in recs]
            dd = [getter(r, REG, arm, "final_dist") for r in recs]
            out[REG][arm] = {"success_mean": float(np.mean(ss)),
                             "success_std": float(np.std(ss, ddof=1)) if len(ss) > 1 else 0.0,
                             "final_dist_mean": float(np.mean(dd)),
                             "final_dist_std": float(np.std(dd, ddof=1)) if len(dd) > 1 else 0.0,
                             "success_per_seed": [float(x) for x in ss]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--horizons", type=int, nargs="+", default=[8, 12])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--terminal-diag", action="store_true")
    ap.add_argument("--terminal-episodes", type=int, default=14)
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    dev = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    out = Path(args.results); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[written_longhorizon] device={dev} seeds={args.seeds} horizons={args.horizons} episodes={args.episodes} "
          f"S={S_BIG} iters={ITERS_BIG} topk={TOPK_BIG} cost=running", flush=True)
    recs = []
    for sd in args.seeds:
        print(f"[written_longhorizon] seed {sd}", flush=True)
        recs.append(run_seed(sd, dev, args.horizons, episodes=args.episodes,
                             terminal_diag=args.terminal_diag, terminal_episodes=args.terminal_episodes))
        # checkpoint after each seed so an interrupted run keeps finished seeds
        (out / "written_longhorizon_partial.json").write_text(json.dumps({"per_seed": recs}, indent=2, default=float) + "\n")

    agg = {"gammas": {str(r["seed"]): r["gammas"] for r in recs},
           "anchored_lams": {str(r["seed"]): r["anchored_lam"] for r in recs},
           "control": {}}
    for H in args.horizons:
        agg["control"][str(H)] = _agg_block(
            recs, lambda r, REG, arm, k: r["control"][str(H)][REG][arm][k])
    if args.terminal_diag:
        agg["terminal_diag_H8"] = _agg_block(
            recs, lambda r, REG, arm, k: r["terminal_diag_H8"][REG][arm][k])

    rep = {"project": "Atelier W — The Written Hand",
           "stage": "experiment 6 — longer-horizon control with a real CEM budget (running cost)",
           "device": str(dev), "total_seconds": time.time() - t0,
           "config": {"seeds": args.seeds, "horizons": args.horizons, "S": S_BIG, "iters": ITERS_BIG,
                      "topk": TOPK_BIG, "cost": "running stage cost (sum of squared probe-position errors over H)",
                      "terminal_diag_H8": bool(args.terminal_diag), "ctrl_steps": WC.CTRL_STEPS,
                      "episodes": args.episodes, "terminal_episodes": args.terminal_episodes if args.terminal_diag else 0,
                      "success_r": WC.SUCCESS_R, "gammas": GAMMAS,
                      "val_horizons": VAL_HORIZONS, "arms": ALL_ARMS},
           **agg, "per_seed": recs}
    (out / "written_longhorizon_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")
    with open(out / "written_longhorizon_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "horizon", "cost", "regime", "arm", "success_mean", "success_std", "final_dist_mean"])
        for H in args.horizons:
            for REG in ("A", "B"):
                for arm in ALL_ARMS:
                    d = agg["control"][str(H)][REG][arm]
                    w.writerow(["control", H, "run", REG, arm, f"{d['success_mean']:.4f}", f"{d['success_std']:.4f}",
                                f"{d['final_dist_mean']:.4f}"])
        if args.terminal_diag:
            for REG in ("A", "B"):
                for arm in ALL_ARMS:
                    d = agg["terminal_diag_H8"][REG][arm]
                    w.writerow(["terminal_diag", 8, "terminal", REG, arm, f"{d['success_mean']:.4f}",
                                f"{d['success_std']:.4f}", f"{d['final_dist_mean']:.4f}"])
    print("\n================ Atelier W — Experiment 6: Longer-horizon control (running-cost CEM) ================")
    print(f"S={S_BIG} iters={ITERS_BIG} topk={TOPK_BIG}; episodes={args.episodes} (terminal diag {args.terminal_episodes}), steps={WC.CTRL_STEPS} per regime; seeds={args.seeds}")
    print("gammas:", agg["gammas"], " anchored lams:", agg["anchored_lams"])
    for H in args.horizons:
        print(f"\n-- planning horizon H = {H}, running cost --")
        for REG in ("A", "B"):
            print(f"  {REG}: " + "  ".join(f"{a}={agg['control'][str(H)][REG][a]['success_mean']:.2f}"
                                          f"±{agg['control'][str(H)][REG][a]['success_std']:.2f}" for a in ALL_ARMS))
    if args.terminal_diag:
        print("\n-- diagnostic: H = 8, terminal-only cost, same budget --")
        for REG in ("A", "B"):
            print(f"  {REG}: " + "  ".join(f"{a}={agg['terminal_diag_H8'][REG][a]['success_mean']:.2f}"
                                          f"±{agg['terminal_diag_H8'][REG][a]['success_std']:.2f}" for a in ALL_ARMS))
    print(f"\nresult: {out / 'written_longhorizon_report.json'}")


if __name__ == "__main__":
    main()
