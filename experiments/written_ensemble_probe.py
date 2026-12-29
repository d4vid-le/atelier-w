#!/usr/bin/env python
"""Probe for Atelier W experiment 9 — beta sensitivity of pessimistic ensemble CEM.

Seed 0, fresh validation episodes (indices 200..211, CEM noise rng seeds 7200+), 12 episodes per
regime; ensemble K = 3 (feature seeds 777, 778, 779), lambda = 3, H = 12, S = 128, 10 iters,
top-16, running stage cost.  Sweeps the pessimism coefficient beta in {0, 0.5, 1, 2, 4} plus the
single-write and true-simulator references.  (Main Experiment 9 keeps beta in {0, 1}.)

Run: ../atelier/.venv/bin/python experiments/written_ensemble_probe.py
"""
from __future__ import annotations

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
import written_ensemble as WE            # noqa: E402

N_VAL_EP = 12
EP_START = 200
BETAS = [0.0, 0.5, 1.0, 2.0, 4.0]


def main():
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    t0 = time.time()
    seed = 0
    wm = WC.build_models(seed, dev, log=lambda *a: None)
    wm["seed"] = seed
    E, P_A = wm["E"], wm["P_A"]
    members = WE.build_ensemble(E, P_A, seed, dev, WE.MEMBER_SEEDS)
    W = WC.make_probe(wm, dev)
    pred_single = WE.single_pred(P_A, members[0], dev)
    episodes_all = WL.control_episodes_n(seed, EP_START + N_VAL_EP)
    idx = list(range(EP_START, EP_START + N_VAL_EP))
    eps = [episodes_all[i] for i in idx]
    print(f"probe: seed {seed}, {N_VAL_EP} fresh episodes (indices {EP_START}..{EP_START+N_VAL_EP-1}), "
          f"K={len(members)}, H=12, betas={BETAS}", flush=True)

    def run_loop(pred_fn=None, beta=None):
        out = {"succ": [], "dist": []}
        for k, (s0, goal) in enumerate(eps):
            rng = np.random.default_rng(7200 + k)
            s = s0.copy()
            z0 = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0).cpu()
            zp, zc = z0.clone(), z0.clone()
            gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
            for _ in range(WC.CTRL_STEPS):
                with torch.no_grad():
                    if pred_fn is not None:
                        a = WL.cem_plan_cost(pred_fn, zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                             S=WE.S_PLAN, iters=WE.ITERS_PLAN, H=12, topk=WE.TOPK_PLAN, cost_mode="run")
                    else:
                        a = WE.cem_plan_ensemble(P_A, members, W, zp.to(dev), zc.to(dev), gt, rng, dev,
                                                 S=WE.S_PLAN, iters=WE.ITERS_PLAN, H=12, topk=WE.TOPK_PLAN, beta=beta)
                s = WC.step_state(s, a, dyn)
                with torch.no_grad():
                    zn = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0).cpu()
                zp, zc = zc, zn
            d = float(np.linalg.norm(s[:2] - goal))
            out["succ"].append(float(d < WC.SUCCESS_R)); out["dist"].append(d)
        return float(np.mean(out["succ"])), float(np.mean(out["dist"]))

    for reg, dyn in (("A", WD.DYN_A), ("B", WD.DYN_B)):
        sc, md = run_loop(pred_fn=pred_single)
        print(f"  {reg} written_single   beta=--  success {sc:.3f}  dist {md:.3f}", flush=True)
        for beta in BETAS:
            t1 = time.time()
            sc, md = run_loop(beta=beta)
            print(f"  {reg} ensemble         beta={beta:<3} success {sc:.3f}  dist {md:.3f}  ({time.time()-t1:.1f}s)", flush=True)
        t1 = time.time()
        succ, dists = [], []
        for k, (s0, goal) in enumerate(eps):
            rng = np.random.default_rng(7200 + k); s = s0.copy()
            for _ in range(WC.CTRL_STEPS):
                a = WL.cem_true_cost(s, goal, dyn, rng, S=WE.S_PLAN, iters=WE.ITERS_PLAN, H=12, topk=WE.TOPK_PLAN, cost_mode="run")
                s = WC.step_state(s, a, dyn)
            d = float(np.linalg.norm(s[:2] - goal)); succ.append(float(d < WC.SUCCESS_R)); dists.append(d)
        print(f"  {reg} true_sim                  success {np.mean(succ):.3f}  dist {np.mean(dists):.3f}", flush=True)
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
