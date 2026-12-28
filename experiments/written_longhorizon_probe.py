#!/usr/bin/env python
"""Diagnostic probe for Experiment 6: what limits CEM at long horizons?

Questions:
  1. Does the true-simulator CEM success depend strongly on the CEM budget / RNG seed?
  2. Is terminal-only cost the problem?  Test running-cost variants.
  3. Why does joint_oracle fail on B at H=8 while its open-loop MSE is good?

Run: ../atelier/.venv/bin/python experiments/written_longhorizon_probe.py
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import written_dynamics as WD
import written_control as WC
import written_longhorizon as WL
import written_coherence as WCO


def cem_true_cost(s, goal, dyn, rng, S, iters, H, topk, mode="terminal", w_run=0.05):
    mean = np.zeros((H, 2), np.float32); std = np.ones((H, 2), np.float32) * 0.7
    for _ in range(iters):
        A = np.clip(mean[None] + std[None] * rng.normal(size=(S, H, 2)).astype(np.float32), -1, 1)
        state = np.tile(s[None, :].astype(np.float32), (S, 1))
        run = np.zeros(S, np.float32)
        for j in range(H):
            state = WL.step_states_vec(state, A[:, j], dyn)
            if mode != "terminal":
                run += ((state[:, :2] - goal[None]) ** 2).sum(1)
        term = ((state[:, :2] - goal[None]) ** 2).sum(1)
        if mode == "terminal":
            cost = term
        elif mode == "mixed":
            cost = term + w_run * run / H
        else:  # "run"
            cost = run
        idx = np.argsort(cost)[:topk]
        el = A[idx]; mean = el.mean(0); std = el.std(0) + 1e-2
    return mean[0]


def true_sim_budget(dyn, eps, H, S, iters, topk, mode="terminal", rng_base=7000, steps=WC.CTRL_STEPS):
    succ = []; dists = []
    for ei, (s0, goal) in enumerate(eps):
        rng = np.random.default_rng(rng_base + ei); s = s0.copy()
        for t in range(steps):
            a = cem_true_cost(s, goal, dyn, rng, S, iters, H, topk, mode)
            s = WC.step_state(s, a, dyn)
        d = float(np.linalg.norm(s[:2] - goal)); dists.append(d); succ.append(d < WC.SUCCESS_R)
    return float(np.mean(succ)), float(np.mean(dists)), dists


def joint_oracle_diag(seed=0, dev=torch.device("mps")):
    """Inspect the oracle model on B: 1-step error near/far from goal, single-episode trace."""
    wm = WC.build_models(seed, dev, log=lambda *a: None)
    E, P_jc = wm["E"], wm["P_jc"]
    W = WC.make_probe(wm, dev)
    eps = WC.control_episodes(seed)
    # one-step latent MSE for oracle on B test (already known) and along a rollout
    B_te = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TEST, seed * 1000 + 6))
    zd = WD.encode_dataset(E, B_te, dev)
    cB = torch.tensor([0.0, 1.0], device=dev).expand(zd["prev"].shape[0], 2)
    with torch.no_grad():
        pred = P_jc(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev), cB).cpu()
        print(f"  oracle 1-step B MSE: {float(((pred - zd['nxt'])**2).mean()):.4f}  "
              f"frozen: {float(((wm['P_A'](zd['prev'].to(dev), zd['cur'].to(dev), zd['act'].to(dev)).cpu() - zd['nxt'])**2).mean()):.4f}")
    # Run 4 episodes with the oracle at H=8, S=128, iters=10, topk=16 and print trace
    H, S, iters, topk = 8, 128, 10, 16
    for ei in range(4):
        s0, goal = eps[ei]
        rng = np.random.default_rng(7000 + ei); s = s0.copy()
        with torch.no_grad():
            z0 = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        preds_hist, real_hist = [], []
        for t in range(WC.CTRL_STEPS):
            a = WC.cem_plan(lambda a1, a2, act: P_jc(a1, a2, act, torch.tensor([0.0, 1.0], device=dev).expand(a1.shape[0], 2)),
                            zp, zc, gt, W, rng, dev, S=S, iters=iters, H=H, topk=topk)
            s = WC.step_state(s, a, WD.DYN_B)
            with torch.no_grad():
                znew = E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0)
                pp = WC.probe_pos(znew[None], W)[0].cpu().numpy()
            zp, zc = zc, znew
            real_hist.append(tuple(np.round(s[:2], 2))); preds_hist.append(tuple(np.round(pp, 2)))
        d = float(np.linalg.norm(s[:2] - goal))
        print(f"  ep {ei}: goal={tuple(np.round(goal,2))} final_dist={d:.3f} start={tuple(np.round(s0[:2],2))}")
        print(f"    true pos : {real_hist}")
        print(f"    probe pos: {preds_hist}")


if __name__ == "__main__":
    t_all = time.time()
    eps = WC.control_episodes(0)
    for H in (8, 12):
        print(f"\n=== true_sim H={H} (14 eps, 14 steps; same episodes seed 0) ===")
        for S, it, tk in [(48, 5, 10), (128, 10, 16), (256, 10, 32), (256, 15, 32)]:
            for mode in ("terminal", "mixed", "run"):
                t0 = time.time(); out = []
                for reg, dyn in (("A", WD.DYN_A), ("B", WD.DYN_B)):
                    sc, md, _ = true_sim_budget(dyn, eps, H, S, it, tk, mode, rng_base=7000)
                    out.append(f"{reg}={sc:.2f} (dist {md:.2f})")
                print(f"  S={S:<3} it={it:<2} topk={tk:<2} {mode:<8}: " + "  ".join(out) + f"  ({time.time()-t0:.1f}s)", flush=True)
    print("\n=== RNG variance, true_sim H=8 (S=128 it=10 k=16 terminal) over 4 rng bases ===")
    for reg, dyn in (("A", WD.DYN_A), ("B", WD.DYN_B)):
        ss = [true_sim_budget(dyn, eps, 8, 128, 10, 16, "terminal", rng_base=rb)[0] for rb in (7000, 11000, 15000, 19000)]
        print(f"  {reg}: {ss}")
    print(f"\n=== joint_oracle diagnosis (seed 0) ===")
    joint_oracle_diag(0)
    print(f"\ntotal {time.time()-t_all:.1f}s")
