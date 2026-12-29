#!/usr/bin/env python
"""Probe for Pre-10A — how model error becomes optimism and failure (validation pool only).

1) Noise probe: CEM on the TRUE simulator, but the planner's predicted positions are corrupted
   by i.i.d. Gaussian noise sigma (in position units).  Measures success, mean final distance,
   plan optimism gap (realised - predicted cost) as a function of sigma, H = 8 and H = 12.
   Validation episodes 300..311, seed 0.
2) Horizon sweep: anchored write and true simulator on the same validation episodes for
   H in {2, 4, 6, 8, 10, 12} — success, final distance, optimism gap.

Run: ../atelier/.venv/bin/python experiments/control_audit_probe.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atelier_w import cem as CM           # noqa: E402
from atelier_w import models as MD        # noqa: E402
from atelier_w import pools as PL         # noqa: E402
from atelier_w import puckworld as PW     # noqa: E402
from atelier_w import writes as WR        # noqa: E402
import written_control_audit as AUD       # noqa: E402  (experiments/ is on sys.path)

SIGMAS = (0.0, 0.02, 0.05, 0.1, 0.2)
H_SWEEP = (2, 4, 6, 8, 10, 12)
N_EP = 12


def cem_true_noisy(s, goal, dyn, rng, sigma, S=128, iters=10, H=8, topk=16):
    """True-simulator CEM where the planner's predicted positions carry i.i.d. N(0, sigma^2) noise."""
    mean = np.zeros((H, 2), np.float32)
    std = np.ones((H, 2), np.float32) * 0.7
    for _ in range(iters):
        A = np.clip(mean[None] + std[None] * rng.normal(size=(S, H, 2)), -1, 1).astype(np.float32)
        state = np.tile(s[None, :].astype(np.float32), (S, 1))
        run = np.zeros(S, np.float32)
        for j in range(H):
            state = CM.step_states_vec(state, A[:, j], dyn)
            pos = state[:, :2]
            if sigma > 0:
                pos = pos + sigma * rng.normal(size=(S, 2)).astype(np.float32)
            run += ((pos - goal[None]) ** 2).sum(1).astype(np.float32)
        idx = np.argsort(run)[:topk]
        el = A[idx]
        mean = el.mean(0)
        std = el.std(0) + 1e-2
    plan = mean.copy()
    # predicted cost of the returned plan: noisy model, averaged over 16 fresh noise draws for stability
    n_mc = 16
    st = np.tile(s[None, :].astype(np.float32), (n_mc, 1))
    c_pred = np.zeros(n_mc, np.float32)
    for j in range(H):
        st = CM.step_states_vec(st, np.tile(plan[j][None], (n_mc, 1)), dyn)
        pos = st[:, :2]
        if sigma > 0:
            pos = pos + sigma * rng.normal(size=(n_mc, 2)).astype(np.float32)
        c_pred += ((pos - goal[None]) ** 2).sum(1)
    c_real, _ = AUD.true_plan_cost(s, goal, plan, dyn)
    return plan[0], float(c_pred.mean()), float(c_real)


def run_noise_probe(episodes):
    print("\n=== Noise probe: CEM on true simulator with position noise sigma (validation eps 300..311, seed 0) ===")
    print(f"{'H':>3} {'sigma':>6} {'succ':>6} {'dist':>7} {'c_pred':>8} {'c_real':>8} {'gap':>8} {'opt%':>6}")
    for H in (8, 12):
        for sigma in SIGMAS:
            succ, dists, gaps, cps, crs = [], [], [], [], []
            for idx, s0, goal in episodes:
                rng = np.random.default_rng(PL.control_rng_seed(idx))
                s = s0.copy()
                g_pred, g_real = [], []
                for _ in range(CM.CTRL_STEPS):
                    a, cp, cr = cem_true_noisy(s, goal.astype(np.float32), PW.DYN_A, rng, sigma, 128, 10, H, 16)
                    g_pred.append(cp); g_real.append(cr)
                    s = CM.step_state(s, a, PW.DYN_A)
                d = float(np.linalg.norm(s[:2] - goal))
                succ.append(float(d < CM.SUCCESS_R)); dists.append(d)
                cp_m, cr_m = float(np.mean(g_pred)), float(np.mean(g_real))
                gaps.append(cr_m - cp_m); cps.append(cp_m); crs.append(cr_m)
            print(f"{H:>3} {sigma:>6.2f} {np.mean(succ):>6.3f} {np.mean(dists):>7.4f} {np.mean(cps):>8.4f} "
                  f"{np.mean(crs):>8.4f} {np.mean(gaps):>8.4f} {np.mean(np.array(crs) > np.array(cps))*100:>5.0f}%", flush=True)


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    dev = torch.device("cpu")
    eps = PL.control_pool_with_indices(0, "validation")[:N_EP]
    run_noise_probe(eps)

    print("\n=== Horizon sweep (validation eps 300..311, seed 0): anchored write vs true simulator ===")
    A_tr = PL.sim_transitions(0, "A", "train")
    B_tr = PL.sim_transitions(0, "B", "train")
    B_va = PL.sim_transitions(0, "B", "val")
    E, P_A = MD.train_academy(0, A_tr, dev)
    wt = WR.fit_tanh_write(E, P_A, A_tr, B_tr, B_va, dev)
    an = WR.fit_anchored(E, P_A, 0, dev, wt)
    wt_dev = WR.write_tensors(wt, dev)
    g, _ = WR.select_gamma(E, P_A, wt_dev, an["M"], 0, dev)
    pred = WR.write_pred_fn(P_A, wt_dev, an["M"], g, dev)
    W = CM.make_probe(E, A_tr, dev)
    print(f"anchored write: lam={an['lam']:g} gamma={g:g}")
    print(f"{'arm':<10} {'H':>3} {'regime':>6} {'succ':>6} {'dist':>7} {'gap':>8} {'opt%':>6}")
    for arm, true_sim, pf in (("anchored", False, pred), ("true_sim", True, None)):
        for reg, dyn in (("A", PW.DYN_A), ("B", PW.DYN_B)):
            for H in H_SWEEP:
                t1 = time.time()
                r = AUD.eval_arm(E, W, dev, pf, eps, dyn, H, true_sim=true_sim)
                print(f"{arm:<10} {H:>3} {reg:>6} {r['success']:>6.3f} {r['final_dist']:>7.4f} "
                      f"{r.get('gap_plan_mean', float('nan')):>8.4f} {r.get('optimistic_frac', 0)*100:>5.0f}% ({time.time()-t1:.1f}s)",
                      flush=True)
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
