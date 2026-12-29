#!/usr/bin/env python
"""Probe for Atelier W experiment 8 — two diagnostics behind the selection rules.

1) Guard envelope.  P_A one-step error EWMA (alpha = 0.05) on A validation data vs B/C data:
   how much does the old-regime surprise envelope overlap the shifted regimes?  (Explains why a
   P_A-surprise guard leaks into write mode on A and misses C.)
2) Control leaderboard.  Closed-loop success of the three anchored hypotheses (P_A, anchored-B
   write, anchored-C write) on fresh episodes (indices 200..223) for each regime, seeds 0 and 1:
   which hypothesis actually controls best per regime, and how does that relate to prediction
   error?  (Seed-dependent on A.)

Run: ../atelier/.venv/bin/python experiments/written_key_rules_probe.py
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
import written_sequence as WS            # noqa: E402
import written_stream_control as SC      # noqa: E402

ROOT = HERE.parent
DEV = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
N_FRESH = 24
EP_START = 200


@torch.no_grad()
def pa_error_series(E, P_A, dyn, n_ep, data_seed, dev, alpha=0.05):
    data = WD.simulate(dyn, n_ep, data_seed)
    obs = torch.from_numpy(data["obs"]); acts = data["actions"]
    n, T1 = obs.shape[0], obs.shape[1]
    Z = E(obs.reshape(-1, 1, 32, 32).to(dev)).reshape(n, T1, 32).cpu()
    errs = []
    for ep in range(n):
        zp = Z[ep, 0:T1 - 2].to(dev)
        zc = Z[ep, 1:T1 - 1].to(dev)
        zn = Z[ep, 2:T1].cpu()
        a = torch.from_numpy(acts[ep, 1:T1 - 1]).to(dev)
        pred = P_A(zp, zc, a).cpu()
        errs.append(((pred - zn) ** 2).mean(1).numpy())
    er = np.concatenate(errs)
    ew = np.empty_like(er)
    s = 0.0
    for i, v in enumerate(er):
        s = (1 - alpha) * s + alpha * float(v)
        ew[i] = s
    return er, ew


def control_success(E, pred_fn, W, episodes_idx, episodes_all, dyn, dev):
    succ = []; dists = []
    for ep_i in episodes_idx:
        s0, goal = episodes_all[ep_i]
        rng = np.random.default_rng(7000 + ep_i)
        s = s0.copy()
        z0 = SC._encode_one(E, s, dev)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        for _ in range(WC.CTRL_STEPS):
            with torch.no_grad():
                a = WL.cem_plan_cost(pred_fn, zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                     S=SC.S_PLAN, iters=SC.ITERS_PLAN, H=SC.H_PLAN, topk=SC.TOPK_PLAN,
                                     cost_mode="run")
            s = WC.step_state(s, a, dyn)
            znew = SC._encode_one(E, s, dev)
            zp, zc = zc, znew
        d = float(np.linalg.norm(s[:2] - goal))
        succ.append(float(d < WC.SUCCESS_R)); dists.append(d)
    return float(np.mean(succ)), float(np.mean(dists))


def main():
    t_all = time.time()
    dyns = {"A": WD.DYN_A, "B": WD.DYN_B, "C": WS.DYN_C}
    for seed in (0, 1):
        t0 = time.time()
        wm = WC.build_models(seed, DEV, log=lambda *a: None)
        E, P_A = wm["E"], wm["P_A"]
        wt = wm["wtanh"]; wt_dev = WL.device_w(wt, DEV)
        mu = wt["mu_u"].numpy().astype(np.float32); sd = wt["sd_u"].numpy().astype(np.float32)
        R = wt["R"].numpy().astype(np.float32); b = wt["b"].numpy().astype(np.float32)
        MB, _ = WS.fit_write(E, P_A, "B", True, DEV, mu, sd, R, b, seed)
        MC, _ = WS.fit_write(E, P_A, "C", True, DEV, mu, sd, R, b, seed)

        print(f"\n===== seed {seed} =====", flush=True)
        # ---- 1) guard envelope ------------------------------------------------
        erA, ewA = pa_error_series(E, P_A, WD.DYN_A, WD.N_VAL, seed * 1000 + 2, DEV)
        erB, ewB = pa_error_series(E, P_A, WD.DYN_B, 30, seed * 1000 + 5, DEV)
        erC, ewC = pa_error_series(E, P_A, WS.DYN_C, 30, seed * 1000 + 9, DEV)
        a_mean = float(erA.mean()); enter = 1.5 * a_mean; exit_ = 1.1 * a_mean
        print(f"guard envelope: A-val mean 1-step P_A error = {a_mean:.4f}  (enter > {enter:.4f}, exit < {exit_:.4f})")
        print(f"  A-val EWMA q50/75/90/95/99 = {np.round(np.quantile(ewA, [.5, .75, .9, .95, .99]), 4)}")
        for nm, ew in (("A-val", ewA), ("B-val", ewB), ("C-val", ewC)):
            print(f"  {nm}: EWMA q50={np.median(ew):.4f}  frac>enter={np.mean(ew > enter):.3f}  frac<exit={np.mean(ew < exit_):.3f}")

        # ---- 2) control leaderboard on fresh episodes ------------------------
        preds = SC.make_preds(P_A, wt_dev, MB, MC, DEV)
        names = ["P_A", "anch_B", "anch_C"]
        W = WC.make_probe(wm, DEV)
        all_eps = WL.control_episodes_n(seed, EP_START + N_FRESH)
        idx = list(range(EP_START, EP_START + N_FRESH))
        tab = {}
        for reg in "ABC":
            for nm, f in zip(names, preds):
                t1 = time.time()
                sc, md = control_success(E, f, W, idx, all_eps, dyns[reg], DEV)
                tab[(reg, nm)] = (sc, md)
                print(f"  leaderboard regime {reg}  {nm:<7} success {sc:.3f}  dist {md:.3f}  ({time.time()-t1:.1f}s)", flush=True)
        print(f"seed {seed} leaderboard rows = regimes, cols = P_A / anch_B / anch_C (success):")
        for reg in "ABC":
            print(f"  {reg}: " + "  ".join(f"{tab[(reg, nm)][0]:.3f}" for nm in names) +
                  "   dist: " + "  ".join(f"{tab[(reg, nm)][1]:.3f}" for nm in names))
        print(f"seed {seed} probe time {time.time()-t0:.1f}s", flush=True)
    print(f"\ntotal {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
