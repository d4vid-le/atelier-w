#!/usr/bin/env python
"""Atelier W · Experiment 3 — Written Dynamics under its own rollout, and in control.

Does the Experiment-2 written dynamics (keyed quadratic write, −60% one-step B error)
survive (a) multi-step open-loop rollouts and (b) closed-loop CEM planning to a goal
after the dynamics shift?

Same puck world / Academy as written_dynamics.py. Arms:
  frozen_A            Academy predictor P_A, no adaptation
  written_quad_keyed  P_A + keyed closed-form quadratic write (from B), applied on B
  naive_B_1pass       one SGD pass on B
  naive_B             12 epochs SGD on B
  joint_unkeyed       predictor trained on A+B (60 epochs, no key)
  joint_oracle        predictor trained on A+B with regime key (60 epochs, upper bound)
  true_sim / random   planner baselines (CEM on the true simulator; random actions)

Metrics per regime (A = old dynamics, B = shifted dynamics):
  rollout MSE at horizons h = 1, 2, 4, 8, 12, 16 (open-loop from true frames 0,1)
  CEM goal-reaching: success rate (final true distance < 0.12) over 14 steps; mean final distance.

Usage:
  ../atelier/.venv/bin/python experiments/written_control.py --seeds 0 1 2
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import written_dynamics as WD  # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
HORIZONS = [1, 2, 4, 8, 12, 16]
CTRL_STEPS = 14
CTRL_EPISODES = 14
SUCCESS_R = 0.12
CEM_S = 48
CEM_ITERS = 5
CEM_H = 4
CEM_TOPK = 10
ARMS = ["frozen_A", "written_quad_keyed", "written_tanh_keyed", "naive_B_1pass", "naive_B", "joint_unkeyed", "joint_oracle"]


# --------------------------------------------------------------------------- #
# small numpy simulator step (identical to WD.simulate)
# --------------------------------------------------------------------------- #
def step_state(s: np.ndarray, a: np.ndarray, dyn) -> np.ndarray:
    damp, gain, dt = dyn
    vel = damp * s[2:4] + gain * a
    pos = s[0:2] + dt * vel
    pos = pos.copy(); vel = vel.copy()
    for k in range(2):
        if pos[k] < 0.04:
            pos[k] = 0.04; vel[k] = -0.5 * vel[k]
        if pos[k] > 0.96:
            pos[k] = 0.96; vel[k] = -0.5 * vel[k]
    return np.array([pos[0], pos[1], vel[0], vel[1]], dtype=np.float32)


def render_one(s: np.ndarray) -> np.ndarray:
    return WD.render_states(np.asarray([s], dtype=np.float32))[0]   # (32,32)


# --------------------------------------------------------------------------- #
# per-seed: build all models (same seeds / protocol as written_dynamics.py)
# --------------------------------------------------------------------------- #
def fit_quad_write(E, P_A, A_tr, B_tr, B_va, dev):
    """Standardized quadratic features u=[z_{t-1},z_t,a_t]; ridge write of B residual."""
    def encode(d):
        return WD.encode_dataset(E, d, dev)

    EtB, EvB, EtA = encode(B_tr), encode(B_va), encode(A_tr)

    @torch.no_grad()
    def resid(zd):
        pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
        return (zd["nxt"].numpy() - pred).astype(np.float64)

    def u_raw(zd):
        return np.concatenate([zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy()], 1).astype(np.float32)

    U_A = u_raw(EtA)
    mu_u = U_A.mean(0); sd_u = U_A.std(0) + 1e-6
    u_dim = mu_u.shape[0]
    iu = np.triu_indices(u_dim)

    def fq(zd):
        x = (u_raw(zd) - mu_u) / sd_u
        q = (x[:, :, None] * x[:, None, :])[:, iu[0], iu[1]]
        return np.concatenate([x, q, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

    R_tr, R_va = resid(EtB), resid(EvB)
    lams = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    lam = WD.select_lam(fq(EvB), R_va, lams)
    M = WD.ridge_write(fq(EtB), R_tr, lam)
    return {"M": M.astype(np.float32), "mu_u": torch.from_numpy(mu_u.astype(np.float32)),
            "sd_u": torch.from_numpy(sd_u.astype(np.float32)), "iu": iu, "lam": lam}


def fit_tanh_write(E, P_A, A_tr, B_tr, B_va, dev, n_feat=2048, seed=777):
    """Bounded tanh random-feature write of the B residual (rollout-stable sibling)."""
    EtB, EvB, EtA = [WD.encode_dataset(E, d, dev) for d in (B_tr, B_va, A_tr)]

    @torch.no_grad()
    def resid(zd):
        pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
        return (zd["nxt"].numpy() - pred).astype(np.float64)

    def u_raw(zd):
        return np.concatenate([zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy()], 1).astype(np.float32)

    U_A = u_raw(EtA); mu_u = U_A.mean(0); sd_u = U_A.std(0) + 1e-6
    u_dim = mu_u.shape[0]
    rng = np.random.default_rng(seed)
    R = rng.normal(0, 1 / math.sqrt(u_dim), (u_dim, n_feat)).astype(np.float32)
    b = rng.normal(0, 0.5, (n_feat,)).astype(np.float32)

    def ft(zd):
        x = (u_raw(zd) - mu_u) / sd_u
        return np.concatenate([x, np.tanh(x @ R + b), np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

    R_tr, R_va = resid(EtB), resid(EvB)
    lam = WD.select_lam(ft(EvB), R_va, [1.0, 10.0, 100.0, 1000.0, 10000.0])
    M = WD.ridge_write(ft(EtB), R_tr, lam)
    return {"M": M.astype(np.float32), "R": torch.from_numpy(R), "b": torch.from_numpy(b),
            "mu_u": torch.from_numpy(mu_u.astype(np.float32)), "sd_u": torch.from_numpy(sd_u.astype(np.float32)), "lam": lam}


def tanh_feats_torch(zp, zc, act, w, dev):
    u = torch.cat([zp, zc, act], -1)
    x = (u - w["mu_u"].to(dev)) / w["sd_u"].to(dev)
    g = torch.tanh(x @ w["R"].to(dev) + w["b"].to(dev))
    ones = torch.ones((x.shape[0], 1), device=dev)
    return torch.cat([x, g, ones], 1)


def quad_feats_torch(zp, zc, act, w, dev):
    u = torch.cat([zp, zc, act], -1)
    x = (u - w["mu_u"].to(dev)) / w["sd_u"].to(dev)
    i0 = torch.as_tensor(w["iu"][0], device=dev); i1 = torch.as_tensor(w["iu"][1], device=dev)
    q = x[:, i0] * x[:, i1]
    ones = torch.ones((x.shape[0], 1), device=dev)
    return torch.cat([x, q, ones], 1)


def build_models(seed, dev, log=print):
    A_tr = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TRAIN, seed * 1000 + 1))
    A_va = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_VAL, seed * 1000 + 2))
    A_te = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TEST, seed * 1000 + 3))
    B_tr = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TRAIN, seed * 1000 + 4))
    B_va = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_VAL, seed * 1000 + 5))
    B_te = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TEST, seed * 1000 + 6))

    t0 = time.time()
    E, P_A = WD.train_academy(seed, A_tr, dev)
    for p in E.parameters():
        p.requires_grad_(False)
    P_A.eval()
    log(f"  [seed {seed}] academy {time.time() - t0:.1f}s")

    # naive B: 12 epochs (initialized from P_A) and one-pass
    def finetune(epochs, sd):
        torch.manual_seed(seed)
        P = WD.Predictor().to(dev); P.load_state_dict(P_A.state_dict()); P.train()
        opt = torch.optim.Adam(P.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(seed)
        Nb = B_tr["prev"].shape[0]
        for _ in range(epochs):
            perm = torch.randperm(Nb, generator=gen)
            for i in range(0, Nb, WD.BATCH):
                idx = perm[i:i + WD.BATCH]
                zp, zc, zn, a = WD.batched_forward(E, B_tr, idx, dev)
                loss = F.mse_loss(P(zp, zc, a), zn)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        P.eval(); return P

    P_1pass = finetune(1, None)
    P_naive = finetune(WD.NAIVE_EPOCHS, None)

    # joint models (E frozen)
    AB = {k: torch.cat([A_tr[k], B_tr[k]], 0) for k in ("prev", "cur", "nxt", "act")}
    P_ju = WD.train_predictor(seed + 7, E, AB, dev, epochs=WD.ORACLE_EPOCHS, cdim=0, lr=2e-3)
    torch.manual_seed(seed + 11)
    P_jc = WD.Predictor(cdim=2).to(dev)
    opt = torch.optim.Adam(P_jc.parameters(), lr=2e-3)
    Na = A_tr["prev"].shape[0]; Ntot = Na + B_tr["prev"].shape[0]
    gen = torch.Generator().manual_seed(seed + 11)
    for _ in range(WD.ORACLE_EPOCHS):
        perm = torch.randperm(Ntot, generator=gen)
        for i in range(0, Ntot, WD.BATCH):
            idx = perm[i:i + WD.BATCH]
            m = idx < Na
            ia = idx[m]; ib = idx[~m] - Na
            la = lb = 0.0
            if len(ia):
                zpa, zca, zna, aa = WD.batched_forward(E, A_tr, ia, dev)
                ca = torch.zeros(len(ia), 2, device=dev); ca[:, 0] = 1
                la = F.mse_loss(P_jc(zpa, zca, aa, ca), zna)
            if len(ib):
                zpb, zcb, znb, ab = WD.batched_forward(E, B_tr, ib, dev)
                cb = torch.zeros(len(ib), 2, device=dev); cb[:, 1] = 1
                lb = F.mse_loss(P_jc(zpb, zcb, ab, cb), znb)
            loss = la + lb
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    P_jc.eval()

    wquad = fit_quad_write(E, P_A, A_tr, B_tr, B_va, dev)
    wtanh = fit_tanh_write(E, P_A, A_tr, B_tr, B_va, dev)
    log(f"  [seed {seed}] models ready {time.time() - t0:.1f}s (quad lam={wquad['lam']}, tanh lam={wtanh['lam']})")
    return {"E": E, "P_A": P_A, "P_1pass": P_1pass, "P_naive": P_naive, "P_ju": P_ju, "P_jc": P_jc,
            "wquad": wquad, "wtanh": wtanh, "A_tr": A_tr, "A_te": A_te, "B_te": B_te}


# --------------------------------------------------------------------------- #
# rollout curves
# --------------------------------------------------------------------------- #
def rollout_curve(E, pred_fn, episodes, dev, horizons=HORIZONS):
    obs = torch.from_numpy(episodes["obs"]).unsqueeze(2)          # (n,T+1,1,32,32)
    acts = episodes["actions"]
    n, T1 = obs.shape[0], obs.shape[1]
    with torch.no_grad():
        Z = E(obs.reshape(-1, 1, WD.IMG, WD.IMG).to(dev)).reshape(n, T1, WD.LATENT).cpu()
    zp, zc = Z[:, 0], Z[:, 1]
    out = {}
    with torch.no_grad():
        for t in range(1, max(horizons) + 1):
            act = torch.from_numpy(acts[:, t]).float().to(dev)
            pred = pred_fn(zp.to(dev), zc.to(dev), act).cpu()
            if t in horizons:
                out[t] = float(((pred - Z[:, t + 1]) ** 2).mean().item())
            zp, zc = zc, pred
    return out


# --------------------------------------------------------------------------- #
# CEM planning with a learned model (or the true simulator)
# --------------------------------------------------------------------------- #
def make_probe(wm, dev):
    E = wm["E"]
    A_tr = wm["A_tr"]
    with torch.no_grad():
        Z = E(A_tr["cur"].to(dev)).cpu().numpy().astype(np.float64)
        Y = A_tr["state_cur"].numpy().astype(np.float64)   # (N,4): x,y,vx,vy
    X = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    W = np.linalg.solve(X.T @ X + 1e-2 * np.eye(X.shape[1]), X.T @ Y[:, :2])
    return torch.from_numpy(W.astype(np.float32))          # (33,2)


def probe_pos(z, W):
    return torch.cat([z, torch.ones((z.shape[0], 1), device=z.device)], 1) @ W.to(z.device)


def cem_plan(pred_fn, zp, zc, goal_t, W, rng, dev, S=CEM_S, iters=CEM_ITERS, H=CEM_H, topk=CEM_TOPK):
    mean = torch.zeros(H, 2, device=dev)
    std = torch.ones(H, 2, device=dev) * 0.7
    for it in range(iters):
        noise = torch.from_numpy(rng.normal(size=(S, H, 2)).astype(np.float32)).to(dev)
        A = torch.clamp(mean[None] + std[None] * noise, -1.0, 1.0)
        zps = zp[None].expand(S, -1).contiguous(); zcs = zc[None].expand(S, -1).contiguous()
        for j in range(H):
            zn = pred_fn(zps, zcs, A[:, j])
            zps, zcs = zcs, zn
        pos = probe_pos(zcs, W)
        cost = ((pos - goal_t[None]) ** 2).sum(1)
        idx = torch.argsort(cost)[:topk]
        el = A[idx]
        mean = el.mean(0); std = el.std(0) + 1e-2
    return mean[0].detach().cpu().numpy()


def cem_true(s, goal, dyn, rng, dev, S=CEM_S, iters=CEM_ITERS, H=CEM_H, topk=CEM_TOPK):
    """CEM on the true simulator using true positions (upper-bound planner)."""
    mean = np.zeros((H, 2), np.float32); std = np.ones((H, 2), np.float32) * 0.7
    for it in range(iters):
        A = np.clip(mean[None] + std[None] * rng.normal(size=(S, H, 2)), -1, 1).astype(np.float32)
        pos = np.tile(s[None, :], (S, 1))
        for j in range(H):
            for i in range(S):
                ns = step_state(pos[i], A[i, j], dyn)
                pos[i] = ns
        cost = ((pos[:, :2] - goal[None]) ** 2).sum(1)
        idx = np.argsort(cost)[:topk]
        el = A[idx]; mean = el.mean(0); std = el.std(0) + 1e-2
    return mean[0]


def control_episodes(seed):
    rng = np.random.default_rng(seed * 991 + 5)
    eps = []
    for _ in range(CTRL_EPISODES):
        while True:
            s0 = np.array([rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85), 0, 0], np.float32)
            g = rng.uniform(0.15, 0.85, size=2).astype(np.float32)
            if np.linalg.norm(g - s0[:2]) >= 0.3:
                break
        eps.append((s0, g))
    return eps


def run_control(wm, pred_fn, dyn, episodes, W, dev, true_sim=False):
    E = wm["E"]
    succ, dists = [], []
    for ei, (s0, goal) in enumerate(episodes):
        rng = np.random.default_rng(7000 + ei)           # same noise stream for every arm
        s = s0.copy()
        with torch.no_grad():
            z0 = E(torch.from_numpy(render_one(s)).view(1, 1, WD.IMG, WD.IMG).to(dev)).squeeze(0)
        zp, zc = z0.clone(), z0.clone()
        goal_t = torch.from_numpy(goal.astype(np.float32)).to(dev)
        for t in range(CTRL_STEPS):
            if true_sim:
                a = cem_true(s, goal, dyn, rng, dev)
            else:
                a = cem_plan(pred_fn, zp, zc, goal_t, W, rng, dev)
            s = step_state(s, a, dyn)
            if not true_sim:
                with torch.no_grad():
                    znew = E(torch.from_numpy(render_one(s)).view(-1, 1, WD.IMG, WD.IMG).to(dev)).squeeze(0)
                zp, zc = zc, znew
        d = float(np.linalg.norm(s[:2] - goal))
        dists.append(d); succ.append(float(d < SUCCESS_R))
    return {"success": float(np.mean(succ)), "final_dist": float(np.mean(dists))}


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed, dev, log=print):
    t0 = time.time()
    wm = build_models(seed, dev, log)
    E, P_A = wm["E"], wm["P_A"]
    wq = wm["wquad"]; M_t = torch.from_numpy(wq["M"]).to(dev)

    def pred_written(zp, zc, act):
        pred = P_A(zp, zc, act)
        return pred + quad_feats_torch(zp, zc, act, wq, dev) @ M_t

    wt = wm["wtanh"]; Mt = torch.from_numpy(wt["M"]).to(dev)

    def pred_written_tanh(zp, zc, act):
        return P_A(zp, zc, act) + tanh_feats_torch(zp, zc, act, wt, dev) @ Mt

    cA = torch.tensor([1.0, 0.0], device=dev).expand(256, 2)
    cB = torch.tensor([0.0, 1.0], device=dev).expand(256, 2)

    def pred_oracle(regime):
        def f(zp, zc, act):
            c = (cA if regime == "A" else cB)[:zp.shape[0]]
            return wm["P_jc"](zp, zc, act, c)
        return f

    pred_fns = {
        "A": {
            "frozen_A": lambda zp, zc, a: P_A(zp, zc, a),
            "written_quad_keyed": lambda zp, zc, a: P_A(zp, zc, a),
            "written_tanh_keyed": lambda zp, zc, a: P_A(zp, zc, a),
            "naive_B_1pass": lambda zp, zc, a: wm["P_1pass"](zp, zc, a),
            "naive_B": lambda zp, zc, a: wm["P_naive"](zp, zc, a),
            "joint_unkeyed": lambda zp, zc, a: wm["P_ju"](zp, zc, a),
            "joint_oracle": pred_oracle("A"),
        },
        "B": {
            "frozen_A": lambda zp, zc, a: P_A(zp, zc, a),
            "written_quad_keyed": pred_written,
            "written_tanh_keyed": pred_written_tanh,
            "naive_B_1pass": lambda zp, zc, a: wm["P_1pass"](zp, zc, a),
            "naive_B": lambda zp, zc, a: wm["P_naive"](zp, zc, a),
            "joint_unkeyed": lambda zp, zc, a: wm["P_ju"](zp, zc, a),
            "joint_oracle": pred_oracle("B"),
        },
    }

    # ---- rollouts ----------------------------------------------------------
    A_eps = WD.simulate(WD.DYN_A, WD.N_TEST, seed * 1000 + 3)
    B_eps = WD.simulate(WD.DYN_B, WD.N_TEST, seed * 1000 + 6)
    roll = {"A": {}, "B": {}}
    for reg, eps in (("A", A_eps), ("B", B_eps)):
        for arm in ARMS:
            fn = pred_fns[reg][arm]
            roll[reg][arm] = rollout_curve(E, fn, eps, dev)
        log(f"  [seed {seed}] rollouts {reg} done: " + " ".join(
            f"{arm}:{roll[reg][arm][8]:.3f}" for arm in ARMS))

    # ---- control -----------------------------------------------------------
    W = make_probe(wm, dev)
    eps_ctrl = control_episodes(seed)
    ctrl = {"A": {}, "B": {}}
    for reg, dyn in (("A", WD.DYN_A), ("B", WD.DYN_B)):
        for arm in ARMS:
            ctrl[reg][arm] = run_control(wm, pred_fns[reg][arm], dyn, eps_ctrl, W, dev)
        ctrl[reg]["true_sim"] = run_control(wm, None, dyn, eps_ctrl, W, dev, true_sim=True)
        log(f"  [seed {seed}] control {reg}: " + " ".join(
            f"{a}:{ctrl[reg][a]['success']:.2f}" for a in ARMS + ["true_sim"]))
    # random baseline (same episodes)
    for reg, dyn in (("A", WD.DYN_A), ("B", WD.DYN_B)):
        rs = []
        for ei, (s0, goal) in enumerate(eps_ctrl):
            rng = np.random.default_rng(9000 + ei)
            s = s0.copy()
            for _ in range(CTRL_STEPS):
                s = step_state(s, rng.uniform(-1, 1, 2).astype(np.float32), dyn)
            rs.append(float(np.linalg.norm(s[:2] - goal) < SUCCESS_R))
        ctrl[reg]["random"] = {"success": float(np.mean(rs)), "final_dist": 0.0}
    rec = {"seed": seed, "rollouts": {r: {a: {str(h): v[h] for h in HORIZONS} for a, v in roll[r].items()} for r in ("A", "B")},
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
    ctrl = {"A": {}, "B": {}}
    for reg in ("A", "B"):
        for arm in ARMS + ["true_sim", "random"]:
            vals = [r["control"][reg][arm]["success"] for r in records]
            ctrl[reg][arm] = {"success_mean": float(np.mean(vals)),
                              "success_std": float(np.std(vals, ddof=1)) if len(records) > 1 else 0.0}
    return {"rollouts": roll, "control": ctrl}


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
    recs = []
    print(f"[written_control] device={dev} seeds={args.seeds}", flush=True)
    for sd in args.seeds:
        print(f"[written_control] seed {sd}", flush=True)
        recs.append(run_seed(sd, dev))
    agg = aggregate(recs)
    rep = {"project": "Atelier W — The Written Hand", "stage": "experiment 3 — written dynamics under rollout + control",
           "device": str(dev), "total_seconds": time.time() - t0,
           "config": {"seeds": args.seeds, "horizons": HORIZONS, "ctrl_steps": CTRL_STEPS,
                      "ctrl_episodes": CTRL_EPISODES, "success_r": SUCCESS_R, "cem_s": CEM_S, "cem_iters": CEM_ITERS,
                      "cem_h": CEM_H, "cem_topk": CEM_TOPK},
           **agg, "per_seed": recs}
    (out / "written_control_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")
    with open(out / "written_control_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "regime", "arm", "horizon_or_metric", "mean", "std"])
        for reg in ("A", "B"):
            for arm in ARMS:
                for h in HORIZONS:
                    d = agg["rollouts"][reg][arm][str(h)]
                    w.writerow(["rollout_mse", reg, arm, h, f"{d['mean']:.6f}", f"{d['std']:.6f}"])
            for arm in ARMS + ["true_sim", "random"]:
                d = agg["control"][reg][arm]
                w.writerow(["control_success", reg, arm, "final_dist<0.12", f"{d['success_mean']:.4f}", f"{d['success_std']:.4f}"])
    print("\n================ Atelier W — Experiment 3: Rollouts + Control ================")
    for reg in ("A", "B"):
        print(f"\n-- regime {reg} (rollout MSE by horizon) --")
        print(f"{'arm':<20}" + "".join(f"{h:>9}" for h in HORIZONS))
        for arm in ARMS:
            print(f"{arm:<20}" + "".join(f"{agg['rollouts'][reg][arm][str(h)]['mean']:>9.3f}" for h in HORIZONS))
        print(f"{'control success':<20}" + "  ".join(f"{a}={agg['control'][reg][a]['success_mean']:.2f}" for a in ARMS + ["true_sim", "random"]))
    print(f"\nresult: {out / 'written_control_report.json'}")


if __name__ == "__main__":
    main()
