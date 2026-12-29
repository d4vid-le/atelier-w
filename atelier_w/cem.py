"""CEM planner, probe, rollout curves, control-episode pools (Experiments 3–9 protocols).

All planner math reproduces `written_longhorizon.py` / `written_ensemble.py`:
running stage cost = sum over the horizon of squared probe-position errors; the planner
minimises that cost over H-step action sequences with S samples, `iters` CEM iterations and
top-k elites, executes the first action, and re-plans after each environment step.
"""
from __future__ import annotations

import numpy as np
import torch

from . import models as MD
from . import puckworld as PW

SUCCESS_R = 0.12
CTRL_STEPS = 14
PLAN_S, PLAN_ITERS, PLAN_H, PLAN_TOPK = 128, 10, 8, 16
LEGACY_S, LEGACY_ITERS, LEGACY_H, LEGACY_TOPK = 48, 5, 4, 10


# --------------------------------------------------------------------------- #
# simulator step / render / probe
# --------------------------------------------------------------------------- #
def step_state(s: np.ndarray, a: np.ndarray, dyn) -> np.ndarray:
    damp, gain, dt = dyn
    vel = damp * s[2:4] + gain * a
    pos = s[0:2] + dt * vel
    pos = pos.copy()
    vel = vel.copy()
    for k in range(2):
        if pos[k] < 0.04:
            pos[k] = 0.04
            vel[k] = -0.5 * vel[k]
        if pos[k] > 0.96:
            pos[k] = 0.96
            vel[k] = -0.5 * vel[k]
    return np.array([pos[0], pos[1], vel[0], vel[1]], dtype=np.float32)


def step_states_vec(S: np.ndarray, A: np.ndarray, dyn) -> np.ndarray:
    """Vectorised step_state for a batch of states (S, 4) and actions (S, 2)."""
    damp, gain, dt = dyn
    vel = damp * S[:, 2:4] + gain * A
    pos = S[:, 0:2] + dt * vel
    pos = pos.copy()
    vel = vel.copy()
    for k in range(2):
        lo = pos[:, k] < 0.04
        hi = pos[:, k] > 0.96
        pos[lo, k] = 0.04
        vel[lo, k] = -0.5 * vel[lo, k]
        pos[hi, k] = 0.96
        vel[hi, k] = -0.5 * vel[hi, k]
    return np.concatenate([pos, vel], 1).astype(np.float32)


def render_one(s: np.ndarray) -> np.ndarray:
    return PW.render_states(np.asarray([s], dtype=np.float32))[0]


@torch.no_grad()
def make_probe(E, A_tr: dict, dev, ridge: float = 1e-2) -> torch.Tensor:
    """Linear probe z -> (x, y) fit on A training latents (33 x 2)."""
    Z = E(A_tr["cur"].to(dev)).cpu().numpy().astype(np.float64)
    Y = A_tr["state_cur"].numpy().astype(np.float64)
    X = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    W = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ Y[:, :2])
    return torch.from_numpy(W.astype(np.float32))


def probe_pos(z: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return torch.cat([z, torch.ones((z.shape[0], 1), device=z.device)], 1) @ W.to(z.device)


# --------------------------------------------------------------------------- #
# CEM
# --------------------------------------------------------------------------- #
def cem_plan_cost(pred_fn, zp, zc, goal_t, W, rng, dev, S=PLAN_S, iters=PLAN_ITERS, H=PLAN_H,
                  topk=PLAN_TOPK, cost_mode: str = "run"):
    """CEM in latent space.

    cost_mode='run'      : sum over H steps of squared probe-position errors (Exp 6–9 default)
    cost_mode='terminal' : squared probe-position error at step H only (Exp 3/4 objective)
    """
    mean = torch.zeros(H, 2, device=dev)
    std = torch.ones(H, 2, device=dev) * 0.7
    for _ in range(iters):
        noise = torch.from_numpy(rng.normal(size=(S, H, 2)).astype(np.float32)).to(dev)
        A = torch.clamp(mean[None] + std[None] * noise, -1.0, 1.0)
        zps = zp[None].expand(S, -1).contiguous()
        zcs = zc[None].expand(S, -1).contiguous()
        run = torch.zeros(S, device=dev)
        for j in range(H):
            zn = pred_fn(zps, zcs, A[:, j])
            zps, zcs = zcs, zn
            if cost_mode == "run":
                pos = probe_pos(zcs, W)
                run = run + ((pos - goal_t[None]) ** 2).sum(1)
        if cost_mode == "run":
            cost = run
        else:
            pos = probe_pos(zcs, W)
            cost = ((pos - goal_t[None]) ** 2).sum(1)
        idx = torch.argsort(cost)[:topk]
        el = A[idx]
        mean = el.mean(0)
        std = el.std(0) + 1e-2
    return mean[0].detach().cpu().numpy()


def cem_true_cost(s, goal, dyn, rng, S=PLAN_S, iters=PLAN_ITERS, H=PLAN_H, topk=PLAN_TOPK,
                  cost_mode: str = "run"):
    """CEM on the true simulator using true positions."""
    mean = np.zeros((H, 2), np.float32)
    std = np.ones((H, 2), np.float32) * 0.7
    for _ in range(iters):
        A = np.clip(mean[None] + std[None] * rng.normal(size=(S, H, 2)), -1, 1).astype(np.float32)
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
        el = A[idx]
        mean = el.mean(0)
        std = el.std(0) + 1e-2
    return mean[0]


def cem_plan_cost_plan(pred_fn, zp, zc, goal_t, W, rng, dev, S=PLAN_S, iters=PLAN_ITERS,
                       H=PLAN_H, topk=PLAN_TOPK, cost_mode: str = "run"):
    """Same loop as `cem_plan_cost`, but also returns the chosen elite-mean PLAN (H, 2), its
    predicted running cost and per-step predicted squared goal distances (optimism-gap audit)."""
    mean = torch.zeros(H, 2, device=dev)
    std = torch.ones(H, 2, device=dev) * 0.7
    for _ in range(iters):
        noise = torch.from_numpy(rng.normal(size=(S, H, 2)).astype(np.float32)).to(dev)
        A = torch.clamp(mean[None] + std[None] * noise, -1.0, 1.0)
        zps = zp[None].expand(S, -1).contiguous()
        zcs = zc[None].expand(S, -1).contiguous()
        run = torch.zeros(S, device=dev)
        for j in range(H):
            zn = pred_fn(zps, zcs, A[:, j])
            zps, zcs = zcs, zn
            if cost_mode == "run":
                pos = probe_pos(zcs, W)
                run = run + ((pos - goal_t[None]) ** 2).sum(1)
        if cost_mode == "run":
            cost = run
        else:
            pos = probe_pos(zcs, W)
            cost = ((pos - goal_t[None]) ** 2).sum(1)
        idx = torch.argsort(cost)[:topk]
        el = A[idx]
        mean = el.mean(0)
        std = el.std(0) + 1e-2
    plan = mean.detach()
    with torch.no_grad():
        zps, zcs = zp[None].to(dev), zc[None].to(dev)
        prof = []
        for j in range(H):
            zn = pred_fn(zps, zcs, plan[j][None])
            zps, zcs = zcs, zn
            pos = probe_pos(zcs, W)
            prof.append(float(((pos - goal_t[None]) ** 2).sum().item()))
    c_pred = float(sum(prof)) if cost_mode == "run" else float(prof[-1])
    return mean[0].detach().cpu().numpy(), plan.cpu().numpy(), c_pred, np.asarray(prof, np.float32)


def cem_true_cost_plan(s, goal, dyn, rng, S=PLAN_S, iters=PLAN_ITERS, H=PLAN_H, topk=PLAN_TOPK,
                       cost_mode: str = "run"):
    """True-simulator CEM returning (first action, elite-mean plan, predicted cost, per-step profile)."""
    mean = np.zeros((H, 2), np.float32)
    std = np.ones((H, 2), np.float32) * 0.7
    for _ in range(iters):
        A = np.clip(mean[None] + std[None] * rng.normal(size=(S, H, 2)), -1, 1).astype(np.float32)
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
        el = A[idx]
        mean = el.mean(0)
        std = el.std(0) + 1e-2
    st = s.copy()
    prof = []
    for j in range(H):
        st = step_state(st, mean[j], dyn)
        prof.append(float(((st[:2] - goal[None]) ** 2).sum()))
    c_pred = float(sum(prof)) if cost_mode == "run" else float(prof[-1])
    return mean[0].copy(), mean.copy(), c_pred, np.asarray(prof, np.float32)


# --------------------------------------------------------------------------- #
# ensemble CEM (Exp 9): pessimistic cost = mean_k C_k + beta * std_k C_k
# --------------------------------------------------------------------------- #
def member_step(P_A, mem, zp, zc, act, dev):
    """One-step prediction of an ensemble member (mem tensors on device)."""
    u = torch.cat([zp, zc, act], -1)
    x = (u - mem["mu_u"]) / mem["sd_u"]
    g = torch.tanh(x @ mem["R"] + mem["b"])
    ones = torch.ones((x.shape[0], 1), device=dev)
    return P_A(zp, zc, act) + torch.cat([x, g, ones], 1) @ mem["M"]


def cem_plan_ensemble(P_A, members, W, zp, zc, goal_t, rng, dev, S=PLAN_S, iters=PLAN_ITERS,
                      H=PLAN_H, topk=PLAN_TOPK, beta: float = 0.0):
    """Ensemble CEM: each member rolls out its own latent trajectory; cost mean + beta*std."""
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
                pos = probe_pos(zcs, W)
                ck = ck + ((pos - goal_t[None]) ** 2).sum(1)
            C[:, k] = ck
        cost = C.mean(1)
        if beta > 0.0 and K > 1:
            cost = cost + beta * C.std(1, unbiased=True)
        idx = torch.argsort(cost)[:topk]
        el = A[idx]
        mean = el.mean(0)
        std = el.std(0) + 1e-2
    return mean[0].detach().cpu().numpy()


# --------------------------------------------------------------------------- #
# rollouts and control episodes
# --------------------------------------------------------------------------- #
def rollout_curve(E, pred_fn, episodes: dict, dev, horizons=(1, 2, 4, 8, 12, 16)):
    """Open-loop rollout latent MSE on `episodes` (dict with obs/actions) at the given horizons."""
    obs = torch.from_numpy(episodes["obs"]).unsqueeze(2)
    acts = episodes["actions"]
    n, T1 = obs.shape[0], obs.shape[1]
    with torch.no_grad():
        Z = E(obs.reshape(-1, 1, PW.IMG, PW.IMG).to(dev)).reshape(n, T1, PW.LATENT).cpu()
    zp, zc = Z[:, 0].to(dev), Z[:, 1].to(dev)
    out = {}
    with torch.no_grad():
        for t in range(1, max(horizons) + 1):
            act = torch.from_numpy(acts[:, t]).float().to(dev)
            pred = pred_fn(zp, zc, act)
            if t in horizons:
                out[t] = float(((pred - Z[:, t + 1].to(dev)) ** 2).mean().item())
            zp, zc = zc, pred
    return out


def control_episodes_n(seed: int, n: int):
    """Deterministic stream of control episodes (start, goal) — same RNG stream as Exp 3–9.

    rng = default_rng(seed * 991 + 5); start in [0.15, 0.85]^2, goal uniform, |goal - start| >= 0.3.
    """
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


@torch.no_grad()
def encode_state(E, s: np.ndarray, dev) -> torch.Tensor:
    """Encode a single simulator state -> CPU latent (32,)."""
    return E(torch.from_numpy(render_one(s)).view(1, 1, PW.IMG, PW.IMG).to(dev)).squeeze(0).cpu()
