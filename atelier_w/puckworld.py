"""The Atelier W puck world: 32x32 grey images, state [x, y, vx, vy], actions in [-1, 1]^2.

Dynamics regimes (damp, gain, dt):
    A = (0.90, 0.18, 0.12)   Academy / old dynamics
    B = (0.65, 0.45, 0.12)   shifted dynamics (Experiments 2–4, 6–9)
    C = (0.80, 0.30, 0.12)   second shift (Experiments 5, 7–8)

This module is a byte-faithful extraction of the simulator in
`experiments/written_dynamics.py` (which stays frozen as the Exp 2 record).
"""
from __future__ import annotations

import numpy as np
import torch

IMG = 32
LATENT = 32
T = 24
SIGMA = 1.6
DT = 0.12
DYN_A = (0.90, 0.18, DT)
DYN_B = (0.65, 0.45, DT)
DYN_C = (0.80, 0.30, DT)
DYN = {"A": DYN_A, "B": DYN_B, "C": DYN_C}
REGIMES = "ABC"

N_TRAIN, N_VAL, N_TEST = 240, 60, 80
ACADEMY_EPOCHS = 40
NAIVE_EPOCHS = 12
ORACLE_EPOCHS = 60
BATCH = 256
LR = 2e-3
SIG_W = 0.09


def render_states(states: np.ndarray, size: int = IMG) -> np.ndarray:
    """states (..., 4) -> images (..., size, size) with a soft puck blob."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    margin = 3.0
    px = margin + states[..., 0] * (size - 2 * margin - 1)
    py = margin + states[..., 1] * (size - 2 * margin - 1)
    dx = xx[None, None] - px[..., None, None]
    dy = yy[None, None] - py[..., None, None]
    return np.exp(-(dx * dx + dy * dy) / (2 * SIGMA * SIGMA)).astype(np.float32)


def simulate(dyn, n_ep: int, seed: int) -> dict:
    """Roll out n_ep episodes of T steps under a (damp, gain, dt) dynamics tuple."""
    rng = np.random.default_rng(seed)
    damp, gain, dt = dyn
    states = np.zeros((n_ep, T + 1, 4), np.float32)
    actions = np.zeros((n_ep, T, 2), np.float32)
    for e in range(n_ep):
        pos = rng.uniform(0.15, 0.85, 2).astype(np.float32)
        vel = np.zeros(2, np.float32)
        a_prev = np.zeros(2, np.float32)
        states[e, 0] = [pos[0], pos[1], 0, 0]
        for t in range(T):
            a = np.clip(0.5 * a_prev + 0.62 * rng.normal(size=2), -1, 1).astype(np.float32)
            a_prev = a
            vel = damp * vel + gain * a
            pos = pos + dt * vel
            for k in range(2):
                if pos[k] < 0.04:
                    pos[k] = 0.04
                    vel[k] = -0.5 * vel[k]
                if pos[k] > 0.96:
                    pos[k] = 0.96
                    vel[k] = -0.5 * vel[k]
            actions[e, t] = a
            states[e, t + 1] = [pos[0], pos[1], vel[0], vel[1]]
    return {"states": states, "actions": actions, "obs": render_states(states)}


def to_transitions(data: dict) -> dict:
    """(o_{t-1}, o_t, a_t, o_{t+1}) for t = 1 .. T-1, plus state fields."""
    obs, act, st = data["obs"], data["actions"], data["states"]
    prev, cur, nxt, a, sc, sn = [], [], [], [], [], []
    for t in range(1, T):
        prev.append(obs[:, t - 1])
        cur.append(obs[:, t])
        nxt.append(obs[:, t + 1])
        a.append(act[:, t])
        sc.append(st[:, t])
        sn.append(st[:, t + 1])
    cat = lambda xs: torch.from_numpy(np.concatenate(xs, 0))
    return {"prev": cat(prev).unsqueeze(1), "cur": cat(cur).unsqueeze(1),
            "nxt": cat(nxt).unsqueeze(1), "act": cat(a),
            "state_cur": cat(sc), "state_nxt": cat(sn)}


def subset(d: dict, idx) -> dict:
    return {k: v[idx] for k, v in d.items()}
