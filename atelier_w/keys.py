"""Causal hypothesis-selection rules from Experiment 8 (copied verbatim, neutral defaults).

All keys operate over a list of K candidate transition models `preds` (callables
(zp, zc, act) -> z_next) and are fed the episode history after every executed action:
`observe(preds, states, actions, dev)` where states = [z_0, ..., z_t] (CPU tensors) and
actions = [a_0, ..., a_{t-1}] (numpy arrays).  `choose(ep_i)` returns the hypothesis index
for the next action.
"""
from __future__ import annotations

import numpy as np
import torch

ALPHA = 0.2
GUARD_ALPHA = 0.05
GUARD_ENTER = 1.5
GUARD_EXIT = 1.1
BANDIT_ALPHA = 0.5
BANDIT_EPS = 0.15
H_ROLLOUT = 8


class OneStepKey:
    """EWMA of one-step prediction error (Exp 7 key, neutral zero init; ties -> hypothesis 0)."""

    def __init__(self, alpha: float = ALPHA):
        self.s = np.zeros(3)
        self.alpha = alpha

    def choose(self, ep_i: int = 0) -> int:
        return int(np.argmin(self.s))

    def observe(self, preds, states, actions, dev):
        t = len(actions) - 1
        if t < 1:
            return
        zpb, zcb = states[t - 1][None].to(dev), states[t][None].to(dev)
        ab = torch.from_numpy(np.asarray(actions[t], np.float32))[None].to(dev)
        znd = states[t + 1].to(dev)
        for j, f in enumerate(preds):
            with torch.no_grad():
                err = float(((f(zpb, zcb, ab)[0] - znd) ** 2).mean().item())
            self.s[j] = (1 - self.alpha) * self.s[j] + self.alpha * err


class H8Key:
    """EWMA of 8-step rollout prediction error along the actions the controller executed."""

    def __init__(self, h: int = H_ROLLOUT, alpha: float = ALPHA):
        self.h = h
        self.s = np.zeros(3)
        self.alpha = alpha

    def choose(self, ep_i: int = 0) -> int:
        return int(np.argmin(self.s))

    def observe(self, preds, states, actions, dev):
        t = len(actions) - 1
        s0 = t - self.h + 1
        if s0 < 1:
            return
        target = states[t + 1].to(dev)
        for j, f in enumerate(preds):
            with torch.no_grad():
                zp = states[s0 - 1][None].to(dev)
                zc = states[s0][None].to(dev)
                for sidx in range(s0, t + 1):
                    a = torch.from_numpy(np.asarray(actions[sidx], np.float32))[None].to(dev)
                    zn = f(zp, zc, a)
                    zp, zc = zc, zn
                err = float(((zc[0] - target) ** 2).mean().item())
            self.s[j] = (1 - self.alpha) * self.s[j] + self.alpha * err


class GuardKey:
    """P_A unless its slow-EWMA surprise leaves its Academy-validation envelope; then the
    lowest-error write hypothesis."""

    def __init__(self, a_mean, enter: float = GUARD_ENTER, exit_: float = GUARD_EXIT,
                 alpha_fast: float = ALPHA, alpha_slow: float = GUARD_ALPHA):
        self.a_mean = a_mean
        self.tau_hi = enter * a_mean
        self.tau_lo = exit_ * a_mean
        self.alpha_fast = alpha_fast
        self.alpha_slow = alpha_slow
        self.eA = 0.0
        self.s = np.zeros(3)
        self.in_write = False
        self.n_enter = 0
        self.n_write_steps = 0

    def choose(self, ep_i: int = 0) -> int:
        if not self.in_write:
            return 0
        self.n_write_steps += 1
        return 1 + int(np.argmin(self.s[1:]))

    def observe(self, preds, states, actions, dev):
        t = len(actions) - 1
        if t < 1:
            return
        zpb, zcb = states[t - 1][None].to(dev), states[t][None].to(dev)
        ab = torch.from_numpy(np.asarray(actions[t], np.float32))[None].to(dev)
        znd = states[t + 1].to(dev)
        errs = []
        for j, f in enumerate(preds):
            with torch.no_grad():
                errs.append(float(((f(zpb, zcb, ab)[0] - znd) ** 2).mean().item()))
        self.eA = (1 - self.alpha_slow) * self.eA + self.alpha_slow * errs[0]
        for j in range(3):
            self.s[j] = (1 - self.alpha_fast) * self.s[j] + self.alpha_fast * errs[j]
        if not self.in_write and self.eA > self.tau_hi:
            self.in_write = True
            self.n_enter += 1
        elif self.in_write and self.eA < self.tau_lo:
            self.in_write = False


class CostBandit:
    """Episode-level eps-greedy bandit over hypotheses using EWMA realised cost (lower better)."""

    def __init__(self, alpha: float = BANDIT_ALPHA, eps: float = BANDIT_EPS, seed: int = 0):
        self.cost = np.zeros(3)
        self.tried = np.zeros(3, bool)
        self.alpha = alpha
        self.eps = eps
        self.rng = np.random.default_rng(500 + seed)
        self.n_explore = 0

    def choose(self, ep_i: int = 0) -> int:
        if not self.tried.all():
            return int(np.flatnonzero(~self.tried)[0])
        if self.rng.random() < self.eps:
            self.n_explore += 1
            return int(self.rng.integers(3))
        return int(np.argmin(self.cost))

    def update(self, k: int, cost: float):
        if not self.tried[k]:
            self.cost[k] = cost
            self.tried[k] = True
        else:
            self.cost[k] = (1 - self.alpha) * self.cost[k] + self.alpha * cost
