#!/usr/bin/env python
"""Atelier W · Experiment 2 — Written Dynamics.

Does a closed-form write adapt a small world model's *dynamics* after a
dynamics shift, where static-frame residuals failed (Experiment 1)?

Toy world  "puck": state [x, y, vx, vy]; action a in [-1, 1]^2; 32x32 grey images.
  Academy dynamics A:  v' = damp*v + gain*a ; x' = x + dt*v'   (damp=0.90, gain=0.18, dt=0.12)
  Shift dynamics   B:  damp=0.65, gain=0.45, dt=0.12           (different damping + action gain)
Dynamics shift changes the transition law; the visual appearance is identical.

Model (LeWM-style, tiny):
  Encoder E:  32x32 -> 32-d latent z (3 convs + linear)
  Predictor P: [z_{t-1}, z_t, a_t] -> z_{t+1} (MLP)
  Loss: next-embedding MSE + SIGReg(z)  (anti-collapse)

Protocol: Academy on A (E + P learned jointly; then E frozen for all arms).
After the shift to B:
  frozen_A          : P_A unchanged
  naive_B           : SGD fine-tune P on B (12 epochs, 1 pass = same data, epochs>1)
  written_unkeyed   : freeze P_A; closed-form cumulative ridge write r = z_{t+1} - P_A(z_{t-1}, z_t, a_t)
                      from phi = [z_{t-1}, z_t, a_t, 1] on B (one pass, 0 epochs); applied everywhere
  written_anchored  : same write fitted on B residuals + A residuals (no forgetting anchor)
  written_keyed     : same write as written_unkeyed, applied only when the regime key = B
                      (oracle key; A path untouched)
  joint_unkeyed     : a fresh predictor trained on A+B jointly without context (conflict control)
  joint_oracle      : a fresh predictor trained on A+B jointly with a 2-d regime key (upper bound)

Outputs: results/written_dynamics_report.json, written_dynamics_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

IMG = 32
LATENT = 32
T = 24
SIGMA = 1.6
DT = 0.12
DYN_A = (0.90, 0.18, DT)          # damp, gain, dt
DYN_B = (0.65, 0.45, DT)
N_TRAIN, N_VAL, N_TEST = 240, 60, 80
ACADEMY_EPOCHS = 40
NAIVE_EPOCHS = 12
ORACLE_EPOCHS = 60
BATCH = 256
LR = 2e-3
SIG_W = 0.09


# --------------------------------------------------------------------------- #
# world
# --------------------------------------------------------------------------- #
def render_states(states: np.ndarray, size: int = IMG) -> np.ndarray:
    """states (...,4) -> images (...,size,size) with a soft puck blob."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    margin = 3.0
    px = margin + states[..., 0] * (size - 2 * margin - 1)
    py = margin + states[..., 1] * (size - 2 * margin - 1)
    dx = xx[None, None] - px[..., None, None]
    dy = yy[None, None] - py[..., None, None]
    return np.exp(-(dx * dx + dy * dy) / (2 * SIGMA * SIGMA)).astype(np.float32)


def simulate(dyn, n_ep: int, seed: int) -> dict:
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
                    pos[k] = 0.04; vel[k] = -0.5 * vel[k]
                if pos[k] > 0.96:
                    pos[k] = 0.96; vel[k] = -0.5 * vel[k]
            actions[e, t] = a
            states[e, t + 1] = [pos[0], pos[1], vel[0], vel[1]]
    return {"states": states, "actions": actions, "obs": render_states(states)}


def to_transitions(data: dict) -> dict:
    """(o_{t-1}, o_t, a_t, o_{t+1}) for t = 1 .. T-1, plus state fields."""
    obs, act, st = data["obs"], data["actions"], data["states"]
    prev, cur, nxt, a, sc, sn = [], [], [], [], [], []
    for t in range(1, T):
        prev.append(obs[:, t - 1]); cur.append(obs[:, t]); nxt.append(obs[:, t + 1])
        a.append(act[:, t]); sc.append(st[:, t]); sn.append(st[:, t + 1])
    cat = lambda xs: torch.from_numpy(np.concatenate(xs, 0))
    return {"prev": cat(prev).unsqueeze(1), "cur": cat(cur).unsqueeze(1),
            "nxt": cat(nxt).unsqueeze(1), "act": cat(a),
            "state_cur": cat(sc), "state_nxt": cat(sn)}


def subset(d: dict, idx) -> dict:
    return {k: v[idx] for k, v in d.items()}


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class Encoder(nn.Module):
    def __init__(self, d: int = LATENT):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.GELU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
        )
        self.fc = nn.Linear(64 * 4 * 4, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).flatten(1))


class Predictor(nn.Module):
    def __init__(self, z: int = LATENT, a: int = 2, cdim: int = 0, h: int = 128):
        super().__init__()
        self.cdim = cdim
        self.net = nn.Sequential(nn.Linear(2 * z + a + cdim, h), nn.GELU(),
                                 nn.Linear(h, h), nn.GELU(), nn.Linear(h, z))

    def forward(self, z1, z2, a, c=None):
        x = torch.cat([z1, z2, a], -1)
        if self.cdim:
            x = torch.cat([x, c], -1)
        return self.net(x)


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer (Epps-Pulley over random projections)."""

    def __init__(self, knots: int = 17, num_proj: int = 256):
        super().__init__()
        t = torch.linspace(0, 3, knots)
        dt = 3.0 / (knots - 1)
        w = torch.full((knots,), 2 * dt); w[0] = dt; w[-1] = dt
        phi = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t); self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)
        self.num_proj = num_proj

    def forward(self, z: torch.Tensor) -> torch.Tensor:   # z (N, D)
        A = torch.randn(z.size(-1), self.num_proj, device=z.device)
        A = A / A.norm(dim=0, keepdim=True)
        x = (z @ A).unsqueeze(-1) * self.t
        err = (x.cos().mean(0) - self.phi).square() + x.sin().mean(0).square()
        return ((err @ self.weights).mean()) * z.size(0)   # LeWM scales by batch size


# --------------------------------------------------------------------------- #
# training / evaluation
# --------------------------------------------------------------------------- #
def batched_forward(E, d, idx, dev):
    return (E(d["prev"][idx].to(dev)), E(d["cur"][idx].to(dev)),
            E(d["nxt"][idx].to(dev)), d["act"][idx].to(dev))


def train_academy(seed: int, Atr: dict, dev) -> tuple[Encoder, Predictor]:
    torch.manual_seed(seed)
    E = Encoder().to(dev); P = Predictor().to(dev)
    opt = torch.optim.Adam(list(E.parameters()) + list(P.parameters()), lr=LR)
    sig = SIGReg().to(dev)
    N = Atr["prev"].shape[0]
    gen = torch.Generator().manual_seed(seed)
    for _ in range(ACADEMY_EPOCHS):
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, BATCH):
            idx = perm[i:i + BATCH]
            zp, zc, zn, a = batched_forward(E, Atr, idx, dev)
            loss = F.mse_loss(P(zp, zc, a), zn) + SIG_W * sig(zn)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    E.eval(); P.eval()
    return E, P


def train_predictor(seed: int, E: Encoder, dataset: dict, dev, *, epochs: int,
                    cdim: int = 0, lr: float = 1e-3) -> Predictor:
    torch.manual_seed(seed)
    P = Predictor(cdim=cdim).to(dev)
    opt = torch.optim.Adam(P.parameters(), lr=lr)
    N = dataset["prev"].shape[0]
    gen = torch.Generator().manual_seed(seed)
    c = None
    if cdim:
        c0 = torch.zeros(N, cdim, device=dev); c0[:, 0] = 1.0
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, BATCH):
            idx = perm[i:i + BATCH]
            zp, zc, zn, a = batched_forward(E, dataset, idx, dev)
            cc = c0[idx.to(dev)] if cdim else None
            loss = F.mse_loss(P(zp, zc, a, cc), zn)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    P.eval()
    return P


@torch.no_grad()
def latent_mse(E, P, data, dev, c=None) -> float:
    N = data["prev"].shape[0]; se = 0.0
    for i in range(0, N, 512):
        sl = slice(i, i + 512)
        zp = E(data["prev"][sl].to(dev)); zc = E(data["cur"][sl].to(dev)); zn = E(data["nxt"][sl].to(dev)); a = data["act"][sl].to(dev)
        cc = c[sl].to(dev) if c is not None else None
        se += float(((P(zp, zc, a, cc) - zn) ** 2).sum().item())
    return se / (N * LATENT)


@torch.no_grad()
def encode_dataset(E, data, dev) -> dict:
    N = data["prev"].shape[0]
    out = {}
    for k in ("prev", "cur", "nxt"):
        zs = []
        for i in range(0, N, 1024):
            zs.append(E(data[k][i:i + 1024].to(dev)).cpu())
        out[k] = torch.cat(zs)
    out["act"] = data["act"]
    out["state_cur"] = data["state_cur"]
    return out


def ridge_write(Phi: np.ndarray, R: np.ndarray, lam: float) -> np.ndarray:
    D = Phi.shape[1]
    A = Phi.T @ Phi + lam * np.eye(D)
    B = Phi.T @ R
    return np.linalg.solve(A, B)


def select_lam(Phi_val, R_val, lams):
    best = None
    for lam in lams:
        M = ridge_write(Phi_val, R_val, lam)
        mse = float(((Phi_val @ M - R_val) ** 2).mean())
        if best is None or mse < best[1]:
            best = (lam, mse)
    return best[0]


def linear_probe_r2(z_tr, y_tr, z_te, y_te):
    X = np.concatenate([z_tr, np.ones((len(z_tr), 1))], 1).astype(np.float64)
    W = np.linalg.solve(X.T @ X + 1e-3 * np.eye(X.shape[1]), X.T @ y_tr.astype(np.float64))
    pred = np.concatenate([z_te, np.ones((len(z_te), 1))], 1) @ W
    ss_res = ((pred - y_te) ** 2).sum(0); ss_tot = ((y_te - y_te.mean(0)) ** 2).sum(0)
    return (1 - ss_res / ss_tot).round(3).tolist()


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, dev, log=print) -> dict:
    t0 = time.time()
    rec = {"seed": seed, "arms": {}, "seconds": {}}
    # data
    A_tr = to_transitions(simulate(DYN_A, N_TRAIN, seed * 1000 + 1))
    A_va = to_transitions(simulate(DYN_A, N_VAL, seed * 1000 + 2))
    A_te = to_transitions(simulate(DYN_A, N_TEST, seed * 1000 + 3))
    B_tr = to_transitions(simulate(DYN_B, N_TRAIN, seed * 1000 + 4))
    B_va = to_transitions(simulate(DYN_B, N_VAL, seed * 1000 + 5))
    B_te = to_transitions(simulate(DYN_B, N_TEST, seed * 1000 + 6))

    # Academy on A
    E, P_A = train_academy(seed, A_tr, dev)
    for p in E.parameters():
        p.requires_grad_(False)
    base = {
        "frozen_A_A": latent_mse(E, P_A, A_te, dev),
        "frozen_A_B": latent_mse(E, P_A, B_te, dev),
    }
    rec["arms"]["frozen_A"] = base
    # state probe diagnostic on the Academy encoder
    with torch.no_grad():
        zA_tr = E(A_tr["cur"].to(dev)).cpu().numpy(); zA_te = E(A_te["cur"].to(dev)).cpu().numpy()
        zB_te = E(B_te["cur"].to(dev)).cpu().numpy()
    rec["probe_r2_A_test"] = linear_probe_r2(zA_tr, A_tr["state_cur"].numpy(), zA_te, A_te["state_cur"].numpy())
    rec["probe_r2_B_test"] = linear_probe_r2(zA_tr, A_tr["state_cur"].numpy(), zB_te, B_te["state_cur"].numpy())
    log(f"  [seed {seed}] academy frozen_A: A={base['frozen_A_A']:.4f} B={base['frozen_A_B']:.4f}  "
        f"probeR2 A={rec['probe_r2_A_test']} B={rec['probe_r2_B_test']}")

    # ---- naive SGD fine-tune predictor on B --------------------------------
    torch.manual_seed(seed)
    P_n = Predictor().to(dev); P_n.load_state_dict(P_A.state_dict())
    opt = torch.optim.Adam(P_n.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    Nb = B_tr["prev"].shape[0]
    for _ in range(NAIVE_EPOCHS):
        perm = torch.randperm(Nb, generator=gen)
        for i in range(0, Nb, BATCH):
            idx = perm[i:i + BATCH]
            zp, zc, zn, a = batched_forward(E, B_tr, idx, dev)
            loss = F.mse_loss(P_n(zp, zc, a), zn)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    P_n.eval()
    rec["arms"]["naive_B"] = {"frozen_A_A": latent_mse(E, P_n, A_te, dev),
                              "frozen_A_B": latent_mse(E, P_n, B_te, dev)}

    # ---- naive SGD: ONE pass over B (same data budget as the write) --------
    torch.manual_seed(seed)
    P_1 = Predictor().to(dev); P_1.load_state_dict(P_A.state_dict())
    opt = torch.optim.Adam(P_1.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(Nb, generator=gen)
    for i in range(0, Nb, BATCH):
        idx = perm[i:i + BATCH]
        zp, zc, zn, a = batched_forward(E, B_tr, idx, dev)
        loss = F.mse_loss(P_1(zp, zc, a), zn)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    P_1.eval()
    rec["arms"]["naive_B_1pass"] = {"frozen_A_A": latent_mse(E, P_1, A_te, dev),
                                    "frozen_A_B": latent_mse(E, P_1, B_te, dev)}

    # ---- written residual: closed-form bases --------------------------------
    EtrB = encode_dataset(E, B_tr, dev); EvaB = encode_dataset(E, B_va, dev)
    EteB = encode_dataset(E, B_te, dev); EtrA = encode_dataset(E, A_tr, dev); EteA = encode_dataset(E, A_te, dev)

    @torch.no_grad()
    def resid(zd):
        pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
        return (zd["nxt"].numpy() - pred).astype(np.float64)

    R_trB, R_vaB, R_teB, R_teA, R_trA = resid(EtrB), resid(EvaB), resid(EteB), resid(EteA), resid(EtrA)

    def u_raw(zd):
        return np.concatenate([zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy()], 1).astype(np.float32)

    U_A = u_raw(EtrA)
    mu_u = U_A.mean(0); sd_u = U_A.std(0) + 1e-6
    u_dim = mu_u.shape[0]

    def u_std(zd):
        return (u_raw(zd) - mu_u) / sd_u

    _rng = np.random.default_rng(777)
    R_512 = _rng.normal(0, 1 / math.sqrt(u_dim), (u_dim, 512)).astype(np.float32)
    b_512 = _rng.normal(0, 0.5, (512,)).astype(np.float32)
    R_2048 = _rng.normal(0, 1 / math.sqrt(u_dim), (u_dim, 2048)).astype(np.float32)
    b_2048 = _rng.normal(0, 0.5, (2048,)).astype(np.float32)
    iu = np.triu_indices(u_dim)

    def f_linear(zd):
        x = u_std(zd); return np.concatenate([x, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

    def f_tanh512(zd):
        x = u_std(zd); return np.concatenate([x, np.tanh(x @ R_512 + b_512), np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

    def f_tanh2048(zd):
        x = u_std(zd); return np.concatenate([x, np.tanh(x @ R_2048 + b_2048), np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

    def f_quad(zd):
        x = u_std(zd); q = (x[:, :, None] * x[:, None, :])[:, iu[0], iu[1]]
        return np.concatenate([x, q, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

    BASES = [("linear", f_linear, [0.1, 1.0, 10.0, 100.0, 1000.0]),
             ("tanh512", f_tanh512, [1.0, 10.0, 100.0, 1000.0, 10000.0]),
             ("tanh2048", f_tanh2048, [1.0, 10.0, 100.0, 1000.0, 10000.0]),
             ("quad", f_quad, [1.0, 10.0, 100.0, 1000.0, 10000.0])]

    M_store = {}
    for name, fn, lams in BASES:
        Ftr, Fva, FteB, FteA, FtrA = fn(EtrB), fn(EvaB), fn(EteB), fn(EteA), fn(EtrA)
        lam = select_lam(Fva, R_vaB, lams)
        M = ridge_write(Ftr, R_trB, lam)
        a = float(((FteA @ M - R_teA) ** 2).mean())
        b = float(((FteB @ M - R_teB) ** 2).mean())
        rec["arms"][f"written_{name}_unkeyed"] = {"frozen_A_A": a, "frozen_A_B": b, "lam": lam, "M_bytes": int(M.size * 4)}
        rec["arms"][f"written_{name}_keyed"] = {"frozen_A_A": base["frozen_A_A"], "frozen_A_B": b, "lam": lam, "M_bytes": int(M.size * 4)}
        M_store[name] = (M, fn, lam)
        if name == "quad":
            M_an = ridge_write(np.concatenate([Ftr, FtrA], 0), np.concatenate([R_trB, R_trA], 0), lam)
            a_an = float(((FteA @ M_an - R_teA) ** 2).mean()); b_an = float(((FteB @ M_an - R_teB) ** 2).mean())
            rec["arms"]["written_quad_anchored"] = {"frozen_A_A": a_an, "frozen_A_B": b_an, "lam": lam}
        log(f"  [seed {seed}] written {name:<8} lam={lam:<5g} unkeyed A={a:.4f} B={b:.4f} | keyed A={base['frozen_A_A']:.4f} B={b:.4f}")
    log(f"  [seed {seed}] naive A={rec['arms']['naive_B']['frozen_A_A']:.4f} B={rec['arms']['naive_B']['frozen_A_B']:.4f} | "
        f"1pass A={rec['arms']['naive_B_1pass']['frozen_A_A']:.4f} B={rec['arms']['naive_B_1pass']['frozen_A_B']:.4f}")

    # ---- online key from surprise (causal, no regime labels) -----------------
    stream_spec = [("A", 25), ("B", 25), ("A", 15), ("B", 15)]
    ep_obs, ep_act, ep_lab = [], [], []
    for di, (din, n_ep) in enumerate(stream_spec):
        dd = simulate(DYN_A if din == "A" else DYN_B, n_ep, seed * 7700 + 100 + di)
        for e in range(n_ep):
            ep_obs.append(dd["obs"][e]); ep_act.append(dd["actions"][e]); ep_lab.append(0 if din == "A" else 1)
    with torch.no_grad():
        Z_obs = [E(torch.from_numpy(o).unsqueeze(1).to(dev)).cpu() for o in ep_obs]
    Mq, fq, lam_q = M_store["quad"]
    lA_all, lB_all, lab_all = [], [], []
    for e in range(len(ep_obs)):
        zo = Z_obs[e]; a_all = torch.from_numpy(ep_act[e]); Tn = a_all.shape[0]
        zp, zc, zn, act = zo[0:Tn - 1], zo[1:Tn], zo[2:Tn + 1], a_all[1:Tn]
        with torch.no_grad():
            pred = P_A(zp.to(dev), zc.to(dev), act.to(dev)).cpu()
        corr = fq({"prev": zp, "cur": zc, "act": act}) @ Mq
        lA = ((pred - zn) ** 2).mean(1).numpy()
        lB = ((pred + torch.from_numpy(corr.astype(np.float32)) - zn) ** 2).mean(1).numpy()
        lA_all.append(lA); lB_all.append(lB); lab_all.append(np.full(len(lA), ep_lab[e], dtype=np.int64))
    lA_all = np.concatenate(lA_all); lB_all = np.concatenate(lB_all); lab_all = np.concatenate(lab_all)
    alpha = 0.2
    score = [0.0, 1e6]
    chosen = np.zeros(len(lab_all), dtype=np.int64); losses_online = np.zeros(len(lab_all)); losses_oracle = np.zeros(len(lab_all))
    chunk_starts = np.cumsum([0] + [n_ep * (T - 1) for _, n_ep in stream_spec])
    chunk_lab = [0 if din == "A" else 1 for din, _ in stream_spec]
    for t in range(len(lab_all)):
        k = 0 if score[0] <= score[1] else 1
        chosen[t] = k
        losses_online[t] = lA_all[t] if k == 0 else lB_all[t]
        losses_oracle[t] = lA_all[t] if lab_all[t] == 0 else lB_all[t]
        score[0] = (1 - alpha) * score[0] + alpha * lA_all[t]
        score[1] = (1 - alpha) * score[1] + alpha * lB_all[t]
    delays = []
    for ci in range(1, len(stream_spec)):
        st = chunk_starts[ci]; en = chunk_starts[ci + 1]
        match = np.flatnonzero(chosen[st:en] == chunk_lab[ci])
        delays.append(int(match[0]) if len(match) else int(en - st))
    rec["online_key"] = {
        "online_mse": float(losses_online.mean()), "oracle_mse": float(losses_oracle.mean()),
        "frozen_A_mse": float(lA_all.mean()), "static_B_mse": float(lB_all.mean()),
        "frac_correct": float((chosen == lab_all).mean()), "delays": delays, "alpha": alpha,
        "chunk_transitions": [int(chunk_starts[i + 1] - chunk_starts[i]) for i in range(len(stream_spec))],
    }
    log(f"  [seed {seed}] online key: online={rec['online_key']['online_mse']:.4f} oracle={rec['online_key']['oracle_mse']:.4f} "
        f"frozenA={rec['online_key']['frozen_A_mse']:.4f} staticB={rec['online_key']['static_B_mse']:.4f} "
        f"acc={rec['online_key']['frac_correct']:.3f} delays={delays}")

    # ---- joint predictors (E frozen) ---------------------------------------
    AB = {k: torch.cat([A_tr[k], B_tr[k]], 0) for k in ("prev", "cur", "nxt", "act")}
    P_ju = train_predictor(seed + 7, E, AB, dev, epochs=ORACLE_EPOCHS, cdim=0, lr=2e-3)
    rec["arms"]["joint_unkeyed"] = {"frozen_A_A": latent_mse(E, P_ju, A_te, dev),
                                    "frozen_A_B": latent_mse(E, P_ju, B_te, dev)}
    # context-conditioned: predictor input gets 2-d one-hot regime
    torch.manual_seed(seed + 11)
    P_jc = Predictor(cdim=2).to(dev)
    opt = torch.optim.Adam(P_jc.parameters(), lr=2e-3)
    Na = A_tr["prev"].shape[0]; Ntot = Na + B_tr["prev"].shape[0]
    gen = torch.Generator().manual_seed(seed + 11)
    for _ in range(ORACLE_EPOCHS):
        perm = torch.randperm(Ntot, generator=gen)
        for i in range(0, Ntot, BATCH):
            idx = perm[i:i + BATCH]
            m = idx < Na
            ia = idx[m]; ib = idx[~m] - Na
            zpa, zca, zna, aa = batched_forward(E, A_tr, ia, dev)
            zpb, zcb, znb, ab = batched_forward(E, B_tr, ib, dev)
            if len(ia):
                ca = torch.zeros(len(ia), 2, device=dev); ca[:, 0] = 1
                loss_a = F.mse_loss(P_jc(zpa, zca, aa, ca), zna)
            else:
                loss_a = 0.0
            if len(ib):
                cb = torch.zeros(len(ib), 2, device=dev); cb[:, 1] = 1
                loss_b = F.mse_loss(P_jc(zpb, zcb, ab, cb), znb)
            else:
                loss_b = 0.0
            loss = loss_a + loss_b
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    P_jc.eval()
    with torch.no_grad():
        cA = torch.zeros(A_te["prev"].shape[0], 2, device=dev); cA[:, 0] = 1
        cB = torch.zeros(B_te["prev"].shape[0], 2, device=dev); cB[:, 1] = 1
        rec["arms"]["joint_oracle"] = {"frozen_A_A": latent_mse(E, P_jc, A_te, dev, c=cA),
                                       "frozen_A_B": latent_mse(E, P_jc, B_te, dev, c=cB)}
    log(f"  [seed {seed}] joint unkeyed A={rec['arms']['joint_unkeyed']['frozen_A_A']:.4f} B={rec['arms']['joint_unkeyed']['frozen_A_B']:.4f} | "
        f"joint oracle A={rec['arms']['joint_oracle']['frozen_A_A']:.4f} B={rec['arms']['joint_oracle']['frozen_A_B']:.4f}")
    # effective rank diagnostic of z (Academy)
    with torch.no_grad():
        zz = E(A_te["cur"].to(dev)).cpu().numpy()
    s = np.linalg.svd(zz - zz.mean(0), compute_uv=False)
    p = s ** 2 / (s ** 2).sum()
    rec["eff_rank_z"] = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    rec["seconds"]["total"] = time.time() - t0
    log(f"  [seed {seed}] total {rec['seconds']['total']:.1f}s  eff_rank(z)={rec['eff_rank_z']:.1f}")
    return rec


def aggregate(records):
    arms = {}
    names = list(records[0]["arms"])
    for name in names:
        for key in ("frozen_A_A", "frozen_A_B"):
            vals = [r["arms"][name][key] for r in records]
            arms.setdefault(name, {})[key] = {"mean": float(np.mean(vals)),
                                              "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                              "n": len(vals)}
    probeA = [r["probe_r2_A_test"] for r in records]; probeB = [r["probe_r2_B_test"] for r in records]
    ok = {k: [r["online_key"][k] for r in records] for k in ("online_mse", "oracle_mse", "frozen_A_mse", "static_B_mse", "frac_correct")}
    online = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0} for k, v in ok.items()}
    online["delays_per_seed"] = [r["online_key"]["delays"] for r in records]
    online["alpha"] = records[0]["online_key"]["alpha"]
    online["chunk_transitions"] = records[0]["online_key"]["chunk_transitions"]
    return {"arms": arms,
            "probe_r2_A_test": np.round(np.mean(probeA, 0), 3).tolist(),
            "probe_r2_B_test": np.round(np.mean(probeB, 0), 3).tolist(),
            "eff_rank_z_mean": float(np.mean([r["eff_rank_z"] for r in records])),
            "online_key": online}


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
    records = []
    print(f"[written_dynamics] device={dev} seeds={args.seeds}", flush=True)
    for s in args.seeds:
        print(f"[written_dynamics] seed {s}", flush=True)
        records.append(run_seed(s, dev))
    agg = aggregate(records)
    report = {"project": "Atelier W — The Written Hand",
              "stage": "experiment 2 — written dynamics (puck world, dynamics shift A→B)",
              "device": str(dev), "total_seconds": time.time() - t0,
              "config": {"seeds": args.seeds, "img": IMG, "latent": LATENT, "T": T,
                         "dyn_A": DYN_A, "dyn_B": DYN_B, "n_train": N_TRAIN, "n_val": N_VAL, "n_test": N_TEST,
                         "academy_epochs": ACADEMY_EPOCHS, "naive_epochs": NAIVE_EPOCHS,
                         "oracle_epochs": ORACLE_EPOCHS, "lr": LR, "sig_w": SIG_W},
              **agg, "per_seed": records}
    (out / "written_dynamics_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    with open(out / "written_dynamics_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "A_test_latent_mse_mean", "A_std", "B_test_latent_mse_mean", "B_std"])
        for name, d in agg["arms"].items():
            w.writerow([name, f"{d['frozen_A_A']['mean']:.6f}", f"{d['frozen_A_A']['std']:.6f}",
                        f"{d['frozen_A_B']['mean']:.6f}", f"{d['frozen_A_B']['std']:.6f}"])
    print("\n================ Atelier W — Experiment 2: Written Dynamics ================")
    print(f"{'arm':<18}{'A-test (retention)':>24}{'B-test (adaptation)':>24}")
    for name, d in agg["arms"].items():
        print(f"{name:<18}{d['frozen_A_A']['mean']:>14.4f} ± {d['frozen_A_A']['std']:<6.4f}"
              f"{d['frozen_A_B']['mean']:>14.4f} ± {d['frozen_A_B']['std']:<6.4f}")
    ok = agg["online_key"]
    print(f"\nonline key from surprise (alpha={ok['alpha']}): online={ok['online_mse']['mean']:.4f} "
          f"oracle={ok['oracle_mse']['mean']:.4f} frozenA={ok['frozen_A_mse']['mean']:.4f} staticB={ok['static_B_mse']['mean']:.4f} "
          f"acc={ok['frac_correct']['mean']:.3f} delays_per_seed={ok['delays_per_seed']}")
    print(f"\nstate probe R² (x,y,vx,vy) on A-test: {agg['probe_r2_A_test']}")
    print(f"state probe R² (x,y,vx,vy) on B-test: {agg['probe_r2_B_test']}")
    print(f"eff_rank(z) = {agg['eff_rank_z_mean']:.1f}")
    print(f"\nresult: {out / 'written_dynamics_report.json'}")


if __name__ == "__main__":
    main()
