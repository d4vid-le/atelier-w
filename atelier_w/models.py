"""LeWM-style tiny encoder / predictor / SIGReg + training and encoding utilities.

Extracted verbatim from `experiments/written_dynamics.py` (frozen Exp 2 record).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import puckworld as PW


class Encoder(nn.Module):
    """32x32 -> 32-d latent (3 stride-2 convs + linear)."""

    def __init__(self, d: int = PW.LATENT):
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
    """[z_{t-1}, z_t, a_t] (+ optional context) -> z_{t+1}."""

    def __init__(self, z: int = PW.LATENT, a: int = 2, cdim: int = 0, h: int = 128):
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
        w = torch.full((knots,), 2 * dt)
        w[0] = dt
        w[-1] = dt
        phi = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)
        self.num_proj = num_proj

    def forward(self, z: torch.Tensor) -> torch.Tensor:   # z (N, D)
        A = torch.randn(z.size(-1), self.num_proj, device=z.device)
        A = A / A.norm(dim=0, keepdim=True)
        x = (z @ A).unsqueeze(-1) * self.t
        err = (x.cos().mean(0) - self.phi).square() + x.sin().mean(0).square()
        return ((err @ self.weights).mean()) * z.size(0)   # LeWM scales by batch size


def batched_forward(E, d, idx, dev):
    return (E(d["prev"][idx].to(dev)), E(d["cur"][idx].to(dev)),
            E(d["nxt"][idx].to(dev)), d["act"][idx].to(dev))


def train_academy(seed: int, Atr: dict, dev) -> tuple[Encoder, Predictor]:
    """Train E and P jointly on A transitions (next-embedding MSE + SIGReg), exactly as Exp 2."""
    torch.manual_seed(seed)
    E = Encoder().to(dev)
    P = Predictor().to(dev)
    opt = torch.optim.Adam(list(E.parameters()) + list(P.parameters()), lr=PW.LR)
    sig = SIGReg().to(dev)
    N = Atr["prev"].shape[0]
    gen = torch.Generator().manual_seed(seed)
    for _ in range(PW.ACADEMY_EPOCHS):
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, PW.BATCH):
            idx = perm[i:i + PW.BATCH]
            zp, zc, zn, a = batched_forward(E, Atr, idx, dev)
            loss = F.mse_loss(P(zp, zc, a), zn) + PW.SIG_W * sig(zn)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    E.eval()
    P.eval()
    return E, P


def train_predictor(seed: int, E: Encoder, dataset: dict, dev, *, epochs: int,
                    cdim: int = 0, lr: float = 1e-3) -> Predictor:
    """Train a predictor on frozen E latents (used by joint_unkeyed in Exp 2)."""
    torch.manual_seed(seed)
    P = Predictor(cdim=cdim).to(dev)
    opt = torch.optim.Adam(P.parameters(), lr=lr)
    N = dataset["prev"].shape[0]
    gen = torch.Generator().manual_seed(seed)
    c = None
    if cdim:
        c0 = torch.zeros(N, cdim, device=dev)
        c0[:, 0] = 1.0
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, PW.BATCH):
            idx = perm[i:i + PW.BATCH]
            zp, zc, zn, a = batched_forward(E, dataset, idx, dev)
            cc = c0[idx.to(dev)] if cdim else None
            loss = F.mse_loss(P(zp, zc, a, cc), zn)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    P.eval()
    return P


@torch.no_grad()
def latent_mse(E, P, data, dev, c=None) -> float:
    N = data["prev"].shape[0]
    se = 0.0
    for i in range(0, N, 512):
        sl = slice(i, i + 512)
        zp = E(data["prev"][sl].to(dev))
        zc = E(data["cur"][sl].to(dev))
        zn = E(data["nxt"][sl].to(dev))
        a = data["act"][sl].to(dev)
        cc = c[sl].to(dev) if c is not None else None
        se += float(((P(zp, zc, a, cc) - zn) ** 2).sum().item())
    return se / (N * PW.LATENT)


@torch.no_grad()
def encode_dataset(E, data, dev) -> dict:
    """Encode prev/cur/nxt frames of a transition dict to CPU latents."""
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


def linear_probe_r2(z_tr, y_tr, z_te, y_te):
    """Ridge linear probe R^2 per output dimension (copied from Exp 2)."""
    import numpy as np
    X = np.concatenate([z_tr, np.ones((len(z_tr), 1))], 1).astype(np.float64)
    W = np.linalg.solve(X.T @ X + 1e-3 * np.eye(X.shape[1]), X.T @ y_tr.astype(np.float64))
    pred = np.concatenate([z_te, np.ones((len(z_te), 1))], 1) @ W
    ss_res = ((pred - y_te) ** 2).sum(0)
    ss_tot = ((y_te - y_te.mean(0)) ** 2).sum(0)
    return (1 - ss_res / ss_tot).round(3).tolist()
