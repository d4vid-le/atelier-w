#!/usr/bin/env python
"""Probe for Experiment 2: how far can a closed-form write go on B with richer features?
Seed 0. Same world / Academy model as written_dynamics.py; only the feature basis changes.
"""
from __future__ import annotations
import math, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import written_dynamics as WD

torch.set_num_threads(6)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
seed = 0
A_tr = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TRAIN, seed * 1000 + 1))
A_va = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_VAL, seed * 1000 + 2))
A_te = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TEST, seed * 1000 + 3))
B_tr = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TRAIN, seed * 1000 + 4))
B_va = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_VAL, seed * 1000 + 5))
B_te = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TEST, seed * 1000 + 6))

E, P_A = WD.train_academy(seed, A_tr, dev)
for p in E.parameters():
    p.requires_grad_(False)

def encode(data):
    return WD.encode_dataset(E, data, dev)

@torch.no_grad()
def resid(zd):
    pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
    return (zd["nxt"].numpy() - pred).astype(np.float64)

sets = {}
for tag, data in (("Atr", A_tr), ("Ate", A_te), ("Btr", B_tr), ("Bva", B_va), ("Bte", B_te)):
    z = encode(data)
    sets[tag] = (z, resid(z))

print("frozen_A: A_te", float(((sets["Ate"][1]) ** 2).mean()), "B_te", float(((sets["Bte"][1]) ** 2).mean()))

def u_of(z):
    return np.concatenate([z["prev"].numpy(), z["cur"].numpy(), z["act"].numpy()], 1).astype(np.float32)

U = {tag: u_of(sets[tag][0]) for tag in sets}
mu, sd = U["Atr"].mean(0), U["Atr"].std(0) + 1e-6
D = len(mu)
print("u dim", D)

def base_std(tag): return (U[tag] - mu) / sd

rng = np.random.default_rng(777)

def feats_lin_raw(tag): return np.concatenate([U[tag], np.ones((len(U[tag]), 1), np.float32)], 1).astype(np.float64)
def feats_lin_std(tag):
    x = base_std(tag); return np.concatenate([x, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

# 1) random tanh, standardized input, widths 512/1024/2048
tanh_sets = {}
for n in (512, 1024, 2048):
    r = np.random.default_rng(1000 + n)
    R = r.normal(0, 1 / math.sqrt(D), (D, n)).astype(np.float32)
    b = r.normal(0, 0.5, (n,)).astype(np.float32)
    def mk(n=n, R=R, b=b):
        def f(tag):
            x = base_std(tag); g = np.tanh(x @ R + b)
            return np.concatenate([x, g, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)
        return f
    tanh_sets[f"tanh{n}_std"] = mk()

# 2) quadratic features of standardized u: x + upper-tri products
iu = np.triu_indices(D)
def feats_quad(tag):
    x = base_std(tag)
    q = (x[:, :, None] * x[:, None, :])[:, iu[0], iu[1]]
    return np.concatenate([x, q, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

# 3) two-layer random features: 1024 -> 1024
r1 = np.random.default_rng(2024)
R1 = r1.normal(0, 1 / math.sqrt(D), (D, 1024)).astype(np.float32); b1 = r1.normal(0, 0.5, (1024,)).astype(np.float32)
R2 = r1.normal(0, 1 / math.sqrt(1024), (1024, 1024)).astype(np.float32); b2 = r1.normal(0, 0.5, (1024,)).astype(np.float32)
def feats_two_layer(tag):
    x = base_std(tag); h1 = np.tanh(x @ R1 + b1); h2 = np.tanh(h1 @ R2 + b2)
    return np.concatenate([x, h1, h2, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

FEATS = {
    "lin_raw": feats_lin_raw,
    "lin_std": feats_lin_std,
    **tanh_sets,
    "quad_std": feats_quad,
    "two_layer": feats_two_layer,
}

LAMS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


def run(name, fn):
    t0 = time.time()
    Ftr, Fva, FteA, FteB = fn("Btr"), fn("Bva"), fn("Ate"), fn("Bte")
    Rtr = sets["Btr"][1]; Rva = sets["Bva"][1]; RA = sets["Ate"][1]; RB = sets["Bte"][1]
    d = Ftr.shape[1]
    A = Ftr.T @ Ftr; B = Ftr.T @ Rtr
    best = None
    for lam in LAMS:
        M = np.linalg.solve(A + lam * np.eye(d), B)
        val = float(((Fva @ M - Rva) ** 2).mean())
        if best is None or val < best[1]:
            best = (lam, val, M)
    lam, val, M = best
    a = float(((FteA @ M - RA) ** 2).mean()); b = float(((FteB @ M - RB) ** 2).mean())
    print(f"{name:<16} D={d:<5} lam={lam:<7g} val={val:.4f} A_te={a:.4f} B_te={b:.4f}  M={d*32*4/1e3:.0f} KB  ({time.time()-t0:.1f}s)")
    return dict(name=name, D=d, lam=lam, A=a, B=b)


out = [run(n, f) for n, f in FEATS.items()]
print("\nbest written:", min(out, key=lambda r: r["B"]))
