#!/usr/bin/env python
"""Probe for Experiment 4 (seed 0): can a closed-form write be made rollout-coherent?

Compares on the shifted dynamics B:
  - tanh2048 write, correction scaled by gamma
  - tanh2048 write + latent-range clamp
  - tanh2048 anchored on B+A residuals
  - DAgger-style iterative closed-form write: fit on true transitions + on-model rollout
    states labelled with the true next latent (rollouts collected from the previous M),
    refit by ridge; every step is closed form.
Reports one-step B MSE and open-loop rollout MSE at h = 1..16.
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

torch.set_num_threads(6)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
seed = 0
t0 = time.time()
wm = WC.build_models(seed, dev)
E, P_A = wm["E"], wm["P_A"]
wt = wm["wtanh"]
M_base = torch.from_numpy(wt["M"]).to(dev)                      # (2115, 32)
R_np = wt["R"].numpy(); b_np = wt["b"].numpy(); mu_np = wt["mu_u"].numpy(); sd_np = wt["sd_u"].numpy()
D = R_np.shape[0] + R_np.shape[1] + 1

B_tr = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TRAIN, seed * 1000 + 4))
B_va = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_VAL, seed * 1000 + 5))
B_te_eps = WD.simulate(WD.DYN_B, WD.N_TEST, seed * 1000 + 6)
B_te = WD.to_transitions(B_te_eps)
A_tr = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TRAIN, seed * 1000 + 1))
EtB, EvaB, EteB, EtA = [WD.encode_dataset(E, d, dev) for d in (B_tr, B_va, B_te, A_tr)]

@torch.no_grad()
def resid(zd):
    pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
    return (zd["nxt"].numpy() - pred).astype(np.float64)

def phi_np(zp, zc, act):
    u = np.concatenate([zp, zc, act], 1).astype(np.float32)
    x = (u - mu_np) / sd_np
    g = np.tanh(x @ R_np + b_np)
    return np.concatenate([x, g, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

def phi_t(zp, zc, act):
    return WC.tanh_feats_torch(zp, zc, act, wt, dev)

def flat(zd):
    return zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy()

Ftr = phi_np(*flat(EtB)); Rtr = resid(EtB)
Fva = phi_np(*flat(EvaB)); Rva = resid(EvaB)
A_te_eps = WD.simulate(WD.DYN_A, WD.N_TEST, seed * 1000 + 3)
A_te = WD.to_transitions(A_te_eps)
EteA = WD.encode_dataset(E, A_te, dev)
FteA = phi_np(*flat(EteA)); RteA = resid(EteA)
FteB = phi_np(*flat(EteB))
RteB = resid(EteB)

def ridge(Phi, R, lam, w=None):
    if w is not None:
        Wd = np.sqrt(np.asarray(w, np.float64))[:, None]
        A = (Phi * Wd).T @ (Phi * Wd) + lam * np.eye(D)
        B = (Phi * Wd).T @ (R * Wd)
    else:
        A = Phi.T @ Phi + lam * np.eye(D); B = Phi.T @ R
    return np.linalg.solve(A, B)

lat_lo = torch.from_numpy(np.concatenate([EtB["cur"].numpy(), EtA["cur"].numpy()], 0).min(0) - 0.5).to(dev)
lat_hi = torch.from_numpy(np.concatenate([EtB["cur"].numpy(), EtA["cur"].numpy()], 0).max(0) + 0.5).to(dev)

def evaluate(name, M, gamma=1.0, clamp=False, show=True):
    M_t = torch.from_numpy(np.asarray(M, np.float32)).to(dev)
    def pred(zp, zc, act):
        z = P_A(zp, zc, act) + gamma * (phi_t(zp, zc, act) @ M_t)
        if clamp: z = torch.clamp(z, lat_lo, lat_hi)
        return z
    a1 = float(((FteA @ np.asarray(M) * gamma - RteA) ** 2).mean())
    b1 = float(((FteB @ np.asarray(M) * gamma - RteB) ** 2).mean())
    rc = WC.rollout_curve(E, pred, B_te_eps, dev, horizons=[1, 2, 4, 8, 12, 16])
    if show:
        print(f"{name:<30} A1={a1:.4f} B1={b1:.4f} | " + " ".join(f"h{h}={rc[h]:.3f}" for h in rc))
    return a1, b1, rc

print("frozen_A: A1=%.4f B1=%.4f | %s" % (
    float((RteA ** 2).mean()), float((RteB ** 2).mean()),
    " ".join(f"h{h}={v:.3f}" for h, v in WC.rollout_curve(E, lambda zp, zc, a: P_A(zp, zc, a), B_te_eps, dev, horizons=[1, 2, 4, 8, 12, 16]).items())))

print("\n-- gamma scaling / clamping (tanh2048 base write) --")
for g in (1.0, 0.75, 0.5, 0.25):
    evaluate(f"tanh g={g}", wt["M"], gamma=g)
evaluate("tanh g=1 +clamp", wt["M"], clamp=True)
evaluate("tanh g=0.5 +clamp", wt["M"], gamma=0.5, clamp=True)

print("\n-- anchored tanh (B + A residuals) --")
FtrA = phi_np(*flat(EtA)); RtrA = resid(EtA)
for lam in (1.0, 10.0, 100.0, 1000.0):
    M_an = ridge(np.concatenate([Ftr, FtrA], 0), np.concatenate([Rtr, RtrA], 0), lam)
    evaluate(f"tanh anchored lam={lam:g}", M_an)

print("\n-- DAgger-style iterative closed-form write (rollout states labelled with true next latent) --")
# rollout data from the current model on B-train episodes
B_tr_eps = WD.simulate(WD.DYN_B, WD.N_TRAIN, seed * 1000 + 4)
obs_np = B_tr_eps["obs"]; act_np = B_tr_eps["actions"]; n_ep = obs_np.shape[0]
with torch.no_grad():
    Zt = E(torch.from_numpy(obs_np).reshape(-1, 1, 32, 32).to(dev)).reshape(n_ep, WD.T + 1, 32).cpu()

def rollout_rows(M, H=8):
    """roll out model M on train episodes; return features, residual targets (vs P_A at that input), weights"""
    M_t = torch.from_numpy(np.asarray(M, np.float32)).to(dev)
    zp = Zt[:, 0]; zc = Zt[:, 1]
    Fs, Rs, Ws = [], [], []
    with torch.no_grad():
        for t in range(1, H):
            act = torch.from_numpy(act_np[:, t]).float().to(dev)
            zpa = zp.to(dev); zca = zc.to(dev)
            pred_A = P_A(zpa, zca, act).cpu()
            phi = phi_t(zpa, zca, act).cpu().numpy().astype(np.float64)
            tgt = Zt[:, t + 1].numpy().astype(np.float64)
            r = tgt - pred_A.numpy().astype(np.float64)
            Fs.append(phi); Rs.append(r); Ws.append(np.full(len(r), 1.0))
            corr = torch.from_numpy((phi.astype(np.float32))).to(dev) @ M_t
            znext = pred_A.to(dev) + corr
            zp, zc = zc, znext.cpu()
    return np.concatenate(Fs, 0), np.concatenate(Rs, 0), np.concatenate(Ws, 0)

M0 = ridge(Ftr, Rtr, wt["lam"])
evaluate(f"DAgger iter0 (base lam={wt['lam']:g})", M0)
M = M0
for it in range(1, 5):
    Fr, Rr, Wr = rollout_rows(M, H=8)
    Phi = np.concatenate([Ftr, Fr], 0); Rall = np.concatenate([Rtr, Rr], 0)
    for w_roll in (0.5, 1.0):
        w = np.concatenate([np.ones(len(Ftr)), np.full(len(Fr), w_roll)])
        M_new = ridge(Phi, Rall, wt["lam"], w=w)
        evaluate(f"DAgger it{it} w_roll={w_roll}", M_new)
    M = ridge(Phi, Rall, wt["lam"], w=np.concatenate([np.ones(len(Ftr)), np.full(len(Fr), 0.5)]))
print(f"\ntotal {time.time()-t0:.1f}s")
