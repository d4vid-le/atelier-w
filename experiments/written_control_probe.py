#!/usr/bin/env python
"""Probe (seed 0): why did the quadratic write explode in its own rollout, and which
closed-form basis rolls out stably?  Compares clipped-quadratic, tanh, linear bases."""
import sys, math, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import written_dynamics as WD
import written_control as WC

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
seed = 0
wm = WC.build_models(seed, dev)
E, P_A = wm["E"], wm["P_A"]
A_tr = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TRAIN, seed * 1000 + 1))
A_te = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TEST, seed * 1000 + 3))
B_tr = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_TRAIN, seed * 1000 + 4))
B_va = WD.to_transitions(WD.simulate(WD.DYN_B, WD.N_VAL, seed * 1000 + 5))
B_te_eps = WD.simulate(WD.DYN_B, WD.N_TEST, seed * 1000 + 6)
B_te = WD.to_transitions(B_te_eps)
EtrB, EvaB, EteB, EtrA, EteA = [WD.encode_dataset(E, x, dev) for x in (B_tr, B_va, B_te, A_tr, A_te)]

@torch.no_grad()
def resid(zd):
    pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
    return (zd["nxt"].numpy() - pred).astype(np.float64)

def u_raw(zd):
    return np.concatenate([zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy()], 1).astype(np.float32)
U_A = u_raw(EtrA); mu = U_A.mean(0); sd = U_A.std(0) + 1e-6; u_dim = len(mu)
iu = np.triu_indices(u_dim)
RtrB, RvaB, RteB, RteA = resid(EtrB), resid(EvaB), resid(EteB), resid(EteA)
print("frozen_A: A", float((RteA**2).mean()), "B", float((RteB**2).mean()))

# torch versions
mu_t = torch.from_numpy(mu).to(dev); sd_t = torch.from_numpy(sd).to(dev)
i0 = torch.as_tensor(iu[0], device=dev); i1 = torch.as_tensor(iu[1], device=dev)
rng = np.random.default_rng(777)

def make_quad(clip=None):
    def feats(zd):
        x = (u_raw(zd) - mu) / sd
        if clip is not None: x = np.clip(x, -clip, clip)
        q = (x[:, :, None] * x[:, None, :])[:, iu[0], iu[1]]
        return np.concatenate([x, q, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)
    def tfeats(zp, zc, act):
        u = torch.cat([zp, zc, act], -1); x = (u - mu_t) / sd_t
        if clip is not None: x = torch.clamp(x, -clip, clip)
        q = x[:, i0] * x[:, i1]
        return torch.cat([x, q, torch.ones((x.shape[0], 1), device=dev)], 1)
    return feats, tfeats

def make_rand(n, nonlinear="tanh", std_in=True):
    R = rng.normal(0, 1/math.sqrt(u_dim), (u_dim, n)).astype(np.float32)
    b = rng.normal(0, 0.5, (n,)).astype(np.float32)
    R_t = torch.from_numpy(R).to(dev); b_t = torch.from_numpy(b).to(dev)
    def tfeats(zp, zc, act):
        u = torch.cat([zp, zc, act], -1); x = (u - mu_t) / sd_t
        g = torch.tanh(x @ R_t + b_t) if nonlinear == "tanh" else torch.relu(x @ R_t + b_t)
        return torch.cat([x, g, torch.ones((x.shape[0], 1), device=dev)], 1)
    return tfeats

def run_variant(name, tfeats, lams, fq_dim):
    # numpy features for fitting, using torch tfeats on CPU tensors
    def nf(zd):
        z = tfeats(zd["prev"].float().to(dev), zd["cur"].float().to(dev), zd["act"].float().to(dev))
        return z.cpu().numpy().astype(np.float64)
    Ftr, Fva, FteA, FteB = nf(EtrB), nf(EvaB), nf(EteA), nf(EteB)
    lam = WD.select_lam(Fva, RvaB, lams)
    M = WD.ridge_write(Ftr, RtrB, lam)
    a = float(((FteA @ M - RteA) ** 2).mean()); b = float(((FteB @ M - RteB) ** 2).mean())
    M_t = torch.from_numpy(M.astype(np.float32)).to(dev)
    def pred(zp, zc, act):
        return P_A(zp, zc, act) + tfeats(zp, zc, act) @ M_t
    rc = WC.rollout_curve(E, pred, B_te_eps, dev, horizons=[1, 2, 4, 8, 12, 16])
    print(f"{name:<22} D={fq_dim:<5} lam={lam:<5g} A={a:.4f} B1={b:.4f} | rollout B: " +
          " ".join(f"h{h}={rc[h]:.3f}" for h in rc))
    return name, M, tfeats

run_variant("quad_raw", make_quad(None)[1], [1., 10., 100., 1000.], 2278)
for c in (4.0, 3.0, 2.0, 1.5, 1.0):
    run_variant(f"quad_clip{c}", make_quad(c)[1], [1., 10., 100., 1000.], 2278)
run_variant("tanh2048", make_rand(2048), [1., 10., 100., 1000., 10000.], 2115)
run_variant("tanh512", make_rand(512), [1., 10., 100., 1000.], 579)
run_variant("relu2048", make_rand(2048, "relu"), [1., 10., 100., 1000., 10000.], 2115)

# ---- fixes for rollout stability: output clamp, correction scaling, anchoring ----
Ztr = np.concatenate([EtrB["cur"].numpy(), EtrA["cur"].numpy()], 0)
lo = torch.from_numpy((Ztr.min(0) - 0.1 * (Ztr.max(0) - Ztr.min(0))).astype(np.float32)).to(dev)
hi = torch.from_numpy((Ztr.max(0) + 0.1 * (Ztr.max(0) - Ztr.min(0))).astype(np.float32)).to(dev)
print("\nlatent range from train:", float((hi - lo).mean()), "mean width")

quad_f, quad_t = make_quad(None)

def fit(tfeats, R, lams, extra=None):
    def nf(zd):
        z = tfeats(zd["prev"].float().to(dev), zd["cur"].float().to(dev), zd["act"].float().to(dev))
        return z.cpu().numpy().astype(np.float64)
    Ftr = nf(EtrB); Fva = nf(EvaB)
    if extra is not None:
        Ftr = np.concatenate([Ftr, extra[0]], 0); R = np.concatenate([R, extra[1]], 0)
        Fva = nf(EvaB)
    lam = WD.select_lam(Fva, RvaB, lams)
    return WD.ridge_write(Ftr, R, lam), lam

def try_variant(name, tfeats, M, gamma=1.0, clamp=False, lamb=None):
    M_t = torch.from_numpy(M.astype(np.float32)).to(dev)
    def pred(zp, zc, act):
        z = P_A(zp, zc, act) + gamma * (tfeats(zp, zc, act) @ M_t)
        if clamp: z = torch.clamp(z, lo, hi)
        return z
    # one-step B / A
    def tf(zd):
        return tfeats(zd["prev"].float().to(dev), zd["cur"].float().to(dev), zd["act"].float().to(dev))
    with torch.no_grad():
        for tag, zd, R in (("A", EteA, RteA), ("B", EteB, RteB)):
            zhat = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)) + gamma * (tf(zd) @ M_t)
            if clamp: zhat = torch.clamp(zhat, lo, hi)
            m = float(((zhat.cpu().numpy() - R) ** 2).mean())
            if tag == "A": a = m
            else: b = m
    rc = WC.rollout_curve(E, pred, B_te_eps, dev, horizons=[1, 2, 4, 8, 12, 16])
    print(f"{name:<28} lam={lamb} A={a:.4f} B1={b:.4f} | " + " ".join(f"h{h}={rc[h]:.3f}" for h in rc))

M_q, lam_q = fit(quad_t, RtrB, [1., 10., 100., 1000.])
for g in (1.0, 0.5, 0.25):
    try_variant(f"quad_raw g={g}", quad_t, M_q, gamma=g, lamb=lam_q)
try_variant("quad_raw g=1 +clamp", quad_t, M_q, gamma=1.0, clamp=True, lamb=lam_q)
try_variant("quad_raw g=0.5 +clamp", quad_t, M_q, gamma=0.5, clamp=True, lamb=lam_q)

# anchored quad (B + A residuals in one write)
def nf_quad(zd):
    return quad_t(zd["prev"].float().to(dev), zd["cur"].float().to(dev), zd["act"].float().to(dev)).cpu().numpy().astype(np.float64)
F_A = nf_quad(EtrA); R_A = resid(EtrA)
M_anchor = WD.ridge_write(np.concatenate([nf_quad(EtrB), F_A], 0), np.concatenate([RtrB, R_A], 0), lam_q)
try_variant("quad anchored", quad_t, M_anchor, gamma=1.0, lamb=lam_q)
try_variant("quad anchored +clamp", quad_t, M_anchor, gamma=1.0, clamp=True, lamb=lam_q)

# tanh2048 + clamp
t2 = make_rand(2048)
M_t2, lam_t2 = fit(t2, RtrB, [1., 10., 100., 1000., 10000.])
try_variant("tanh2048", t2, M_t2, lamb=lam_t2)
try_variant("tanh2048 +clamp", t2, M_t2, clamp=True, lamb=lam_t2)

# ---- closed-loop control (B) with the written variants ---------------------------
Wp = WC.make_probe(wm, dev); eps_ctrl = WC.control_episodes(seed)
t512 = make_rand(512)
M_512, lam_512 = fit(t512, RtrB, [1., 10., 100., 1000.])

def control_with(name, tfeats, M, gamma=1.0, clamp=False):
    M_t = torch.from_numpy(M.astype(np.float32)).to(dev)
    def pred(zp, zc, act):
        z = P_A(zp, zc, act) + gamma * (tfeats(zp, zc, act) @ M_t)
        if clamp: z = torch.clamp(z, lo, hi)
        return z
    res = WC.run_control(wm, pred, WD.DYN_B, eps_ctrl, Wp, dev)
    print(f"control B {name:<24} success={res['success']:.3f} final_dist={res['final_dist']:.3f}")

print("\ncontrol on B (14 episodes, goal < 0.12 after 14 steps):")
res = WC.run_control(wm, lambda zp, zc, a: P_A(zp, zc, a), WD.DYN_B, eps_ctrl, Wp, dev)
print(f"control B {'frozen_A':<24} success={res['success']:.3f} final_dist={res['final_dist']:.3f}")
control_with("quad_raw", quad_t, M_q, 1.0)
control_with("tanh2048", t2, M_t2)
control_with("tanh512", t512, M_512)
control_with("tanh2048+clamp", t2, M_t2, 1.0, True)
res = WC.run_control(wm, None, WD.DYN_B, eps_ctrl, Wp, dev, true_sim=True)
print(f"control B {'true_sim':<24} success={res['success']:.3f} final_dist={res['final_dist']:.3f}")
