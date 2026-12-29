"""Closed-form writes for the puck world (Experiments 2–9 protocols) + memory accounting.

All routines here reproduce the frozen research scripts numerically:
  - fit_tanh_write / fit_quad_write  == Exp 2/3 `written_control.fit_*_write`
  - fit_anchored                     == Exp 4/6 `written_coherence.fit_anchored`
  - fit_regime_write                 == Exp 5 `written_sequence.fit_write`
  - fit_ensemble                     == Exp 9 `written_ensemble.build_ensemble`

Note on lambda selection: the legacy Exp 2/3 `select_lam` fits a ridge on the validation rows
and scores the same rows (kept as `select_lam_legacy` only for golden reproduction).  New work
should use `select_lam_train_val`, which fits on train rows and scores held-out validation rows.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import models as MD
from . import puckworld as PW

LAMS_LINEAR = [0.1, 1.0, 10.0, 100.0, 1000.0]
LAMS_TANH = [1.0, 10.0, 100.0, 1000.0, 10000.0]
LAMS_ANCHORED = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]
GAMMAS = (0.25, 0.5, 0.75, 1.0)
VAL_HORIZONS = (4, 8, 12)
ENSEMBLE_SEEDS = (777, 778, 779)


# --------------------------------------------------------------------------- #
# features and ridge
# --------------------------------------------------------------------------- #
def u_raw(zd: dict) -> np.ndarray:
    """[z_{t-1}, z_t, a_t] as a float32 numpy array from an encoded transition dict."""
    return np.concatenate([zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy()], 1).astype(np.float32)


def ridge_write(Phi: np.ndarray, R: np.ndarray, lam: float) -> np.ndarray:
    D = Phi.shape[1]
    A = Phi.T @ Phi + lam * np.eye(D)
    B = Phi.T @ R
    return np.linalg.solve(A, B)


def select_lam_legacy(Phi_val, R_val, lams):
    """Legacy Exp 2/3 protocol: fit ridge on validation rows + score the same rows.

    Kept only so the frozen Exp 2/3 numbers reproduce; do NOT use for new work."""
    best = None
    for lam in lams:
        M = ridge_write(Phi_val, R_val, lam)
        mse = float(((Phi_val @ M - R_val) ** 2).mean())
        if best is None or mse < best[1]:
            best = (lam, mse)
    return best[0]


def select_lam_train_val(Phi_tr, R_tr, Phi_val, R_val, lams):
    """Proper selection: fit on train, score on held-out validation. Returns (lam, val_mse, M)."""
    best = None
    for lam in lams:
        M = ridge_write(Phi_tr, R_tr, lam)
        mse = float(((Phi_val @ M - R_val) ** 2).mean())
        if best is None or mse < best[1]:
            best = (lam, mse, M)
    return best


def tanh_params(seed: int = 777, u_dim: int = 66, n_feat: int = 2048):
    """Random tanh feature weights (R, b) — exactly the Exp 2–9 recipe."""
    rng = np.random.default_rng(seed)
    R = rng.normal(0, 1 / math.sqrt(u_dim), (u_dim, n_feat)).astype(np.float32)
    b = rng.normal(0, 0.5, (n_feat,)).astype(np.float32)
    return R, b


def features_tanh(u: np.ndarray, mu, sd, R, b) -> np.ndarray:
    x = (u - mu) / sd
    return np.concatenate([x, np.tanh(x @ R + b), np.ones((len(u), 1), np.float32)], 1).astype(np.float64)


def features_quad(u: np.ndarray, mu, sd, iu) -> np.ndarray:
    x = (u - mu) / sd
    q = (x[:, :, None] * x[:, None, :])[:, iu[0], iu[1]]
    return np.concatenate([x, q, np.ones((len(u), 1), np.float32)], 1).astype(np.float64)


def features_linear(u: np.ndarray, mu, sd) -> np.ndarray:
    x = (u - mu) / sd
    return np.concatenate([x, np.ones((len(u), 1), np.float32)], 1).astype(np.float64)


@torch.no_grad()
def resid_of(P_A, zd: dict, dev) -> np.ndarray:
    pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
    return (zd["nxt"].numpy() - pred).astype(np.float64)


def a_train_stats(E, A_tr: dict, dev):
    """Standardization stats of u_raw over the A training transitions (same as Exp 2–9)."""
    EtA = MD.encode_dataset(E, A_tr, dev)
    U_A = u_raw(EtA)
    mu = U_A.mean(0).astype(np.float32)
    sd = (U_A.std(0) + 1e-6).astype(np.float32)
    return mu, sd


# --------------------------------------------------------------------------- #
# Exp 2 / 3 single-model writes (legacy lambda selection)
# --------------------------------------------------------------------------- #
def fit_tanh_write(E, P_A, A_tr, B_tr, B_va, dev, n_feat: int = 2048, seed: int = 777, lams=None):
    """Exp 3 `fit_tanh_write`: tanh2048 residual write of B, legacy lambda selection."""
    lams = list(LAMS_TANH if lams is None else lams)
    EtB, EvB, EtA = [MD.encode_dataset(E, d, dev) for d in (B_tr, B_va, A_tr)]
    U_A = u_raw(EtA)
    mu_u = U_A.mean(0)
    sd_u = U_A.std(0) + 1e-6
    R, b = tanh_params(seed, mu_u.shape[0], n_feat)
    ft = lambda zd: features_tanh(u_raw(zd), mu_u, sd_u, R, b)
    R_tr, R_va = resid_of(P_A, EtB, dev), resid_of(P_A, EvB, dev)
    lam = select_lam_legacy(ft(EvB), R_va, lams)
    M = ridge_write(ft(EtB), R_tr, lam)
    return {"M": M.astype(np.float32), "R": torch.from_numpy(R), "b": torch.from_numpy(b),
            "mu_u": torch.from_numpy(mu_u.astype(np.float32)),
            "sd_u": torch.from_numpy(sd_u.astype(np.float32)), "lam": lam}


def fit_quad_write(E, P_A, A_tr, B_tr, B_va, dev, lams=None):
    """Exp 3 `fit_quad_write`: quadratic residual write of B, legacy lambda selection."""
    lams = list([1.0, 10.0, 100.0, 1000.0, 10000.0] if lams is None else lams)
    EtB, EvB, EtA = [MD.encode_dataset(E, d, dev) for d in (B_tr, B_va, A_tr)]
    U_A = u_raw(EtA)
    mu_u = U_A.mean(0)
    sd_u = U_A.std(0) + 1e-6
    iu = np.triu_indices(mu_u.shape[0])
    fq = lambda zd: features_quad(u_raw(zd), mu_u, sd_u, iu)
    R_tr, R_va = resid_of(P_A, EtB, dev), resid_of(P_A, EvB, dev)
    lam = select_lam_legacy(fq(EvB), R_va, lams)
    M = ridge_write(fq(EtB), R_tr, lam)
    return {"M": M.astype(np.float32),
            "mu_u": torch.from_numpy(mu_u.astype(np.float32)),
            "sd_u": torch.from_numpy(sd_u.astype(np.float32)), "iu": iu, "lam": lam}


# --------------------------------------------------------------------------- #
# Exp 4 / 6 anchored write (B + A residuals, lambda on held-out validation)
# --------------------------------------------------------------------------- #
def _feat_args(wt):
    """Accept a fit dict (tensors) or a tuple/dict of numpy arrays -> numpy arrays."""
    if isinstance(wt, dict):
        g = lambda k: wt[k].numpy() if torch.is_tensor(wt[k]) else np.asarray(wt[k])
        R = g("R")
        b = g("b")
        mu = g("mu_u") if "mu_u" in wt else g("mu")
        sd = g("sd_u") if "sd_u" in wt else g("sd")
        return R, b, mu, sd
    R, b, mu, sd = wt
    return R, b, mu, sd


def fit_anchored(E, P_A, seed: int, dev, wt, lams=None, dyn_b=PW.DYN_B):
    """Exp 4/6 `fit_anchored`: ridge write on B + A residuals; lambda on mean validation residual.

    Reproduces `written_coherence.fit_anchored` (lambda = 3, val_resid = 0.0385058 for seed 0).
    """
    lams = list(LAMS_ANCHORED if lams is None else lams)
    R, b, mu, sd = _feat_args(wt)
    A_tr = PW.to_transitions(PW.simulate(PW.DYN_A, PW.N_TRAIN, seed * 1000 + 1))
    A_va = PW.to_transitions(PW.simulate(PW.DYN_A, PW.N_VAL, seed * 1000 + 2))
    B_tr = PW.to_transitions(PW.simulate(dyn_b, PW.N_TRAIN, seed * 1000 + 4))
    B_va = PW.to_transitions(PW.simulate(dyn_b, PW.N_VAL, seed * 1000 + 5))
    d = {t: MD.encode_dataset(E, x, dev) for t, x in (("Atr", A_tr), ("Ava", A_va), ("Btr", B_tr), ("Bva", B_va))}
    phi = lambda zd: features_tanh(u_raw(zd), mu, sd, R, b)
    Ftr = np.concatenate([phi(d["Btr"]), phi(d["Atr"])], 0)
    Rtr = np.concatenate([resid_of(P_A, d["Btr"], dev), resid_of(P_A, d["Atr"], dev)], 0)
    FvaB, RvaB = phi(d["Bva"]), resid_of(P_A, d["Bva"], dev)
    FvaA, RvaA = phi(d["Ava"]), resid_of(P_A, d["Ava"], dev)
    best = None
    for lam in lams:
        M = ridge_write(Ftr, Rtr, lam)
        v = float((((FvaB @ M - RvaB) ** 2).mean() + ((FvaA @ M - RvaA) ** 2).mean()) / 2)
        if best is None or v < best[1]:
            best = (lam, v, M)
    lam, v, M = best
    return {"M": M.astype(np.float32), "lam": lam, "val_resid": v}


# --------------------------------------------------------------------------- #
# Exp 5–8 per-regime write (own or anchored) with explicit feature args
# --------------------------------------------------------------------------- #
def fit_regime_write(E, P_A, train_dom: str, anchored: bool, dev, wt, seed: int,
                     lams=None, dyn=None):
    """Exp 5 `fit_write` for one regime (B or C): own (X only) or anchored (X + A) residuals."""
    lams = list(LAMS_ANCHORED if lams is None else lams)
    R, b, mu, sd = _feat_args(wt)
    dyn_map = {"A": PW.DYN_A, "B": PW.DYN_B, "C": PW.DYN_C} if dyn is None else dyn
    off_tr, off_va = (4, 5) if train_dom == "B" else (8, 9)
    need = [("X_tr", dyn_map[train_dom], PW.N_TRAIN, off_tr),
            ("X_va", dyn_map[train_dom], PW.N_VAL, off_va)]
    if anchored:
        need += [("A_tr", PW.DYN_A, PW.N_TRAIN, 1), ("A_va", PW.DYN_A, PW.N_VAL, 2)]
    d = {nm: MD.encode_dataset(E, PW.to_transitions(PW.simulate(dy, n, seed * 1000 + off)), dev)
         for nm, dy, n, off in need}
    phi = lambda zd: features_tanh(u_raw(zd), mu, sd, R, b)
    Ftr = np.concatenate([phi(d[k]) for k in ("X_tr", "A_tr") if k in d], 0)
    Rtr = np.concatenate([resid_of(P_A, d[k], dev) for k in ("X_tr", "A_tr") if k in d], 0)
    FvaX, RvaX = phi(d["X_va"]), resid_of(P_A, d["X_va"], dev)
    FvaA = RvaA = None
    if anchored:
        FvaA, RvaA = phi(d["A_va"]), resid_of(P_A, d["A_va"], dev)
    best = None
    for lam in lams:
        M = ridge_write(Ftr, Rtr, lam)
        v = float(((FvaX @ M - RvaX) ** 2).mean())
        if anchored:
            v = 0.5 * (v + float(((FvaA @ M - RvaA) ** 2).mean()))
        if best is None or v < best[1]:
            best = (lam, v, M)
    return best[2].astype(np.float32), best[0]


# --------------------------------------------------------------------------- #
# Exp 9 ensemble of written hands
# --------------------------------------------------------------------------- #
def fit_ensemble(E, P_A, seed: int, dev, member_seeds=ENSEMBLE_SEEDS, lam: float = 3.0,
                 dyn_b=PW.DYN_B):
    """K anchored writes (B + A residuals) with different tanh feature draws; returns members.

    Member dicts hold numpy R, b, mu_u, sd_u, M plus `val_resid`.  Use `ensemble_to_device`
    before CEM planning.  Member 0 (feature seed 777) equals `fit_anchored`'s write exactly.
    """
    A_tr = PW.to_transitions(PW.simulate(PW.DYN_A, PW.N_TRAIN, seed * 1000 + 1))
    A_va = PW.to_transitions(PW.simulate(PW.DYN_A, PW.N_VAL, seed * 1000 + 2))
    B_tr = PW.to_transitions(PW.simulate(dyn_b, PW.N_TRAIN, seed * 1000 + 4))
    B_va = PW.to_transitions(PW.simulate(dyn_b, PW.N_VAL, seed * 1000 + 5))
    d = {t: MD.encode_dataset(E, x, dev) for t, x in (("Atr", A_tr), ("Ava", A_va), ("Btr", B_tr), ("Bva", B_va))}
    U_A = u_raw(d["Atr"])
    mu = U_A.mean(0).astype(np.float32)
    sd = (U_A.std(0) + 1e-6).astype(np.float32)
    u_dim = mu.shape[0]
    Rtr = np.concatenate([resid_of(P_A, d["Btr"], dev), resid_of(P_A, d["Atr"], dev)], 0)
    Utr = {t: u_raw(d[t]) for t in ("Atr", "Btr")}
    Fva = {t: u_raw(d[t]) for t in ("Ava", "Bva")}
    Rva = {t: resid_of(P_A, d[t], dev) for t in ("Ava", "Bva")}
    members = []
    for ms in member_seeds:
        rng = np.random.default_rng(ms)
        R = rng.normal(0, 1 / math.sqrt(u_dim), (u_dim, 2048)).astype(np.float32)
        b = rng.normal(0, 0.5, (2048,)).astype(np.float32)
        Ftr = np.concatenate([features_tanh(Utr["Btr"], mu, sd, R, b),
                              features_tanh(Utr["Atr"], mu, sd, R, b)], 0)
        M = ridge_write(Ftr, Rtr, lam).astype(np.float32)
        vm = 0.5 * (float(((features_tanh(Fva["Bva"], mu, sd, R, b) @ M - Rva["Bva"]) ** 2).mean()) +
                    float(((features_tanh(Fva["Ava"], mu, sd, R, b) @ M - Rva["Ava"]) ** 2).mean()))
        members.append({"seed": int(ms), "R": R, "b": b, "mu_u": mu, "sd_u": sd, "M": M, "val_resid": vm})
    return members


def ensemble_to_device(members, dev):
    """Copy ensemble member arrays to torch tensors on `dev` (for CEM planning)."""
    out = []
    for m in members:
        out.append({"seed": m["seed"],
                    "R": torch.as_tensor(m["R"], device=dev),
                    "b": torch.as_tensor(m["b"], device=dev),
                    "mu_u": torch.as_tensor(m["mu_u"], device=dev),
                    "sd_u": torch.as_tensor(m["sd_u"], device=dev),
                    "M": torch.as_tensor(m["M"], device=dev),
                    "val_resid": m.get("val_resid")})
    return out


# --------------------------------------------------------------------------- #
# prediction helpers
# --------------------------------------------------------------------------- #
def write_tensors(wt, dev):
    """Device-side copy of a fit dict's feature tensors (R, b, mu_u, sd_u)."""
    def g(k):
        v = wt[k]
        return (v if torch.is_tensor(v) else torch.as_tensor(v)).to(dev)
    mu = g("mu_u") if "mu_u" in wt else g("mu")
    sd = g("sd_u") if "sd_u" in wt else g("sd")
    return {"R": g("R"), "b": g("b"), "mu_u": mu, "sd_u": sd}


def write_pred_fn(P_A, wt_dev: dict, M, gamma: float = 1.0, dev=None):
    """P_A(z) + gamma * phi(z) @ M  (same computation as Exp 4–9 `pred_anch` / `pred_tanh`)."""
    M_t = (M if torch.is_tensor(M) else torch.as_tensor(M)).to(dev if dev is not None else wt_dev["R"].device)

    def f(zp, zc, act):
        u = torch.cat([zp, zc, act], -1)
        x = (u - wt_dev["mu_u"]) / wt_dev["sd_u"]
        g = torch.tanh(x @ wt_dev["R"] + wt_dev["b"])
        feats = torch.cat([x, g, torch.ones((x.shape[0], 1), device=x.device)], 1)
        return P_A(zp, zc, act) + gamma * (feats @ M_t)

    return f


def select_gamma(E, P_A, wt_dev: dict, M, seed: int, dev, gammas=GAMMAS,
                 val_horizons=VAL_HORIZONS, dyn=PW.DYN_B):
    """Exp 4 protocol: choose gamma on validation rollouts (mean MSE over h=4, 8, 12)."""
    from .cem import rollout_curve

    va_eps = PW.simulate(dyn, PW.N_VAL, seed * 1000 + 5)
    sel = {}
    for g in gammas:
        rc = rollout_curve(E, write_pred_fn(P_A, wt_dev, M, g, dev), va_eps, dev, horizons=val_horizons)
        sel[g] = float(np.mean([rc[h] for h in val_horizons]))
    best = min(sel, key=sel.get)
    return best, sel


# --------------------------------------------------------------------------- #
# memory accounting
# --------------------------------------------------------------------------- #
def feature_dim(latent: int = PW.LATENT, action: int = 2, n_feat: int = 2048) -> int:
    """D for tanh features: u (2*latent+action) + n_feat + bias."""
    return 2 * latent + action + n_feat + 1


def read_bytes(M) -> int:
    """Bytes of the read state M (float32)."""
    n = M.numel() if torch.is_tensor(M) else int(np.asarray(M).size)
    return int(n * 4)


def write_state_bytes(D: int, itemsize: int = 4) -> int:
    """Bytes of the write-time normal-equation matrix A = Phi^T Phi (D x D)."""
    return int(D * D * itemsize)
