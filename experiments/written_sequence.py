#!/usr/bin/env python
"""Atelier W · Experiment 5 — Sequential regimes A → B → C → A → B → C … with an online key.

Does the closed-form write + surprise key survive a third regime and repeated switches?

World: puck, 32×32; Academy dynamics A. Shift B (Exp 2–4) and a third regime C
(damp 0.80, gain 0.30, dt 0.12). Three hypotheses:
  A: P_A (no write)
  B: P_A + phi(u) M_B
  C: P_A + phi(u) M_C
phi = tanh2048 features of standardized [z_{t-1}, z_t, a_t] (same as Exp 2–4).
Two ways to fit the per-regime writes:
  own      : ridge on that regime's residuals only (λ on that regime's validation)
  anchored : ridge on that regime + A residuals (λ on validation; the "safe" write of Exp 4)

Stream: 3 cycles x (A 20 eps → B 20 → C 20) = 9 chunks, 180 episodes, 4,140 transitions.
Causal key: EWMA (α = 0.2) of each hypothesis' prediction error; choose argmin for the
next transition; update all three scores after observing the next latent. No regime labels.

Metrics: online MSE (causal key) vs oracle key (true regime), frozen A, key accuracy,
per-switch detection delays (in transitions), per-regime MSE. 3 seeds.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import written_dynamics as WD  # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
DYN_C = (0.80, 0.30, 0.12)             # damp, gain, dt
N_EP_CHUNK = 20
CHUNKS = [("A", N_EP_CHUNK), ("B", N_EP_CHUNK), ("C", N_EP_CHUNK)] * 3
DYN = {"A": WD.DYN_A, "B": WD.DYN_B, "C": DYN_C}
LAMS = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]
ALPHA = 0.2


def u_raw(zd):
    return np.concatenate([zd["prev"].numpy(), zd["cur"].numpy(), zd["act"].numpy()], 1).astype(np.float32)


@torch.no_grad()
def resid_of(P_A, zd, dev):
    pred = P_A(zd["prev"].to(dev), zd["cur"].to(dev), zd["act"].to(dev)).cpu().numpy()
    return (zd["nxt"].numpy() - pred).astype(np.float64)


def fit_write(E, P_A, train_dom, anchored, dev, mu, sd, R_tanh, b_tanh, seed):
    """Tanh write for regime X: target = residual under P_A; rows = X (or X + A if anchored)."""
    def phi(z):
        x = (z - mu) / sd
        g = np.tanh(x @ R_tanh + b_tanh)
        return np.concatenate([x, g, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)

    need = [("X_tr", DYN[train_dom], WD.N_TRAIN, 4 if train_dom == "B" else 8),
            ("X_va", DYN[train_dom], WD.N_VAL, 5 if train_dom == "B" else 9)]
    if anchored:
        need += [("A_tr", WD.DYN_A, WD.N_TRAIN, 1), ("A_va", WD.DYN_A, WD.N_VAL, 2)]
    d = {}
    for nm, dyn, n, off in need:
        tr = WD.to_transitions(WD.simulate(dyn, n, seed * 1000 + off))
        d[nm] = WD.encode_dataset(E, tr, dev)
    Ftr = np.concatenate([phi(u_raw(d[k])) for k in ("X_tr", "A_tr") if k in d], 0)
    Rtr = np.concatenate([resid_of(P_A, d[k], dev) for k in ("X_tr", "A_tr") if k in d], 0)
    FvaX, RvaX = phi(u_raw(d["X_va"])), resid_of(P_A, d["X_va"], dev)
    if anchored:
        FvaA, RvaA = phi(u_raw(d["A_va"])), resid_of(P_A, d["A_va"], dev)
    else:
        FvaA = RvaA = None
    best = None
    for lam in LAMS:
        M = WD.ridge_write(Ftr, Rtr, lam)
        v = float(((FvaX @ M - RvaX) ** 2).mean())
        if anchored:
            v = 0.5 * (v + float(((FvaA @ M - RvaA) ** 2).mean()))
        if best is None or v < best[1]:
            best = (lam, v, M)
    return best[2].astype(np.float32), best[0]


def tanh_feats_t(zp, zc, act, mu, sd, R, b, dev):
    u = torch.cat([zp, zc, act], -1)
    x = (u - torch.from_numpy(mu).to(dev)) / torch.from_numpy(sd).to(dev)
    g = torch.tanh(x @ torch.from_numpy(R).to(dev) + torch.from_numpy(b).to(dev))
    return torch.cat([x, g, torch.ones((x.shape[0], 1), device=dev)], 1)


def eval_stream(L, lab_all, chunk_lab, lens, alpha=ALPHA):
    """Causal EWMA key selection over hypotheses columns of L (N, 3)."""
    n_tr = len(lab_all)
    score = np.array([0.0, 1e6, 1e6])
    chosen = np.zeros(n_tr, np.int64)
    online = np.zeros(n_tr); oracle = np.zeros(n_tr)
    for t in range(n_tr):
        k = int(np.argmin(score)); chosen[t] = k
        online[t] = L[t, k]; oracle[t] = L[t, lab_all[t]]
        score = (1 - alpha) * score + alpha * L[t]
    starts = np.cumsum([0] + lens)
    delays = []
    for ci in range(1, len(chunk_lab)):
        st, en = starts[ci], starts[ci + 1]
        m = np.flatnonzero(chosen[st:en] == chunk_lab[ci])
        delays.append(int(m[0]) if len(m) else int(en - st))
    out = {"online_mse": float(online.mean()), "oracle_mse": float(oracle.mean()),
           "frac_correct": float((chosen == lab_all).mean()), "delays": delays}
    for i, r in enumerate("ABC"):
        m = lab_all == i
        out[f"regime_online_{r}"] = float(online[m].mean())
        out[f"regime_oracle_{r}"] = float(oracle[m].mean())
    out["loss_by_regime"] = {h: [float(L[lab_all == i, j].mean()) for i in range(3)] for j, h in enumerate("ABC")}
    out["confusion"] = [[int(((lab_all == i) & (chosen == j)).sum()) for j in range(3)] for i in range(3)]
    return out


def run_seed(seed, dev, log=print):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    A_tr = WD.to_transitions(WD.simulate(WD.DYN_A, WD.N_TRAIN, seed * 1000 + 1))
    E, P_A = WD.train_academy(seed, A_tr, dev)
    for p in E.parameters():
        p.requires_grad_(False)
    P_A.eval()
    EtA = WD.encode_dataset(E, A_tr, dev)
    U_A = u_raw(EtA)
    mu = U_A.mean(0).astype(np.float32); sd = (U_A.std(0) + 1e-6).astype(np.float32)
    rng = np.random.default_rng(777)
    u_dim = mu.shape[0]
    R_tanh = rng.normal(0, 1 / math.sqrt(u_dim), (u_dim, 2048)).astype(np.float32)
    b_tanh = rng.normal(0, 0.5, (2048,)).astype(np.float32)

    writes = {}
    for mode_name, anch in (("own", False), ("anchored", True)):
        MB, lamB = fit_write(E, P_A, "B", anch, dev, mu, sd, R_tanh, b_tanh, seed)
        MC, lamC = fit_write(E, P_A, "C", anch, dev, mu, sd, R_tanh, b_tanh, seed)
        writes[mode_name] = {"M_B": MB, "M_C": MC, "lam_B": lamB, "lam_C": lamC}
    log(f"  [seed {seed}] academy {time.time()-t0:.1f}s  lam_B/lam_C own={writes['own']['lam_B']:g}/{writes['own']['lam_C']:g} "
        f"anchored={writes['anchored']['lam_B']:g}/{writes['anchored']['lam_C']:g}")

    # --- stream: 9 chunks, fresh episodes ------------------------------------
    ep_obs, ep_act, ep_lab = [], [], []
    for ci, (reg, n_ep) in enumerate(CHUNKS):
        dd = WD.simulate(DYN[reg], n_ep, seed * 31000 + 500 + ci)
        for e in range(n_ep):
            ep_obs.append(dd["obs"][e]); ep_act.append(dd["actions"][e]); ep_lab.append("ABC".index(reg))
    with torch.no_grad():
        Z_obs = [E(torch.from_numpy(o).unsqueeze(1).to(dev)).cpu() for o in ep_obs]
    lA_all, lB_all, lC_all, lab_all = [], [], [], []
    with torch.no_grad():
        for e in range(len(ep_obs)):
            zo = Z_obs[e]; a_all = torch.from_numpy(ep_act[e]); Tn = a_all.shape[0]
            zp, zc, zn, act = zo[0:Tn - 1], zo[1:Tn], zo[2:Tn + 1], a_all[1:Tn]
            pred = P_A(zp.to(dev), zc.to(dev), act.to(dev)).cpu()
            lA_all.append(((pred - zn) ** 2).mean(1).numpy())
            lab_all.append(np.full(Tn - 1, ep_lab[e], np.int64))
        lA_all = np.concatenate(lA_all); lab_all = np.concatenate(lab_all)
        # features once per transition
        phis = []
        for e in range(len(ep_obs)):
            zo = Z_obs[e]; a_all = torch.from_numpy(ep_act[e]); Tn = a_all.shape[0]
            phis.append(tanh_feats_t(zo[0:Tn - 1].to(dev), zo[1:Tn].to(dev), a_all[1:Tn].to(dev), mu, sd, R_tanh, b_tanh, dev).cpu())
        PHI = torch.cat(phis, 0)
        base_pred = []
        for e in range(len(ep_obs)):
            zo = Z_obs[e]; a_all = torch.from_numpy(ep_act[e]); Tn = a_all.shape[0]
            base_pred.append(P_A(zo[0:Tn - 1].to(dev), zo[1:Tn].to(dev), a_all[1:Tn].to(dev)).cpu())
        base_pred = torch.cat(base_pred, 0)
        Znext = torch.cat([Z_obs[e][2:len(ep_act[e]) + 1] for e in range(len(ep_obs))], 0)
    lens = [n_ep * (WD.T - 1) for _, n_ep in CHUNKS]
    chunk_lab = ["ABC".index(r) for r, _ in CHUNKS]
    rec = {"seed": seed, "seconds": {}}
    rec["frozen_regime_mse"] = {r: float(lA_all[lab_all == i].mean()) for i, r in enumerate("ABC")}
    log(f"  [seed {seed}] frozen A stream MSE={float(lA_all.mean()):.4f}")
    for mode_name, w in writes.items():
        MBt = torch.from_numpy(w["M_B"]).to(dev); MCt = torch.from_numpy(w["M_C"]).to(dev)
        PHI_d = PHI.to(dev)
        lB = ((base_pred + (PHI_d @ MBt).cpu() - Znext) ** 2).mean(1).numpy()
        lC = ((base_pred + (PHI_d @ MCt).cpu() - Znext) ** 2).mean(1).numpy()
        L = np.stack([lA_all, lB, lC], 1)
        m = eval_stream(L, lab_all, chunk_lab, lens)
        m.update({"frozen_mse": float(lA_all.mean()), "static_B_mse": float(lB.mean()), "static_C_mse": float(lC.mean()),
                  "lam_B": w["lam_B"], "lam_C": w["lam_C"]})
        rec[mode_name] = m
        log(f"  [seed {seed}] {mode_name:<8}: online={m['online_mse']:.4f} oracle={m['oracle_mse']:.4f} frozen={m['frozen_mse']:.4f} "
            f"acc={m['frac_correct']:.3f} delays={m['delays']}")
    rec["seconds"]["total"] = time.time() - t0
    return rec


def aggregate(records):
    out = {"frozen_mse": float(np.mean([r["own"]["frozen_mse"] for r in records])),
           "frozen_regime_mse": {r: float(np.mean([x["frozen_regime_mse"][r] for x in records])) for r in "ABC"}}
    for mode_name in ("own", "anchored"):
        keys = ["online_mse", "oracle_mse", "frac_correct", "frozen_mse", "static_B_mse", "static_C_mse"]
        d = {k: {"mean": float(np.mean([r[mode_name][k] for r in records])),
                 "std": float(np.std([r[mode_name][k] for r in records], ddof=1)) if len(records) > 1 else 0.0} for k in keys}
        for r in "ABC":
            d[f"regime_online_{r}"] = float(np.mean([x[mode_name][f"regime_online_{r}"] for x in records]))
            d[f"regime_oracle_{r}"] = float(np.mean([x[mode_name][f"regime_oracle_{r}"] for x in records]))
        d["delays_per_seed"] = [x[mode_name]["delays"] for x in records]
        out[mode_name] = d
    return out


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
    print(f"[written_sequence] device={dev} seeds={args.seeds} chunks={CHUNKS}", flush=True)
    recs = []
    for sd in args.seeds:
        print(f"[written_sequence] seed {sd}", flush=True)
        recs.append(run_seed(sd, dev))
    agg = aggregate(recs)
    rep = {"project": "Atelier W — The Written Hand",
           "stage": "experiment 5 — sequential regimes A→B→C with online surprise key",
           "device": str(dev), "total_seconds": time.time() - t0,
           "config": {"seeds": args.seeds, "dyn_A": WD.DYN_A, "dyn_B": WD.DYN_B, "dyn_C": DYN_C,
                      "chunks": CHUNKS, "alpha": ALPHA},
           **agg, "per_seed": recs}
    (out / "written_sequence_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")
    with open(out / "written_sequence_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "key", "value_mean", "value_std"])
        w.writerow(["frozen", "frozen_mse", f"{agg['frozen_mse']:.6f}", ""])
        for mode_name in ("own", "anchored"):
            d = agg[mode_name]
            for k in ["online_mse", "oracle_mse", "frac_correct", "static_B_mse", "static_C_mse"]:
                w.writerow([mode_name, k, f"{d[k]['mean']:.6f}", f"{d[k]['std']:.6f}"])
            for r in "ABC":
                w.writerow([mode_name, f"regime_online_{r}", f"{d[f'regime_online_{r}']:.6f}", ""])
    print("\n============ Atelier W — Experiment 5: Sequential regimes A→B→C (online key) ============")
    print(f"frozen A stream MSE: {agg['frozen_mse']:.4f}  per-regime: { {k: round(v,4) for k,v in agg['frozen_regime_mse'].items()} }")
    for mode_name in ("own", "anchored"):
        d = agg[mode_name]
        print(f"\n-- {mode_name} writes --")
        print(f"  online {d['online_mse']['mean']:.4f} ± {d['online_mse']['std']:.4f}   oracle {d['oracle_mse']['mean']:.4f} ± {d['oracle_mse']['std']:.4f}"
              f"   staticB {d['static_B_mse']['mean']:.4f}   staticC {d['static_C_mse']['mean']:.4f}")
        print(f"  key accuracy {d['frac_correct']['mean']*100:.1f}% ± {d['frac_correct']['std']*100:.1f}%   delays per seed {d['delays_per_seed']}")
        print(f"  per-regime online MSE: " + "  ".join(f"{r}={d[f'regime_online_{r}']:.4f}" for r in "ABC") +
              "   (frozen A: " + "  ".join(f"{r}={d[f'regime_oracle_{r}'] if r=='A' else 0:.4f}" for r in "A") + ")")
    print(f"\nresult: {out / 'written_sequence_report.json'}")


if __name__ == "__main__":
    main()
