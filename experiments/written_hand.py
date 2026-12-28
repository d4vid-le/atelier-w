#!/usr/bin/env python
"""Atelier W · Experiment 1 — The Written Hand.

Question: does room learning have to be gradient descent + replay?
On the Studio's 64x64 frozen-canvas studio (PACS: Academy photo -> art_painting
-> cartoon -> sketch, one-way stream, no revisit):

  Baselines (reproduced, same seeds as the Studio):
    when_learned (floor), naive SGD, joint_oracle SGD,
    mixup_320         — Step 9 anchor: ~0.59 MB mixup prototypes + SGD replay
    kcenter_80_mixup  — Step 11 anchor: ~0.16 MB coverage prototypes + SGD replay

  The Written Hand (ours):
    After the Academy the Eye and the Slow Hand S are frozen. Nothing is
    trained in the rooms. Each plate is seen ONCE (one pass):
        e = Eye(x)                     (256-d)
        L = TAESD_encoder(x)           (teacher latent)
        r = L - S(e)                   (the residual the slow skill misses)
        phi(e) = [standardized e ; 1]  (D = 257)
        A += phi phi^T ;  B += phi r^T  (cumulative ridge sufficient statistics)
        M = solve(A + lam I, B)        (closed form; this is the write)
        z = S(e) + M phi(e)            (read; decode through frozen canvas)
    Variants: low-rank SVD truncations of M (r = 8/16/32/64), kernel features
    (1024 random tanh), direct write (no slow Hand), reversed room order.

Usage (from the Atelier W folder):
  PYTHONPATH=../atelier/src ../atelier/.venv/bin/python experiments/written_hand.py --seeds 0 1 2 3 4
  PYTHONPATH=../atelier/src ../atelier/.venv/bin/python experiments/written_hand.py --pilot-lambda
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

ROOT = Path(__file__).resolve().parents[1]          # Atelier W — The Written Hand
STUDIO = ROOT.parent / "atelier"
sys.path.insert(0, str(STUDIO / "src"))

from atelier.canvas import (  # noqa: E402
    EyeCanvas,
    HandAdapter,
    eval_domains,
    load_canvas,
    native_latents,
    render_canvas,
    train_eye_hand,
)
from atelier.gaze import select_protos  # noqa: E402
from atelier.lean import _build_protos, mixup_fn, train_with_replay  # noqa: E402
from atelier.pacs import ACADEMY_DOMAIN, DOMAINS, ROOM_DOMAINS, load_pacs  # noqa: E402
from atelier.validate import _seed_all  # noqa: E402

OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
ALL = list(DOMAINS)
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 15
ORACLE_EPOCHS = 15
BATCH = 128
LR = 1e-3
MIXUP_K = 320
KCENTER_K = 80
KERNEL_N = 1024
KERNEL_SEED = 777
LOWRANKS = [8, 16, 32, 64]

# chosen on the seed-0 validation split by --pilot-lambda (never on test)
LAM_LINEAR = 3000.0
LAM_KERNEL = 10000.0


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def record(errs: dict) -> dict:
    return {
        "old": float(np.mean([errs[d] for d in OLD])),
        "all": float(np.mean([errs[d] for d in ALL])),
        "per_domain": {d: float(errs[d]) for d in ALL},
    }


def eval_z(ae, z_dict: dict, test: dict, device) -> dict:
    """z_dict: {domain: torch CPU tensor (N,4,8,8)} -> {domain: pixel MSE}."""
    out = {}
    for d in ALL:
        rec = render_canvas(ae, z_dict[d], device)
        x = test[d]
        out[d] = float(((rec - x) ** 2).flatten(1).mean(1).mean().item())
    return out


def make_linear_feats(E_flat: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Es = (E_flat - mu) / sd
    return np.concatenate([Es, np.ones((Es.shape[0], 1), np.float32)], axis=1).astype(np.float64)


def make_kernel_feats(mu, sd, n=KERNEL_N, seed=KERNEL_SEED, d=256):
    rng = np.random.default_rng(seed)
    R = rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, n)).astype(np.float32)
    b = rng.normal(0.0, 0.5, size=(n,)).astype(np.float32)

    def feats(E_flat: np.ndarray) -> np.ndarray:
        Es = (E_flat - mu) / sd
        g = np.tanh(Es @ R + b)
        return np.concatenate([Es, g, np.ones((Es.shape[0], 1), np.float32)], axis=1).astype(np.float64)

    return feats


def write_rooms(Etr: dict, Rtr: dict, feats, rooms, lam: float, D: int, out_dim: int = 256):
    """One closed-form cumulative ridge write per room. Returns A, B, [M after each room]."""
    A = np.zeros((D, D), np.float64)
    B = np.zeros((D, out_dim), np.float64)
    Ms = []
    I = np.eye(D)
    for dom in rooms:
        Phi = feats(Etr[dom])
        Rr = Rtr[dom]
        A += Phi.T @ Phi
        B += Phi.T @ Rr
        Ms.append(np.linalg.solve(A + lam * I, B))
    return A, B, Ms


def eval_written(ae, feats, Ete, Ste, M, test, device, add_S=True) -> dict:
    z_dict = {}
    for d in ALL:
        pred = feats(Ete[d]) @ M
        if add_S:
            pred = pred + Ste[d]
        z_dict[d] = torch.from_numpy(pred.astype(np.float32)).view(-1, 4, 8, 8)
    return record(eval_z(ae, z_dict, test, device))


# --------------------------------------------------------------------------- #
# pilot: choose lambda on a 90/10 train validation split (seed 0 only)
# --------------------------------------------------------------------------- #
def pilot_lambda(pacs, L_train, ae, device):
    seed = 0
    _seed_all(seed)
    train = pacs["train"]
    eye = EyeCanvas().to(device)
    hand = HandAdapter().to(device)
    train_eye_hand(eye, hand, train[ACADEMY_DOMAIN], L_train[ACADEMY_DOMAIN],
                   epochs=ACADEMY_EPOCHS, batch=BATCH, lr=LR, seed=100 + seed, device=device)
    for p in eye.parameters():
        p.requires_grad_(False)
    eye.eval()
    Etr, Eval, Ltr, Lval = {}, {}, {}, {}
    rng = np.random.default_rng(123)
    for d in ALL:
        e = eye(train[d].to(device)).float().cpu().flatten(1).numpy().astype(np.float32)
        l = L_train[d].flatten(1).numpy().astype(np.float32)
        perm = rng.permutation(len(e))
        nval = max(1, int(0.1 * len(e)))
        vi, ti = perm[:nval], perm[nval:]
        Etr[d], Eval[d] = e[ti], e[vi]
        Ltr[d], Lval[d] = l[ti], l[vi]
    with torch.no_grad():
        Str = {d: hand(torch.from_numpy(Etr[d]).view(-1, 4, 8, 8).to(device)).flatten(1).cpu().numpy() for d in ALL}
        Sve = {d: hand(torch.from_numpy(Eval[d]).view(-1, 4, 8, 8).to(device)).flatten(1).cpu().numpy() for d in ALL}
    mu, sd = Etr[ACADEMY_DOMAIN].mean(0), Etr[ACADEMY_DOMAIN].std(0) + 1e-6
    Rtr = {d: (Ltr[d] - Str[d]).astype(np.float64) for d in ALL}
    Rval = {d: (Lval[d] - Sve[d]).astype(np.float32) for d in ALL}

    def val_mse(pred: np.ndarray, d):
        return float(np.mean((pred + Sve[d] - Lval[d]) ** 2))

    out = {}
    for name, feats, D, grid in (
        ("linear", lambda E: make_linear_feats(E, mu, sd), 257,
         [0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 100000.0]),
        ("kernel", make_kernel_feats(mu, sd), 256 + KERNEL_N + 1,
         [1.0, 10.0, 100.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0]),
    ):
        rows = []
        for lam in grid:
            _, _, Ms = write_rooms(Etr, Rtr, feats, ROOM_DOMAINS, lam, D)
            M = Ms[-1]
            per = [val_mse(feats(Eval[d]) @ M, d) for d in ALL]
            rows.append((lam, float(np.mean(per)), float(np.mean(per[3:])) if False else None))
        out[name] = rows
        print(f"[pilot] {name} validation residual-MSE by lambda (mean over 4 domains):")
        for lam, v, _ in rows:
            print(f"    lam={lam:>8g}  val_mse={v:.6f}")
    zero = [float(np.mean((Lval[d] - Sve[d]) ** 2)) for d in ALL]
    print(f"[pilot] zero-residual baseline (M=0, S alone) val_mse={np.mean(zero):.6f}")
    return out


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, pacs: dict, L_train: dict, L_test: dict, ae, device,
             lam_lin=LAM_LINEAR, lam_ker=LAM_KERNEL, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    train, test = pacs["train"], pacs["test"]
    rec: dict = {"seed": seed, "arms": {}, "writes": {}, "seconds": {}}

    # ---- Academy ----------------------------------------------------------
    t0 = time.time()
    eye = EyeCanvas().to(device)
    hand = HandAdapter().to(device)
    train_eye_hand(eye, hand, train[ACADEMY_DOMAIN], L_train[ACADEMY_DOMAIN],
                   epochs=ACADEMY_EPOCHS, batch=BATCH, lr=LR, seed=100 + seed, device=device)
    for p in eye.parameters():
        p.requires_grad_(False)
    eye.eval()
    E_train = {d: eye(train[d].to(device)).float().cpu() for d in ALL}
    E_test = {d: eye(test[d].to(device)).float().cpu() for d in ALL}
    init_eval = eval_domains(ae, hand, E_test, test, device)
    base_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    rec["seconds"]["academy"] = time.time() - t0

    def reset_hand():
        hand.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        hand.eval()

    def eval_now():
        return eval_domains(ae, hand, E_test, test, device)

    # ---- naive + when-learned floor --------------------------------------
    t0 = time.time()
    hist = [init_eval]
    for i, dom in enumerate(ROOM_DOMAINS):
        train_with_replay(eye, hand, E_train[dom], L_train[dom], None,
                          epochs=STREAM_EPOCHS, batch=BATCH, lr=LR,
                          seed=1000 + seed * 100 + i, device=device)
        hist.append(eval_now())
    when_learned = {ACADEMY_DOMAIN: init_eval[ACADEMY_DOMAIN],
                    **{dom: hist[i + 1][dom] for i, dom in enumerate(ROOM_DOMAINS)}}
    rec["arms"]["when_learned"] = record(when_learned)
    rec["arms"]["naive"] = record(hist[-1])
    rec["arms"]["slow_hand_only"] = record(init_eval)   # Academy hand, no rooms written
    rec["seconds"]["naive"] = time.time() - t0
    log(f"  [seed {seed}] naive old={rec['arms']['naive']['old']:.4f} "
        f"floor old={rec['arms']['when_learned']['old']:.4f}")

    # ---- joint oracle ------------------------------------------------------
    reset_hand(); t0 = time.time()
    all_E = torch.cat([E_train[d] for d in ALL], 0)
    all_L = torch.cat([L_train[d] for d in ALL], 0)
    train_with_replay(eye, hand, all_E, all_L, None, epochs=ORACLE_EPOCHS,
                      batch=BATCH, lr=LR, seed=5000 + seed, device=device)
    rec["arms"]["joint_oracle"] = record(eval_now())
    rec["seconds"]["oracle"] = time.time() - t0

    # ---- mixup replay anchors (Step 9 / Step 11) ---------------------------
    def mixup_stream(protos, tag):
        reset_hand(); t0 = time.time()
        for i, dom in enumerate(ROOM_DOMAINS):
            doms = [ACADEMY_DOMAIN] + ROOM_DOMAINS[: i + 1]
            fn = mixup_fn([protos[d][0] for d in doms], [protos[d][1] for d in doms])
            train_with_replay(eye, hand, E_train[dom], L_train[dom], fn,
                              epochs=STREAM_EPOCHS, batch=BATCH, lr=LR,
                              seed=1000 + seed * 100 + i, device=device)
        rec["arms"][tag] = record(eval_now())
        rec["seconds"][tag] = time.time() - t0

    protos = _build_protos(E_train, L_train, MIXUP_K, seed)
    mixup_stream(protos, "mixup_320")
    n_mix = sum(protos[d][0].shape[0] for d in ALL)
    protos_kc = {}
    for di, dom in enumerate([ACADEMY_DOMAIN] + ROOM_DOMAINS):
        protos_kc[dom] = select_protos(E_train[dom], L_train[dom], "kcenter",
                                       max(1, KCENTER_K // len(ALL)),
                                       seed * 1000 + KCENTER_K * 10 + di)
    mixup_stream(protos_kc, "kcenter_80_mixup")
    n_kc = sum(protos_kc[d][0].shape[0] for d in ALL)
    log(f"  [seed {seed}] mixup_320 old={rec['arms']['mixup_320']['old']:.4f} "
        f"kcenter_80 old={rec['arms']['kcenter_80_mixup']['old']:.4f}")

    # ---- WRITTEN HAND: freeze Eye + Slow Hand S ----------------------------
    # S must be the ACADEMY hand (the slow skill), not a replay-trained Hand.
    reset_hand()
    t0 = time.time()
    with torch.no_grad():
        Str = {d: hand(E_train[d].to(device)).flatten(1).cpu().numpy() for d in ALL}
        Ste = {d: hand(E_test[d].to(device)).flatten(1).cpu().numpy() for d in ALL}
    Etr = {d: E_train[d].flatten(1).numpy() for d in ALL}
    Ete = {d: E_test[d].flatten(1).numpy() for d in ALL}
    Ltr = {d: L_train[d].flatten(1).numpy() for d in ALL}
    mu = Etr[ACADEMY_DOMAIN].mean(0).astype(np.float32)
    sd = (Etr[ACADEMY_DOMAIN].std(0) + 1e-6).astype(np.float32)
    R_res = {d: (Ltr[d] - Str[d]).astype(np.float64) for d in ALL}

    lin = lambda E: make_linear_feats(E, mu, sd)
    Dlin = 257
    A, B, Ms = write_rooms(Etr, R_res, lin, ROOM_DOMAINS, lam_lin, Dlin)
    curve = [eval_written(ae, lin, Ete, Ste, M, test, device) for M in Ms]
    rec["arms"]["written_linear"] = curve[-1]
    rec["written_linear_curve"] = curve
    rec["writes"]["written_linear"] = {
        "plates_seen": int(sum(len(Etr[d]) for d in ROOM_DOMAINS)),
        "epochs": 0, "passes": 1,
        "M_bytes_fp32": Dlin * 256 * 4,
        "AB_bytes_fp32": (Dlin * Dlin + Dlin * 256) * 4,
        "lam": lam_lin,
    }

    # recompile check: batch ridge from the raw (phi, r) of the stream == RLS
    Phi_all = np.concatenate([lin(Etr[d]) for d in ROOM_DOMAINS], axis=0)
    R_all = np.concatenate([R_res[d] for d in ROOM_DOMAINS], axis=0)
    M_batch = np.linalg.solve(Phi_all.T @ Phi_all + lam_lin * np.eye(Dlin), Phi_all.T @ R_all)
    rec["writes"]["recompile_maxabs_diff"] = float(np.max(np.abs(M_batch - Ms[-1])))

    # low-rank truncations of the linear M
    U, sv, Vt = np.linalg.svd(Ms[-1], full_matrices=False)
    for r in LOWRANKS:
        Mr = (U[:, :r] * sv[:r]) @ Vt[:r, :]
        rec["arms"][f"written_linear_rank{r}"] = eval_written(ae, lin, Ete, Ste, Mr, test, device)
        rec["writes"][f"written_linear_rank{r}"] = {"M_bytes_fp32": (Dlin * r + r * 256) * 4}

    # kernel features
    kfeats = make_kernel_feats(mu, sd)
    Dker = 256 + KERNEL_N + 1
    Ak, Bk, Mk = write_rooms(Etr, R_res, kfeats, ROOM_DOMAINS, lam_ker, Dker)
    rec["arms"]["written_kernel"] = eval_written(ae, kfeats, Ete, Ste, Mk[-1], test, device)
    rec["writes"]["written_kernel"] = {
        "M_bytes_fp32": Dker * 256 * 4,
        "AB_bytes_fp32": (Dker * Dker + Dker * 256) * 4,
        "lam": lam_ker, "features": KERNEL_N,
    }

    # direct write: M maps phi(e) -> L with no slow Hand
    Ld = {d: Ltr[d].astype(np.float64) for d in ALL}
    Ad, Bd, Md = write_rooms(Etr, Ld, lin, ROOM_DOMAINS, lam_lin, Dlin)
    rec["arms"]["written_direct"] = eval_written(ae, lin, Ete, None, Md[-1], test, device, add_S=False)

    # order invariance: reverse the rooms; the final sufficient statistics are the same
    A_rev, B_rev, _ = write_rooms(Etr, R_res, lin, list(reversed(ROOM_DOMAINS)), lam_lin, Dlin)
    M_rev = np.linalg.solve(A_rev + lam_lin * np.eye(Dlin), B_rev)
    rec["writes"]["order_invariance_maxabs_M"] = float(np.max(np.abs(M_rev - Ms[-1])))
    rec["arms"]["written_linear_reversed"] = eval_written(ae, lin, Ete, Ste, M_rev, test, device)

    rec["bytes"] = {"pair_bytes": 2 * 4 * 8 * 8 * 4,
                    "mixup_320_pairs": int(n_mix), "mixup_320_bytes": int(n_mix) * 2048,
                    "kcenter_80_pairs": int(n_kc), "kcenter_80_bytes": int(n_kc) * 2048}
    rec["seconds"]["written"] = time.time() - t0
    rec["seconds"]["seed_total"] = time.time() - t_seed
    log(f"  [seed {seed}] written_linear old={rec['arms']['written_linear']['old']:.4f} "
        f"rank32={rec['arms']['written_linear_rank32']['old']:.4f} "
        f"kernel={rec['arms']['written_kernel']['old']:.4f} "
        f"direct={rec['arms']['written_direct']['old']:.4f} "
        f"reversed={rec['arms']['written_linear_reversed']['old']:.4f} "
        f"total={rec['seconds']['seed_total']:.1f}s")
    return rec


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
ARM_NOTES = {
    "when_learned": "floor: each room's error right after it was learned (naive history)",
    "joint_oracle": "upper bound: one Hand trained jointly on all four cultures",
    "slow_hand_only": "Academy Hand alone (Eye+Hand frozen after photo; M=0)",
    "naive": "SGD Hand, 15 epochs/room, no replay",
    "mixup_320": "Step 9 anchor: k-means medoids (K=320) + mixup replay + SGD, 15 epochs/room",
    "kcenter_80_mixup": "Step 11 anchor: k-center coverage (K=80) + mixup replay + SGD",
    "written_linear": "ours: frozen Eye+Slow Hand; one closed-form cumulative-ridge write per room (D=257)",
    "written_linear_rank8": "ours: rank-8 truncated M",
    "written_linear_rank16": "ours: rank-16 truncated M",
    "written_linear_rank32": "ours: rank-32 truncated M",
    "written_linear_rank64": "ours: rank-64 truncated M",
    "written_kernel": "ours: 1024 random tanh features (D=1281), closed-form write",
    "written_direct": "ablation: no slow Hand; M maps phi(e) -> L directly",
    "written_linear_reversed": "ablation: rooms reversed; final sufficient statistics identical",
}


def _summ(vals) -> dict:
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "n": int(len(a)), "min": float(a.min()), "max": float(a.max())}


def aggregate(records: list[dict]) -> dict:
    arms = {}
    for arm in records[0]["arms"]:
        olds = [r["arms"][arm]["old"] for r in records]
        alls = [r["arms"][arm]["all"] for r in records]
        per = {d: _summ([r["arms"][arm]["per_domain"][d] for r in records]) for d in ALL}
        arms[arm] = {"old": _summ(olds), "all": _summ(alls), "per_domain": per}
    # derived: gap avoided vs the reproduced naive/floor
    derived = {}
    for arm in records[0]["arms"]:
        if arm in ("when_learned", "joint_oracle"):
            continue
        vals = []
        for r in records:
            fl = r["arms"]["when_learned"]["old"]
            nv = r["arms"]["naive"]["old"]
            gap = nv - fl
            vals.append((nv - r["arms"][arm]["old"]) / gap if gap > 0 else float("nan"))
        derived[arm] = _summ(vals)
    # paired diffs vs mixup_320 anchor
    paired = {}
    for arm in records[0]["arms"]:
        if arm in ("when_learned", "joint_oracle", "mixup_320"):
            continue
        d = np.array([r["arms"][arm]["old"] - r["arms"]["mixup_320"]["old"] for r in records])
        paired[arm] = {"vs": "mixup_320", "mean_diff": float(d.mean()),
                       "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                       "better_in": int((d < 0).sum()), "n": int(len(d))}
    first = records[0]
    bytes_info = {
        "mixup_320_bytes": float(np.mean([r["bytes"]["mixup_320_bytes"] for r in records])),
        "kcenter_80_bytes": float(np.mean([r["bytes"]["kcenter_80_bytes"] for r in records])),
        "written_linear_M_bytes": first["writes"]["written_linear"]["M_bytes_fp32"],
        "written_linear_AB_bytes": first["writes"]["written_linear"]["AB_bytes_fp32"],
        "written_linear_rank_bytes": {k: first["writes"][k]["M_bytes_fp32"] for k in first["writes"] if k.startswith("written_linear_rank")},
        "written_kernel_M_bytes": first["writes"]["written_kernel"]["M_bytes_fp32"],
        "written_kernel_AB_bytes": first["writes"]["written_kernel"]["AB_bytes_fp32"],
        "lam_linear": LAM_LINEAR, "lam_kernel": LAM_KERNEL,
        "recompile_maxabs_diff": max(r["writes"]["recompile_maxabs_diff"] for r in records),
        "order_invariance_maxabs_M": max(r["writes"]["order_invariance_maxabs_M"] for r in records),
    }
    # written-linear forgetting curve across the three rooms
    curve = {}
    for i in range(len(records[0]["written_linear_curve"])):
        curve[str(i + 1)] = {
            "old": _summ([r["written_linear_curve"][i]["old"] for r in records]),
            "all": _summ([r["written_linear_curve"][i]["all"] for r in records]),
        }
    return {"arms": arms, "derived": derived, "paired": paired, "bytes": bytes_info,
            "written_linear_curve": curve}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--pilot-lambda", action="store_true")
    args = ap.parse_args(argv)

    device = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    pacs = load_pacs(STUDIO / "data" / "pacs")
    ae = load_canvas(device)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in ALL}
    L_test = {d: native_latents(ae, pacs["test"][d], device) for d in ALL}
    print(f"[written_hand] teacher latents ready in {time.time() - t0:.1f}s (device={device})", flush=True)

    if args.pilot_lambda:
        pilot_lambda(pacs, L_train, ae, device)
        return

    out_dir = Path(args.results)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in args.seeds:
        print(f"[written_hand] seed {seed}", flush=True)
        records.append(run_seed(seed, pacs, L_train, L_test, ae, device))
    agg = aggregate(records)
    report = {"project": "Atelier W — The Written Hand",
              "stage": "experiment 1 — closed-form writes vs SGD + replay (64x64 studio, PACS)",
              "device": str(device), "total_seconds": time.time() - t0,
              "config": {"seeds": args.seeds, "academy_epochs": ACADEMY_EPOCHS,
                         "stream_epochs": STREAM_EPOCHS, "batch": BATCH, "lr": LR,
                         "mixup_k": MIXUP_K, "kcenter_k": KCENTER_K,
                         "kernel_n": KERNEL_N, "lowranks": LOWRANKS,
                         "lam_linear": LAM_LINEAR, "lam_kernel": LAM_KERNEL},
              **agg, "per_seed": records}
    (out_dir / "written_hand_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")

    with open(out_dir / "written_hand_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "memory_bytes", "old_mean", "old_std", "all_mean", "all_std", "note"])
        mem = {"mixup_320": agg["bytes"]["mixup_320_bytes"],
               "kcenter_80_mixup": agg["bytes"]["kcenter_80_bytes"],
               "written_linear": agg["bytes"]["written_linear_M_bytes"],
               "written_kernel": agg["bytes"]["written_kernel_M_bytes"],
               "written_direct": agg["bytes"]["written_linear_M_bytes"]}
        for r in LOWRANKS:
            mem[f"written_linear_rank{r}"] = agg["bytes"]["written_linear_rank_bytes"][f"written_linear_rank{r}"]
        for arm, a in agg["arms"].items():
            w.writerow([arm, mem.get(arm, ""), f"{a['old']['mean']:.6f}", f"{a['old']['std']:.6f}",
                        f"{a['all']['mean']:.6f}", f"{a['all']['std']:.6f}", ARM_NOTES.get(arm, "")])

    print("\n================ Atelier W — Experiment 1: The Written Hand ================")
    print(f"{'arm':<26}{'old MSE':>18}{'all MSE':>18}{'gap avoided':>14}")
    for arm, a in agg["arms"].items():
        gap = agg["derived"].get(arm, {}).get("mean", float("nan"))
        print(f"{arm:<26}{a['old']['mean']:>10.4f} ± {a['old']['std']:<7.4f}"
              f"{a['all']['mean']:>10.4f} ± {a['all']['std']:<7.4f}{gap * 100:>12.1f}%")
    print("\nbytes (fp32, inference state M; write-time sufficient stats A,B in parentheses):")
    b = agg["bytes"]
    print(f"  written_linear   M {b['written_linear_M_bytes'] / 1e3:.0f} KB (A+B {b['written_linear_AB_bytes'] / 1e3:.0f} KB)")
    print(f"  written_kernel   M {b['written_kernel_M_bytes'] / 1e3:.0f} KB (A+B {b['written_kernel_AB_bytes'] / 1e3:.0f} KB)")
    print(f"  written low-rank M: " + ", ".join(f"{k.rsplit('rank', 1)[-1]}: {v / 1e3:.1f} KB" for k, v in b["written_linear_rank_bytes"].items()))
    print(f"  mixup_320        {b['mixup_320_bytes'] / 1e3:.0f} KB;  kcenter_80 {b['kcenter_80_bytes'] / 1e3:.0f} KB")
    print(f"  recompile diff {b['recompile_maxabs_diff']:.2e}; order-invariance diff {b['order_invariance_maxabs_M']:.2e}")
    print("\npaired vs mixup_320 (negative = written better):")
    for arm, p in agg["paired"].items():
        print(f"  {arm:<24} {p['mean_diff']:+.5f} ± {p['std']:.5f}  better in {p['better_in']}/{p['n']}")
    print(f"\nresult: {out_dir / 'written_hand_report.json'}")


if __name__ == "__main__":
    main()
