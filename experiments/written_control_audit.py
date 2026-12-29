#!/usr/bin/env python
"""Pre-10A — pre-registered control audit + optimism-gap diagnosis (puck world).

Implements `experiments/prereg_control_audit.md` (committed before any test-pool run).

Run one seed (parallel-friendly; CPU by default, ~2x faster than MPS for this loop):
  ../atelier/.venv/bin/python experiments/written_control_audit.py --seeds 0 --pool test \
      --episodes 64 --results results/control_audit --threads 3

Pilot on the validation pool (allowed; validation is for selection/pilots, never reported as test):
  ../atelier/.venv/bin/python experiments/written_control_audit.py --seeds 0 --pool validation --episodes 8 --arms frozen_A anchored

Merge all seed files -> report JSON + summary CSV (oracles, paired deltas + bootstrap CIs):
  ../atelier/.venv/bin/python experiments/written_control_audit.py --merge --results results/control_audit
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atelier_w import cem as CM
from atelier_w import metrics as MT
from atelier_w import models as MD
from atelier_w import pools as PL
from atelier_w import puckworld as PW
from atelier_w import writes as WR
ARMS = ["frozen_A", "own", "anchored", "naive_B_1pass", "naive_B_12ep", "joint_unkeyed",
        "joint_oracle", "adapter_B", "adapter_BA", "true_sim", "random"]
WRITE_HYPS = ["frozen_A", "own", "anchored"]
S_PLAN, ITERS_PLAN, TOPK_PLAN = 128, 10, 16
ADAPTER_LRS = (1e-3, 3e-3)
ADAPTER_EPOCHS = 12


# --------------------------------------------------------------------------- #
# model building for one seed (all on CPU)
# --------------------------------------------------------------------------- #
def finetune_latent(P_A, encB, epochs, seed, dev):
    """Fine-tune P_A on B encoded transitions for `epochs` epochs (Exp 3 recipe, cached latents)."""
    torch.manual_seed(seed)
    P = MD.Predictor().to(dev)
    P.load_state_dict(P_A.state_dict())
    P.train()
    opt = torch.optim.Adam(P.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    Nb = encB["prev"].shape[0]
    for _ in range(epochs):
        perm = torch.randperm(Nb, generator=gen)
        for i in range(0, Nb, PW.BATCH):
            idx = perm[i:i + PW.BATCH]
            zp = encB["prev"][idx].to(dev)
            zc = encB["cur"][idx].to(dev)
            zn = encB["nxt"][idx].to(dev)
            a = encB["act"][idx].to(dev)
            loss = F.mse_loss(P(zp, zc, a), zn)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    P.eval()
    return P


def train_predictor_latent(enc, seed, epochs, cdim, lr, dev):
    torch.manual_seed(seed)
    P = MD.Predictor(cdim=cdim).to(dev)
    opt = torch.optim.Adam(P.parameters(), lr=lr)
    N = enc["prev"].shape[0]
    gen = torch.Generator().manual_seed(seed)
    c0 = None
    if cdim:
        c0 = torch.zeros(N, cdim)
        c0[:, 0] = 1.0
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, PW.BATCH):
            idx = perm[i:i + PW.BATCH]
            zp = enc["prev"][idx].to(dev)
            zc = enc["cur"][idx].to(dev)
            zn = enc["nxt"][idx].to(dev)
            a = enc["act"][idx].to(dev)
            cc = c0[idx].to(dev) if cdim else None
            loss = F.mse_loss(P(zp, zc, a, cc), zn)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    P.eval()
    return P


def train_joint_oracle_latent(encA, encB, seed, epochs, lr, dev):
    """Exp 2–3 `P_jc` recipe (label-conditioned predictor, 2-d one-hot) on cached latents."""
    torch.manual_seed(seed)
    P = MD.Predictor(cdim=2).to(dev)
    opt = torch.optim.Adam(P.parameters(), lr=lr)
    Na = encA["prev"].shape[0]
    Ntot = Na + encB["prev"].shape[0]
    keys = ("prev", "cur", "nxt", "act")
    big = {k: torch.cat([encA[k], encB[k]], 0) for k in keys}
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(Ntot, generator=gen)
        for i in range(0, Ntot, PW.BATCH):
            idx = perm[i:i + PW.BATCH]
            m = idx < Na
            ia = idx[m]
            ib = idx[~m] - Na
            la = lb = 0.0
            if len(ia):
                zpa, zca, zna, aa = (big["prev"][ia].to(dev), big["cur"][ia].to(dev),
                                     big["nxt"][ia].to(dev), big["act"][ia].to(dev))
                ca = torch.zeros(len(ia), 2, device=dev)
                ca[:, 0] = 1.0
                la = F.mse_loss(P(zpa, zca, aa, ca), zna)
            if len(ib):
                zpb, zcb, znb, ab = (big["prev"][ib].to(dev), big["cur"][ib].to(dev),
                                     big["nxt"][ib].to(dev), big["act"][ib].to(dev))
                cb = torch.zeros(len(ib), 2, device=dev)
                cb[:, 1] = 1.0
                lb = F.mse_loss(P(zpb, zcb, ab, cb), znb)
            loss = la + lb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    P.eval()
    return P


def train_adapter(Ftr, Rtr, lr, seed, epochs=ADAPTER_EPOCHS, batch=256):
    """Matched-parameter gradient adapter: linear head on the SAME tanh features, trained by Adam."""
    torch.manual_seed(seed)
    F_t = torch.from_numpy(np.ascontiguousarray(Ftr, dtype=np.float32))
    R_t = torch.from_numpy(np.ascontiguousarray(Rtr, dtype=np.float32))
    M = torch.zeros(F_t.shape[1], R_t.shape[1], requires_grad=True)
    opt = torch.optim.Adam([M], lr=lr)
    gen = torch.Generator().manual_seed(seed)
    N = F_t.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            loss = F.mse_loss(F_t[idx] @ M, R_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return M.detach().numpy().astype(np.float32)


def build_seed_models(seed, dev, log=print):
    t0 = time.time()
    A_tr = PL.sim_transitions(seed, "A", "train")
    A_va = PL.sim_transitions(seed, "A", "val")
    B_tr = PL.sim_transitions(seed, "B", "train")
    B_va = PL.sim_transitions(seed, "B", "val")
    E, P_A = MD.train_academy(seed, A_tr, dev)
    for p in E.parameters():
        p.requires_grad_(False)
    enc = {"Atr": MD.encode_dataset(E, A_tr, dev), "Ava": MD.encode_dataset(E, A_va, dev),
           "Btr": MD.encode_dataset(E, B_tr, dev), "Bva": MD.encode_dataset(E, B_va, dev)}
    log(f"  [seed {seed}] academy + encode {time.time()-t0:.1f}s")

    # ---- feature basis (seed 777, A-train standardization) --------------------
    U_A = WR.u_raw(enc["Atr"])
    mu = U_A.mean(0).astype(np.float32)
    sd = (U_A.std(0) + 1e-6).astype(np.float32)
    R, b = WR.tanh_params(777, mu.shape[0], 2048)
    F_ = {k: WR.features_tanh(WR.u_raw(enc[k]), mu, sd, R, b) for k in enc}
    Res = {k: WR.resid_of(P_A, enc[k], dev) for k in enc}

    # ---- own (B only) & anchored (B + A) writes, proper train->val lambda ----
    lam_own, val_own, M_own = WR.select_lam_train_val(F_["Btr"], Res["Btr"], F_["Bva"], Res["Bva"], WR.LAMS_ANCHORED)
    M_own = M_own.astype(np.float32)
    Fba = np.concatenate([F_["Btr"], F_["Atr"]], 0)
    Rba = np.concatenate([Res["Btr"], Res["Atr"]], 0)
    best = None
    for lam in WR.LAMS_ANCHORED:
        M = WR.ridge_write(Fba, Rba, lam)
        v = 0.5 * (float(((F_["Bva"] @ M - Res["Bva"]) ** 2).mean()) +
                   float(((F_["Ava"] @ M - Res["Ava"]) ** 2).mean()))
        if best is None or v < best[1]:
            best = (lam, v, M)
    lam_anch, val_anch, M_anch = best
    M_anch = M_anch.astype(np.float32)
    wt = {"R": R, "b": b, "mu_u": mu, "sd_u": sd}
    wt_dev = WR.write_tensors(wt, dev)
    g_own, sel_own = WR.select_gamma(E, P_A, wt_dev, M_own, seed, dev)
    g_anch, sel_anch = WR.select_gamma(E, P_A, wt_dev, M_anch, seed, dev)

    # ---- SGD predictors (cached latents) -------------------------------------
    t1 = time.time()
    P_1 = finetune_latent(P_A, enc["Btr"], 1, seed, dev)
    P_12 = finetune_latent(P_A, enc["Btr"], PW.NAIVE_EPOCHS, seed, dev)
    encAB = {k: torch.cat([enc["Atr"][k], enc["Btr"][k]], 0) for k in ("prev", "cur", "nxt", "act")}
    P_ju = train_predictor_latent(encAB, seed + 7, PW.ORACLE_EPOCHS, 0, 2e-3, dev)
    P_jc = train_joint_oracle_latent(enc["Atr"], enc["Btr"], seed + 11, PW.ORACLE_EPOCHS, 2e-3, dev)
    log(f"  [seed {seed}] SGD predictors {time.time()-t1:.1f}s")

    # ---- matched-parameter gradient adapters (same features/params/rows) -----
    t1 = time.time()
    best_b = None
    for lr in ADAPTER_LRS:
        M = train_adapter(F_["Btr"], Res["Btr"], lr, seed)
        v = float(((F_["Bva"] @ M - Res["Bva"]) ** 2).mean())
        if best_b is None or v < best_b[1]:
            best_b = (lr, v, M)
    lr_adB, val_adB, M_adB = best_b
    best_ba = None
    for lr in ADAPTER_LRS:
        M = train_adapter(Fba, Rba, lr, seed)
        v = 0.5 * (float(((F_["Bva"] @ M - Res["Bva"]) ** 2).mean()) +
                   float(((F_["Ava"] @ M - Res["Ava"]) ** 2).mean()))
        if best_ba is None or v < best_ba[1]:
            best_ba = (lr, v, M)
    lr_adBA, val_adBA, M_adBA = best_ba
    g_adB, _ = WR.select_gamma(E, P_A, wt_dev, M_adB, seed, dev)
    g_adBA, _ = WR.select_gamma(E, P_A, wt_dev, M_adBA, seed, dev)
    log(f"  [seed {seed}] adapters {time.time()-t1:.1f}s (lr_B={lr_adB:g}, lr_BA={lr_adBA:g})")

    models = dict(E=E, P_A=P_A, P_1=P_1, P_12=P_12, P_ju=P_ju, P_jc=P_jc,
                  wt_dev=wt_dev, M_own=M_own, M_anch=M_anch, M_adB=M_adB, M_adBA=M_adBA,
                  g_own=g_own, g_anch=g_anch, g_adB=g_adB, g_adBA=g_adBA)
    info = {"lam_own": lam_own, "val_resid_own": val_own, "lam_anchored": lam_anch, "val_resid_anchored": val_anch,
            "gamma_own": g_own, "gamma_anchored": g_anch,
            "gamma_own_sel": {str(k): v for k, v in sel_own.items()},
            "gamma_anchored_sel": {str(k): v for k, v in sel_anch.items()},
            "lr_adapter_B": lr_adB, "val_mse_adapter_B": val_adB, "gamma_adapter_B": g_adB,
            "lr_adapter_BA": lr_adBA, "val_mse_adapter_BA": val_adBA, "gamma_adapter_BA": g_adBA,
            "adapter_params": int(M_adB.size), "build_seconds": time.time() - t0}
    log(f"  [seed {seed}] lam own/anch={lam_own:g}/{lam_anch:g}  gamma own/anch={g_own:g}/{g_anch:g}  "
        f"adapter lr={lr_adB:g}/{lr_adBA:g}  build {time.time()-t0:.1f}s")
    return models, info


def make_pred_fns(models, dev):
    E = models["E"]; P_A = models["P_A"]; wt_dev = models["wt_dev"]
    fA = lambda zp, zc, a: P_A(zp, zc, a)
    ownB = WR.write_pred_fn(P_A, wt_dev, models["M_own"], models["g_own"], dev)
    anch = WR.write_pred_fn(P_A, wt_dev, models["M_anch"], models["g_anch"], dev)
    adB = WR.write_pred_fn(P_A, wt_dev, models["M_adB"], models["g_adB"], dev)
    adBA = WR.write_pred_fn(P_A, wt_dev, models["M_adBA"], models["g_adBA"], dev)
    P_1, P_12, P_ju, P_jc = models["P_1"], models["P_12"], models["P_ju"], models["P_jc"]

    def jo(reg):
        c = torch.tensor([1.0, 0.0] if reg == "A" else [0.0, 1.0], device=dev)
        return lambda zp, zc, a: P_jc(zp, zc, a, c.expand(zp.shape[0], 2))

    return {
        "frozen_A": {"A": fA, "B": fA},
        "own": {"A": fA, "B": ownB},
        "anchored": {"A": anch, "B": anch},
        "naive_B_1pass": {"A": lambda zp, zc, a: P_1(zp, zc, a), "B": lambda zp, zc, a: P_1(zp, zc, a)},
        "naive_B_12ep": {"A": lambda zp, zc, a: P_12(zp, zc, a), "B": lambda zp, zc, a: P_12(zp, zc, a)},
        "joint_unkeyed": {"A": lambda zp, zc, a: P_ju(zp, zc, a), "B": lambda zp, zc, a: P_ju(zp, zc, a)},
        "joint_oracle": {"A": jo("A"), "B": jo("B")},
        "adapter_B": {"A": fA, "B": adB},
        "adapter_BA": {"A": adBA, "B": adBA},
    }


# --------------------------------------------------------------------------- #
# control episode with optimism-gap logging
# --------------------------------------------------------------------------- #
def true_plan_cost(s, goal, plan, dyn):
    st = s.copy()
    prof = []
    for j in range(len(plan)):
        st = CM.step_state(st, plan[j], dyn)
        prof.append(float(((st[:2] - goal) ** 2).sum()))
    return float(sum(prof)), np.asarray(prof, np.float32)


def run_episode(E, W, dev, s0, goal, dyn, rng_seed, H, pred_fn=None, true_sim=False,
                S=S_PLAN, iters=ITERS_PLAN, topk=TOPK_PLAN, log_gap=True):
    rng = np.random.default_rng(rng_seed)
    s = s0.copy()
    goal = np.asarray(goal, np.float32)
    if not true_sim:
        z0 = CM.encode_state(E, s, dev)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal).to(dev)
    true_pos = [s[:2].copy()]
    steps = []
    for t in range(CM.CTRL_STEPS):
        with torch.no_grad():
            if true_sim:
                a, plan, c_pred, pred_prof = CM.cem_true_cost_plan(s, goal, dyn, rng, S, iters, H, topk)
            else:
                a, plan, c_pred, pred_prof = CM.cem_plan_cost_plan(pred_fn, zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                                                   S, iters, H, topk, cost_mode="run")
        if log_gap:
            c_real, real_prof = true_plan_cost(s, goal, plan, dyn)
        else:
            c_real, real_prof = None, None
        s = CM.step_state(s, a, dyn)
        true_pos.append(s[:2].copy())
        if not true_sim:
            znew = CM.encode_state(E, s, dev)
            zp, zc = zc, znew
        steps.append({"c_pred": float(c_pred), "c_real": None if c_real is None else float(c_real),
                      "pred_prof": pred_prof if log_gap else None,
                      "real_prof": real_prof if log_gap else None, "c_act": None})
    pos = np.stack(true_pos)
    if log_gap:
        for t in range(CM.CTRL_STEPS):
            if t + H <= CM.CTRL_STEPS:
                seg = pos[t + 1:t + 1 + H]
                steps[t]["c_act"] = float(((seg - goal[None]) ** 2).sum())
    d = float(np.linalg.norm(s[:2] - goal))
    return {"final_dist": d, "success": float(d < CM.SUCCESS_R), "steps": steps}


def eval_arm(E, W, dev, pred_fn, episodes, dyn, H, true_sim=False, log_gap=True,
             S=S_PLAN, iters=ITERS_PLAN, topk=TOPK_PLAN):
    eps_out = []
    pred_sum = np.zeros(H)
    real_sum = np.zeros(H)
    gap_t_sum = np.zeros(CM.CTRL_STEPS)
    n = 0
    for idx, s0, goal in episodes:
        r = run_episode(E, W, dev, s0, goal, dyn, PL.control_rng_seed(idx), H, pred_fn, true_sim, S, iters, topk, log_gap)
        rec = {"idx": int(idx), "success": r["success"], "final_dist": r["final_dist"]}
        if log_gap:
            st = r["steps"]
            cp = np.array([x["c_pred"] for x in st])
            cr = np.array([x["c_real"] for x in st])
            ca = np.array([np.nan if x["c_act"] is None else x["c_act"] for x in st])
            gap = cr - cp
            valid = ~np.isnan(ca)
            rec.update({
                "gap_plan_mean": float(gap.mean()),
                "gap_plan_last": float(gap[-1]),
                "gap_closed_mean": float(np.nanmean(ca - cp)) if valid.any() else None,
                "c_pred_mean": float(cp.mean()),
                "c_real_mean": float(cr.mean()),
                "optimistic_frac": float((cr > cp).mean()),
            })
            pred_sum += np.mean([x["pred_prof"] for x in st], axis=0)
            real_sum += np.mean([x["real_prof"] for x in st], axis=0)
            gap_t_sum += gap
            n += 1
        eps_out.append(rec)
    out = {"episodes": eps_out,
           "final_dist": float(np.mean([e["final_dist"] for e in eps_out])),
           "success": float(np.mean([e["success"] for e in eps_out]))}
    if log_gap and n:
        out["pred_profile"] = (pred_sum / n).tolist()
        out["real_profile"] = (real_sum / n).tolist()
        out["gap_by_t"] = (gap_t_sum / n).tolist()
        out["gap_plan_mean"] = float(np.mean([e["gap_plan_mean"] for e in eps_out]))
        gcs = [e["gap_closed_mean"] for e in eps_out if e["gap_closed_mean"] is not None]
        out["gap_closed_mean"] = float(np.mean(gcs)) if gcs else None
        out["optimistic_frac"] = float(np.mean([e["optimistic_frac"] for e in eps_out]))
    return out


def run_random(episodes, dyn):
    eps_out = []
    for idx, s0, goal in episodes:
        rng = np.random.default_rng(9000 + idx)
        s = s0.copy()
        for _ in range(CM.CTRL_STEPS):
            s = CM.step_state(s, rng.uniform(-1, 1, 2).astype(np.float32), dyn)
        d = float(np.linalg.norm(s[:2] - goal))
        eps_out.append({"idx": int(idx), "success": float(d < CM.SUCCESS_R), "final_dist": d})
    return {"episodes": eps_out, "final_dist": float(np.mean([e["final_dist"] for e in eps_out])),
            "success": float(np.mean([e["success"] for e in eps_out]))}


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed, dev, regimes, horizons, pool, episodes_limit, arms, results_dir, threads=3, log=print):
    torch.set_num_threads(threads)
    t0 = time.time()
    models, info = build_seed_models(seed, dev, log)
    E, W = models["E"], CM.make_probe(models["E"], PL.sim_transitions(seed, "A", "train"), dev)
    # NOTE: make_probe needs A_train transitions exactly as in Exp 6 (uses A_tr["cur"] and state_cur)
    fns = make_pred_fns(models, dev)
    episodes = PL.control_pool_with_indices(seed, pool)
    if episodes_limit:
        episodes = episodes[:episodes_limit]
    res = {"seed": seed, "pool": pool, "n_episodes": len(episodes), "horizons": list(horizons),
           "regimes": list(regimes), "config": {"S": S_PLAN, "iters": ITERS_PLAN, "topk": TOPK_PLAN,
                                                 "ctrl_steps": CM.CTRL_STEPS, "threads": threads,
                                                 "device": str(dev), "adapter_epochs": ADAPTER_EPOCHS,
                                                 "adapter_lrs": list(ADAPTER_LRS), "arms": list(arms)},
           "models": info, "test": {}, "validation": {}}
    out_path = Path(results_dir) / f"control_audit_seed{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # validation-pool pass for the three write hypotheses (for the pre-registered val_best oracle)
    if pool == "test":
        val_eps = PL.control_pool_with_indices(seed, "validation")
        for H in horizons:
            res["validation"][str(H)] = {}
            for reg in regimes:
                dyn = PW.DYN_A if reg == "A" else PW.DYN_B
                res["validation"][str(H)][reg] = {}
                for arm in WRITE_HYPS:
                    r = eval_arm(E, W, dev, fns[arm][reg], val_eps, dyn, H, log_gap=False)
                    res["validation"][str(H)][reg][arm] = {"final_dist": r["final_dist"], "success": r["success"],
                                                           "episodes": r["episodes"]}
                log(f"  [seed {seed}] validation H={H} {reg}: " + " ".join(
                    f"{a} {res['validation'][str(H)][reg][a]['final_dist']:.3f}" for a in WRITE_HYPS), flush=True)
        out_path.write_text(json.dumps(res, indent=1) + "\n")

    for H in horizons:
        res["test"][str(H)] = {}
        for reg in regimes:
            dyn = PW.DYN_A if reg == "A" else PW.DYN_B
            res["test"][str(H)][reg] = {}
            for arm in arms:
                t1 = time.time()
                if arm == "random":
                    r = run_random(episodes, dyn)
                else:
                    true_sim = arm == "true_sim"
                    r = eval_arm(E, W, dev, None if true_sim else fns[arm][reg], episodes, dyn, H, true_sim=true_sim)
                res["test"][str(H)][reg][arm] = r
                log(f"  [seed {seed}] H={H} {reg} {arm:<14} dist {r['final_dist']:.3f} succ {r['success']:.3f}"
                    + (f" gap {r.get('gap_plan_mean', float('nan')):.3f}" if r.get("gap_plan_mean") is not None else "")
                    + f" ({time.time()-t1:.1f}s)", flush=True)
            out_path.write_text(json.dumps(res, indent=1) + "\n")
    res["seconds"] = time.time() - t0
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    log(f"  [seed {seed}] total {res['seconds']:.1f}s -> {out_path}")
    return res


# --------------------------------------------------------------------------- #
# merge + analysis
# --------------------------------------------------------------------------- #
def _ep_arrays(seed_rec, H, reg, arm, key):
    eps = seed_rec["test"][str(H)][reg][arm]["episodes"]
    idx = np.array([e["idx"] for e in eps])
    vals = np.array([np.nan if e.get(key) is None else e[key] for e in eps], float)
    order = np.argsort(idx)
    return idx[order], vals[order]


def paired_stats(a_list, b_list, n_boot=10000, seed=0):
    """Paired deltas a - b: per-seed means, bootstrap CI over seeds, stratified episode bootstrap CI."""
    rng = np.random.default_rng(seed)
    seed_deltas = np.array([float(np.mean(a) - np.mean(b)) for a, b in zip(a_list, b_list)])
    ns = len(seed_deltas)
    idx = rng.integers(0, ns, size=(n_boot, ns))
    boot_seed = seed_deltas[idx].mean(1)
    boot_ep = np.zeros(n_boot)
    for a, b in zip(a_list, b_list):
        d = a - b
        ii = rng.integers(0, len(d), size=(n_boot, len(d)))
        boot_ep += d[ii].mean(1)
    boot_ep /= ns
    all_d = np.concatenate([a - b for a, b in zip(a_list, b_list)])
    return {"delta_mean": float(seed_deltas.mean()), "per_seed": seed_deltas.tolist(),
            "ci_seed": [float(np.quantile(boot_seed, 0.025)), float(np.quantile(boot_seed, 0.975))],
            "ci_episode": [float(np.quantile(boot_ep, 0.025)), float(np.quantile(boot_ep, 0.975))],
            "frac_positive": float((all_d > 0).mean()), "n_episodes": int(len(all_d))}


def merge(results_dir, out_dir=None, log=print):
    results_dir = Path(results_dir)
    files = sorted(results_dir.glob("control_audit_seed*.json"))
    if not files:
        raise SystemExit(f"no seed files in {results_dir}")
    seeds = [json.loads(f.read_text()) for f in files]
    seeds.sort(key=lambda r: r["seed"])
    cfg = seeds[0]["config"]
    horizons = seeds[0]["horizons"]
    regimes = seeds[0]["regimes"]
    arms = cfg["arms"]
    n_ep = seeds[0]["n_episodes"]
    out_dir = Path(out_dir) if out_dir else results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ----- per arm × H × regime aggregates ------------------------------------
    agg = {}
    for H in horizons:
        agg[str(H)] = {}
        for reg in regimes:
            agg[str(H)][reg] = {}
            for arm in arms:
                d_list = [s["test"][str(H)][reg][arm]["final_dist"] for s in seeds]
                s_list = [s["test"][str(H)][reg][arm]["success"] for s in seeds]
                entry = {"final_dist": MT.mean_std(d_list), "success": MT.mean_std(s_list),
                         "final_dist_per_seed": d_list, "success_per_seed": s_list}
                if "gap_plan_mean" in seeds[0]["test"][str(H)][reg][arm]:
                    for k in ("gap_plan_mean", "gap_closed_mean", "optimistic_frac"):
                        v = [s["test"][str(H)][reg][arm].get(k) for s in seeds if s["test"][str(H)][reg][arm].get(k) is not None]
                        entry[k] = MT.mean_std(v) if v else None
                    entry["pred_profile"] = np.mean([s["test"][str(H)][reg][arm]["pred_profile"] for s in seeds], 0).tolist()
                    entry["real_profile"] = np.mean([s["test"][str(H)][reg][arm]["real_profile"] for s in seeds], 0).tolist()
                    entry["gap_by_t"] = np.mean([s["test"][str(H)][reg][arm]["gap_by_t"] for s in seeds], 0).tolist()
                agg[str(H)][reg][arm] = entry

    # ----- write-family oracles over {frozen_A, own, anchored} ----------------
    oracles = {}
    for H in horizons:
        oracles[str(H)] = {}
        for reg in regimes:
            # val_best: per seed, hypothesis with lowest validation final_dist; evaluate on test
            val_best_test_d, val_best_test_s, val_pick = [], [], []
            for s in seeds:
                vb = s.get("validation", {}).get(str(H), {}).get(reg, {})
                if vb:
                    pick = min(WRITE_HYPS, key=lambda a: vb[a]["final_dist"])
                else:
                    pick = "frozen_A"
                val_pick.append(pick)
                val_best_test_d.append(s["test"][str(H)][reg][pick]["final_dist"])
                val_best_test_s.append(s["test"][str(H)][reg][pick]["success"])
            # hindsight_regime (post-hoc test best hypothesis per regime)
            mean_d = {a: agg[str(H)][reg][a]["final_dist"]["mean"] for a in WRITE_HYPS}
            best_a = min(WRITE_HYPS, key=lambda a: mean_d[a])
            # hindsight_episode: per episode min final distance across the 3 hypotheses
            he_d, he_s = [], []
            for s in seeds:
                arr = {}
                for a in WRITE_HYPS:
                    idx, vals = _ep_arrays(s, H, reg, a, "final_dist")
                    _, suc = _ep_arrays(s, H, reg, a, "success")
                    arr[a] = (idx, vals, suc)
                idx0 = arr[WRITE_HYPS[0]][0]
                stack_d = np.stack([arr[a][1] for a in WRITE_HYPS])
                stack_s = np.stack([arr[a][2] for a in WRITE_HYPS])
                he_d.append(float(stack_d.min(0).mean()))
                he_s.append(float((stack_d.min(0) < CM.SUCCESS_R).astype(float).mean()))
            oracles[str(H)][reg] = {
                "val_best": {"picks": val_pick, "final_dist": MT.mean_std(val_best_test_d),
                             "success": MT.mean_std(val_best_test_s)},
                "hindsight_regime": {"pick": best_a, "final_dist": agg[str(H)][reg][best_a]["final_dist"],
                                     "success": agg[str(H)][reg][best_a]["success"]},
                "hindsight_episode": {"final_dist": MT.mean_std(he_d), "success": MT.mean_std(he_s)},
            }

    # ----- paired comparisons (pre-declared pairs) ----------------------------
    pairs = [("anchored", "frozen_A"), ("own", "frozen_A"), ("anchored", "naive_B_1pass"), ("own", "naive_B_1pass"),
             ("anchored", "naive_B_12ep"), ("own", "naive_B_12ep"), ("anchored", "own"),
             ("anchored", "adapter_BA"), ("own", "adapter_B"), ("anchored", "joint_oracle"),
             ("adapter_BA", "frozen_A"), ("adapter_B", "frozen_A"), ("true_sim", "frozen_A")]
    paired = {}
    for H in horizons:
        paired[str(H)] = {}
        for reg in regimes:
            paired[str(H)][reg] = {}
            for a, b in pairs:
                key = f"{a} - {b}"
                entry = {}
                for metric in ("final_dist", "success"):
                    la, lb = [], []
                    for s in seeds:
                        _, va = _ep_arrays(s, H, reg, a, metric)
                        _, vb = _ep_arrays(s, H, reg, b, metric)
                        la.append(va)
                        lb.append(vb)
                    entry[metric] = paired_stats(la, lb)
                paired[str(H)][reg][key] = entry

    # ----- optimism-gap summaries ---------------------------------------------
    gap_summary = {}
    for H in horizons:
        gap_summary[str(H)] = {}
        for reg in regimes:
            gap_summary[str(H)][reg] = {}
            for arm in arms:
                e = agg[str(H)][reg][arm]
                if "gap_plan_mean" in e:
                    gap_summary[str(H)][reg][arm] = {k: e[k] for k in ("gap_plan_mean", "gap_closed_mean", "optimistic_frac") if e.get(k)}
                    # gap on failed vs successful episodes (pooled episodes)
                    fail_gaps, succ_gaps = [], []
                    for s in seeds:
                        for ep in s["test"][str(H)][reg][arm]["episodes"]:
                            (succ_gaps if ep["success"] > 0.5 else fail_gaps).append(ep["gap_plan_mean"])
                    gap_summary[str(H)][reg][arm]["gap_failed"] = float(np.mean(fail_gaps)) if fail_gaps else None
                    gap_summary[str(H)][reg][arm]["gap_success"] = float(np.mean(succ_gaps)) if succ_gaps else None
                    gap_summary[str(H)][reg][arm]["n_failed"] = len(fail_gaps)

    report = {
        "project": "Atelier W — The Written Hand",
        "stage": "Pre-10A — pre-registered control audit + optimism-gap diagnosis (puck world)",
        "prereg": "experiments/prereg_control_audit.md",
        "config": {"seeds": [s["seed"] for s in seeds], "pool": seeds[0]["pool"], "n_episodes_per_cell": n_ep,
                   "horizons": horizons, "regimes": regimes, "arms": arms, **cfg},
        "models": {str(s["seed"]): s["models"] for s in seeds},
        "aggregate": agg, "oracles": oracles, "paired": paired, "optimism_gap": gap_summary,
        "per_seed_seconds": {str(s["seed"]): s.get("seconds") for s in seeds},
    }
    (out_dir / "control_audit_report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")

    # ----- summary CSV ---------------------------------------------------------
    with open(out_dir / "control_audit_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["horizon", "regime", "arm", "kind", "final_dist_mean", "final_dist_std",
                    "success_mean", "success_std", "gap_plan_mean", "gap_closed_mean", "optimistic_frac", "n_seeds"])
        for H in horizons:
            for reg in regimes:
                for arm in arms:
                    e = agg[str(H)][reg][arm]
                    w.writerow([H, reg, arm, "arm", f"{e['final_dist']['mean']:.5f}", f"{e['final_dist']['std']:.5f}",
                                f"{e['success']['mean']:.4f}", f"{e['success']['std']:.4f}",
                                "" if e.get("gap_plan_mean") is None else f"{e['gap_plan_mean']['mean']:.5f}",
                                "" if e.get("gap_closed_mean") is None else f"{e['gap_closed_mean']['mean']:.5f}",
                                "" if e.get("optimistic_frac") is None else f"{e['optimistic_frac']['mean']:.4f}",
                                len(seeds)])
                for o in ("val_best", "hindsight_regime", "hindsight_episode"):
                    oo = oracles[str(H)][reg][o]
                    w.writerow([H, reg, o, "oracle", f"{oo['final_dist']['mean']:.5f}", f"{oo['final_dist']['std']:.5f}",
                                f"{oo['success']['mean']:.4f}", f"{oo['success']['std']:.4f}", "", "", "", len(seeds)])

    # ----- printed summary ------------------------------------------------------
    log("\n================ Pre-10A control audit (primary = mean final distance; lower better) ================")
    log(f"seeds {report['config']['seeds']} pool={report['config']['pool']} episodes/cell={n_ep} "
        f"S={cfg['S']} iters={cfg['iters']} topk={cfg['topk']} dHR={horizons}")
    for H in horizons:
        log(f"\n-- H = {H} --   A: mean final dist (success) | B: mean final dist (success)")
        log(f"{'arm':<15}{'A dist':>9}{'A succ':>8}{'B dist':>9}{'B succ':>8}   A gap   B gap  opt%")
        for arm in arms:
            ea = agg[str(H)]["A"][arm]; eb = agg[str(H)]["B"][arm]
            log(f"{arm:<15}{ea['final_dist']['mean']:>9.4f}{ea['success']['mean']:>8.3f}{eb['final_dist']['mean']:>9.4f}"
                f"{eb['success']['mean']:>8.3f}  " +
                ("  —     —    —" if ea.get("gap_plan_mean") is None else
                 f"{ea['gap_plan_mean']['mean']:>6.3f} {eb['gap_plan_mean']['mean']:>6.3f} {eb['optimistic_frac']['mean']*100:>4.0f}%"))
        for reg in regimes:
            log(f"  oracles {reg}: val_best {oracles[str(H)][reg]['val_best']['final_dist']['mean']:.4f} | "
                f"hindsight_regime {oracles[str(H)][reg]['hindsight_regime']['final_dist']['mean']:.4f} "
                f"({oracles[str(H)][reg]['hindsight_regime']['pick']}) | "
                f"hindsight_episode {oracles[str(H)][reg]['hindsight_episode']['final_dist']['mean']:.4f}")
    log("\nSelected paired deltas (mean final distance):")
    for H in horizons:
        for reg in regimes:
            for key in ("anchored - frozen_A", "own - frozen_A", "anchored - naive_B_1pass", "anchored - naive_B_12ep",
                        "anchored - adapter_BA", "own - adapter_B", "anchored - joint_oracle"):
                p = paired[str(H)][reg][key]["final_dist"]
                log(f"  H={H} {reg} {key:<26} Δ={p['delta_mean']:+.4f}  CI_seed [{p['ci_seed'][0]:+.4f},{p['ci_seed'][1]:+.4f}]  "
                    f"CI_ep [{p['ci_episode'][0]:+.4f},{p['ci_episode'][1]:+.4f}]")
    log(f"\nreport: {out_dir / 'control_audit_report.json'}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--regimes", nargs="+", default=["A", "B"])
    ap.add_argument("--horizons", type=int, nargs="+", default=[8, 12])
    ap.add_argument("--pool", default="test", choices=["test", "validation", "probe_legacy", "stream_legacy"])
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--results", default=str(ROOT / "results" / "control_audit"))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    if args.merge:
        merge(args.results, args.out_dir)
        return
    dev = torch.device("cpu")
    torch.set_num_threads(args.threads)
    for sd in args.seeds:
        print(f"[control_audit] seed {sd} pool={args.pool} episodes={args.episodes} threads={args.threads}", flush=True)
        run_seed(sd, dev, args.regimes, args.horizons, args.pool, args.episodes, args.arms, args.results,
                 threads=args.threads)


if __name__ == "__main__":
    main()
