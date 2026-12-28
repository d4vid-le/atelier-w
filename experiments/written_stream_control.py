#!/usr/bin/env python
"""Atelier W · Experiment 7 — Closed-loop control under sequential regimes A → B → C
with the online surprise key.

Experiment 5 showed the surprise key tracks sequential regimes in prediction; Experiment 6
showed the anchored write gives the best H = 8 control when the regime is known. This
experiment closes the loop: one stream of CEM-controlled episodes under three dynamics
regimes cycling (A → B → C → A → …), no regime labels.

Three hypotheses per write family:
    0: P_A
    1: P_A + phi(u) M_B
    2: P_A + phi(u) M_C           phi = tanh2048 features of standardized [z_{t-1}, z_t, a_t]
Online key: causal EWMA (alpha = 0.2) of each hypothesis' prediction error on the transitions
the controller itself produces. The chosen hypothesis plans the next action with running-cost
CEM (H = 8, S = 128, 10 iters, top-16; same planner as Experiment 6).

Arms
  frozen_A          P_A always (no adaptation)
  online_anchored   surprise key over anchored writes (B+A / C+A residuals; Exp 5 "anchored")
  oracle_anchored   label key (true regime's hypothesis) with anchored writes
  online_own        surprise key over own-regime writes (Exp 5 "own")
  oracle_own        label key with own writes
  true_sim          CEM on the true simulator (ceiling)
  random            uniform actions

Stream: cycles × (A chunk → B chunk → C chunk); default 12 episodes/chunk × 3 cycles = 108
episodes, 14 control steps each, 3 seeds. Metrics: goal-reaching success (final true distance
< 0.12), mean final distance, per-regime / per-chunk success, key accuracy, and recovery after
each switch (steps to first correct hypothesis, episodes to first majority-correct episode,
success by episode position after the switch).

Usage:
  ../atelier/.venv/bin/python experiments/written_stream_control.py --seeds 0 1 2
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import written_dynamics as WD      # noqa: E402
import written_control as WC       # noqa: E402
import written_longhorizon as WL   # noqa: E402
import written_sequence as WS      # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
DYN = {"A": WD.DYN_A, "B": WD.DYN_B, "C": WS.DYN_C}
REGIMES = "ABC"
ALPHA = 0.2
H_PLAN, S_PLAN, ITERS_PLAN, TOPK_PLAN = 8, 128, 10, 16
N_EP_CHUNK = 12
CYCLES = 3
ARMS = ["frozen_A", "online_anchored", "oracle_anchored", "online_own", "oracle_own", "true_sim", "random"]
KEYED_ARMS = ["online_anchored", "oracle_anchored", "online_own", "oracle_own"]


# --------------------------------------------------------------------------- #
# prediction models per hypothesis
# --------------------------------------------------------------------------- #
def make_preds(P_A, wt_dev, M_B, M_C, dev):
    def make(M):
        M_t = torch.from_numpy(M).to(dev)

        def f(zp, zc, act):
            return P_A(zp, zc, act) + WC.tanh_feats_torch(zp, zc, act, wt_dev, dev) @ M_t

        return f

    return [lambda zp, zc, act: P_A(zp, zc, act), make(M_B), make(M_C)]


def _encode_one(E, s, dev):
    with torch.no_grad():
        return E(torch.from_numpy(WC.render_one(s)).view(1, 1, 32, 32).to(dev)).squeeze(0).cpu()


# --------------------------------------------------------------------------- #
# control policies
# --------------------------------------------------------------------------- #
def run_keyed(wm, preds, W, dev, episodes, regimes, oracle=False, alpha=ALPHA):
    """Closed-loop stream with a key over `preds` (online EWMA surprise, or label oracle)."""
    E = wm["E"]
    score = np.array([0.0, 1e6, 1e6], np.float64)          # start in A (Exp 5 convention)
    out = []
    for ep_i, ((s0, goal), reg) in enumerate(zip(episodes, regimes)):
        dyn = DYN[REGIMES[reg]]
        rng = np.random.default_rng(7000 + ep_i)           # same noise stream for every arm
        s = s0.copy()
        z0 = _encode_one(E, s, dev)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        keys = []
        for t in range(WC.CTRL_STEPS):
            k = reg if oracle else int(np.argmin(score))
            keys.append(k)
            with torch.no_grad():
                a = WL.cem_plan_cost(preds[k], zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                     S=S_PLAN, iters=ITERS_PLAN, H=H_PLAN, topk=TOPK_PLAN, cost_mode="run")
            s = WC.step_state(s, a, dyn)
            znew = _encode_one(E, s, dev)
            if t >= 1 and not oracle:
                # transition (z_{t-1}, z_t, a_t) -> z_{t+1}: score every hypothesis, then update EWMA
                with torch.no_grad():
                    zpb, zcb = zp[None].to(dev), zc[None].to(dev)
                    actb = torch.from_numpy(np.asarray(a, np.float32))[None].to(dev)
                    znd = znew.to(dev)
                    for j, f in enumerate(preds):
                        err = float(((f(zpb, zcb, actb)[0] - znd) ** 2).mean().item())
                        score[j] = (1 - alpha) * score[j] + alpha * err
            zp, zc = zc, znew
        d = float(np.linalg.norm(s[:2] - goal))
        out.append({"success": float(d < WC.SUCCESS_R), "dist": d, "keys": "".join(str(k) for k in keys)})
    return out


def run_fixed(wm, pred_fn, W, dev, episodes, regimes):
    """Single model always (frozen_A)."""
    E = wm["E"]
    out = []
    for ep_i, ((s0, goal), reg) in enumerate(zip(episodes, regimes)):
        dyn = DYN[REGIMES[reg]]
        rng = np.random.default_rng(7000 + ep_i)
        s = s0.copy()
        z0 = _encode_one(E, s, dev)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        for t in range(WC.CTRL_STEPS):
            with torch.no_grad():
                a = WL.cem_plan_cost(pred_fn, zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                     S=S_PLAN, iters=ITERS_PLAN, H=H_PLAN, topk=TOPK_PLAN, cost_mode="run")
            s = WC.step_state(s, a, dyn)
            znew = _encode_one(E, s, dev)
            zp, zc = zc, znew
        d = float(np.linalg.norm(s[:2] - goal))
        out.append({"success": float(d < WC.SUCCESS_R), "dist": d, "keys": ""})
    return out


def run_true_sim(episodes, regimes):
    out = []
    for ep_i, ((s0, goal), reg) in enumerate(zip(episodes, regimes)):
        dyn = DYN[REGIMES[reg]]
        rng = np.random.default_rng(7000 + ep_i)
        s = s0.copy()
        for _ in range(WC.CTRL_STEPS):
            a = WL.cem_true_cost(s, goal, dyn, rng, S=S_PLAN, iters=ITERS_PLAN, H=H_PLAN, topk=TOPK_PLAN,
                                 cost_mode="run")
            s = WC.step_state(s, a, dyn)
        d = float(np.linalg.norm(s[:2] - goal))
        out.append({"success": float(d < WC.SUCCESS_R), "dist": d, "keys": ""})
    return out


def run_random(episodes, regimes):
    out = []
    for ep_i, ((s0, goal), reg) in enumerate(zip(episodes, regimes)):
        dyn = DYN[REGIMES[reg]]
        rng = np.random.default_rng(9000 + ep_i)
        s = s0.copy()
        for _ in range(WC.CTRL_STEPS):
            s = WC.step_state(s, rng.uniform(-1, 1, 2).astype(np.float32), dyn)
        d = float(np.linalg.norm(s[:2] - goal))
        out.append({"success": float(d < WC.SUCCESS_R), "dist": d, "keys": ""})
    return out


# --------------------------------------------------------------------------- #
# per-seed summary
# --------------------------------------------------------------------------- #
def summarize_arm(episodes, regimes, chunks):
    regs = np.array(regimes, int)
    n = len(episodes)
    succ = np.array([e["success"] for e in episodes], float)
    dist = np.array([e["dist"] for e in episodes], float)
    n_chunk = chunks[0][1]
    chunk_idx = np.concatenate([[ci] * cnt for ci, (_, cnt) in enumerate(chunks)])
    n_chunks = len(chunks)

    by_regime = {}
    for i, r in enumerate(REGIMES):
        m = regs == i
        by_regime[r] = {"success": float(succ[m].mean()), "dist": float(dist[m].mean())}
    rec = {"success": float(succ.mean()), "dist": float(dist.mean()),
           "by_regime": by_regime,
           "by_chunk": [float(succ[chunk_idx == ci].mean()) for ci in range(n_chunks)]}

    # success by episode position after a switch (chunks 1 .. n_chunks-1)
    pos_succ = [[] for _ in range(n_chunk)]
    for ci in range(1, n_chunks):
        idx = np.flatnonzero(chunk_idx == ci)
        for k in range(n_chunk):
            pos_succ[k].append(float(succ[idx[k]]))
    rec["recovery_curve"] = [float(np.mean(x)) if x else None for x in pos_succ]

    has_keys = all(len(e["keys"]) == WC.CTRL_STEPS for e in episodes)
    if has_keys:
        keys = np.array([[int(ch) for ch in e["keys"]] for e in episodes], int)      # (n, steps)
        steps = keys.shape[1]
        rec["key_acc_step"] = float((keys == regs[:, None]).mean())
        majority = np.array([np.bincount(keys[i], minlength=3).argmax() for i in range(n)])
        rec["key_acc_episode"] = float((majority == regs).mean())
        delay_steps, delay_eps = [], []
        for ci in range(1, n_chunks):
            idx = np.flatnonzero(chunk_idx == ci)
            lab = int(regs[idx[0]])
            hits = np.argwhere(keys[idx] == lab)
            delay_steps.append(int(hits[0][0] * steps + hits[0][1]) if len(hits) else int(n_chunk * steps))
            mm = np.flatnonzero(majority[idx] == lab)
            delay_eps.append(int(mm[0]) if len(mm) else int(n_chunk))
        rec["delay_steps"] = delay_steps
        rec["delay_eps"] = delay_eps
        rec["majority_keys_by_chunk"] = ["".join(str(x) for x in majority[chunk_idx == ci]) for ci in range(n_chunks)]
    else:
        rec["key_acc_step"] = None
        rec["key_acc_episode"] = None
    return rec


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed, dev, chunks, alpha, log=print):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    wm = WC.build_models(seed, dev, log)
    wm["seed"] = seed
    E, P_A = wm["E"], wm["P_A"]
    wt = wm["wtanh"]
    wt_dev = WL.device_w(wt, dev)
    mu = wt["mu_u"].numpy().astype(np.float32)
    sd = wt["sd_u"].numpy().astype(np.float32)
    R = wt["R"].numpy().astype(np.float32)
    b = wt["b"].numpy().astype(np.float32)

    writes = {}
    for name, dom, anch in (("own_B", "B", False), ("own_C", "C", False),
                            ("anch_B", "B", True), ("anch_C", "C", True)):
        M, lam = WS.fit_write(E, P_A, dom, anch, dev, mu, sd, R, b, seed)
        writes[name] = (M, lam)
    log(f"  [seed {seed}] writes: own B/C lam={writes['own_B'][1]:g}/{writes['own_C'][1]:g}  "
        f"anchored B/C lam={writes['anch_B'][1]:g}/{writes['anch_C'][1]:g}")

    preds = {
        "anchored": make_preds(P_A, wt_dev, writes["anch_B"][0], writes["anch_C"][0], dev),
        "own": make_preds(P_A, wt_dev, writes["own_B"][0], writes["own_C"][0], dev),
    }
    n_total = sum(cnt for _, cnt in chunks)
    regimes = []
    for reg, cnt in chunks:
        regimes += [REGIMES.index(reg)] * cnt
    episodes = WL.control_episodes_n(seed, n_total)
    W = WC.make_probe(wm, dev)

    res = {}
    for arm in ARMS:
        t1 = time.time()
        if arm == "frozen_A":
            eps = run_fixed(wm, preds["anchored"][0], W, dev, episodes, regimes)
        elif arm == "true_sim":
            eps = run_true_sim(episodes, regimes)
        elif arm == "random":
            eps = run_random(episodes, regimes)
        else:
            family, mode = arm.split("_", 1)
            eps = run_keyed(wm, preds[mode], W, dev, episodes, regimes, oracle=(family == "oracle"), alpha=alpha)
        summ = summarize_arm(eps, regimes, chunks)
        res[arm] = {"episodes": eps, "summary": summ}
        extra = ""
        if summ["key_acc_step"] is not None:
            extra = (f" key_acc={summ['key_acc_step']:.2f} delay_eps={summ['delay_eps']}"
                     f" delay_steps={summ['delay_steps']}")
        log(f"  [seed {seed}] {arm:<16} success={summ['success']:.3f} dist={summ['dist']:.3f} "
            f"by_regime={ {k: round(v['success'], 3) for k, v in summ['by_regime'].items()} }{extra} "
            f"({time.time()-t1:.1f}s)")
    rec = {"seed": seed, "lams": {k: v[1] for k, v in writes.items()}, "arms": res,
           "seconds": time.time() - t0}
    log(f"  [seed {seed}] total {time.time() - t0:.1f}s")
    return rec


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def _ms(vals):
    return {"mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}


def aggregate(records, chunks):
    arms = {}
    n_chunks = len(chunks)
    n_chunk = chunks[0][1]
    for arm in ARMS:
        sums = [r["arms"][arm]["summary"] for r in records]
        d = {"success": _ms([s["success"] for s in sums]),
             "dist": _ms([s["dist"] for s in sums]),
             "by_regime": {}, "by_chunk": [],
             "recovery_curve": []}
        for rname in REGIMES:
            d["by_regime"][rname] = {
                "success": _ms([s["by_regime"][rname]["success"] for s in sums]),
                "dist": _ms([s["by_regime"][rname]["dist"] for s in sums])}
        for ci in range(n_chunks):
            d["by_chunk"].append({"regime": chunks[ci][0],
                                  "success": _ms([s["by_chunk"][ci] for s in sums])})
        for k in range(n_chunk):
            d["recovery_curve"].append(_ms([s["recovery_curve"][k] for s in sums]))
        if sums[0]["key_acc_step"] is not None:
            d["key_acc_step"] = _ms([s["key_acc_step"] for s in sums])
            d["key_acc_episode"] = _ms([s["key_acc_episode"] for s in sums])
            d["delay_steps_per_seed"] = [s["delay_steps"] for s in sums]
            d["delay_eps_per_seed"] = [s["delay_eps"] for s in sums]
            d["delay_steps_mean"] = float(np.mean([np.mean(s["delay_steps"]) for s in sums]))
            d["delay_eps_mean"] = float(np.mean([np.mean(s["delay_eps"]) for s in sums]))
            d["majority_keys_by_chunk_per_seed"] = [s["majority_keys_by_chunk"] for s in sums]
        arms[arm] = d
    return {"arms": arms}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes-per-chunk", type=int, default=N_EP_CHUNK)
    ap.add_argument("--cycles", type=int, default=CYCLES)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    dev = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    chunks = [(r, args.episodes_per_chunk) for _ in range(args.cycles) for r in REGIMES]
    out = Path(args.results); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[written_stream_control] device={dev} seeds={args.seeds} chunks={chunks} alpha={args.alpha} "
          f"planner=H{H_PLAN}/S{S_PLAN}/it{ITERS_PLAN}/top{TOPK_PLAN}/running-cost", flush=True)
    recs = []
    for sd in args.seeds:
        print(f"[written_stream_control] seed {sd}", flush=True)
        recs.append(run_seed(sd, dev, chunks, args.alpha))
        (out / "written_stream_control_partial.json").write_text(
            json.dumps({"per_seed": recs}, indent=2, default=float) + "\n")
    agg = aggregate(recs, chunks)
    rep = {"project": "Atelier W — The Written Hand",
           "stage": "experiment 7 — closed-loop control under sequential regimes A→B→C with the online surprise key",
           "device": str(dev), "total_seconds": time.time() - t0,
           "config": {"seeds": args.seeds, "chunks": chunks, "episodes": sum(c for _, c in chunks),
                      "episodes_per_chunk": args.episodes_per_chunk, "cycles": args.cycles, "alpha": args.alpha,
                      "ctrl_steps": WC.CTRL_STEPS, "success_r": WC.SUCCESS_R, "plan_H": H_PLAN,
                      "plan_S": S_PLAN, "plan_iters": ITERS_PLAN, "plan_topk": TOPK_PLAN,
                      "cost": "running stage cost (sum of squared probe-position errors over H)",
                      "dyn_A": WD.DYN_A, "dyn_B": WD.DYN_B, "dyn_C": WS.DYN_C,
                      "arms": ARMS},
           "lams": {str(r["seed"]): r["lams"] for r in recs},
           **agg, "per_seed": recs}
    (out / "written_stream_control_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")

    with open(out / "written_stream_control_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "arm", "key", "mean", "std"])
        for arm in ARMS:
            d = agg["arms"][arm]
            w.writerow(["overall", arm, "success", f"{d['success']['mean']:.4f}", f"{d['success']['std']:.4f}"])
            w.writerow(["overall", arm, "dist", f"{d['dist']['mean']:.4f}", f"{d['dist']['std']:.4f}"])
            for rname in REGIMES:
                rr = d["by_regime"][rname]
                w.writerow(["regime", arm, f"{rname}_success", f"{rr['success']['mean']:.4f}", f"{rr['success']['std']:.4f}"])
                w.writerow(["regime", arm, f"{rname}_dist", f"{rr['dist']['mean']:.4f}", f"{rr['dist']['std']:.4f}"])
            for ci, cc in enumerate(d["by_chunk"]):
                w.writerow(["chunk", arm, f"c{ci}_{cc['regime']}", f"{cc['success']['mean']:.4f}", f"{cc['success']['std']:.4f}"])
            for k, pos in enumerate(d["recovery_curve"]):
                w.writerow(["recovery", arm, f"pos{k+1:02d}_success", f"{pos['mean']:.4f}", f"{pos['std']:.4f}"])
            if "key_acc_step" in d:
                w.writerow(["keyed", arm, "key_acc_step", f"{d['key_acc_step']['mean']:.4f}", f"{d['key_acc_step']['std']:.4f}"])
                w.writerow(["keyed", arm, "key_acc_episode", f"{d['key_acc_episode']['mean']:.4f}", f"{d['key_acc_episode']['std']:.4f}"])
                w.writerow(["keyed", arm, "delay_steps_mean", f"{d['delay_steps_mean']:.2f}", ""])
                w.writerow(["keyed", arm, "delay_eps_mean", f"{d['delay_eps_mean']:.2f}", ""])

    print("\n================ Atelier W — Experiment 7: Control under sequential regimes A→B→C ================")
    print(f"stream: {chunks}; {WC.CTRL_STEPS} steps/ep; planner H={H_PLAN}, S={S_PLAN}, {ITERS_PLAN} iters, top-{TOPK_PLAN}, running cost")
    print(f"\n{'arm':<18}{'overall':>12}{'A':>8}{'B':>8}{'C':>8}{'dist':>8}{'key_acc':>9}  recovery after switch (episodes 1..{args.episodes_per_chunk})")
    for arm in ARMS:
        d = agg["arms"][arm]
        ka = f"{d['key_acc_step']['mean']:.2f}" if "key_acc_step" in d else "—"
        rc = " ".join(f"{p['mean']:.2f}" for p in d["recovery_curve"])
        print(f"{arm:<18}{d['success']['mean']:.3f}±{d['success']['std']:.2f}  "
              f"{d['by_regime']['A']['success']['mean']:.2f}    {d['by_regime']['B']['success']['mean']:.2f}    "
              f"{d['by_regime']['C']['success']['mean']:.2f}    {d['dist']['mean']:.3f}   {ka:>5}   {rc}")
    print("\nkey delays (after the 8 switches; per seed):")
    for arm in KEYED_ARMS:
        d = agg["arms"][arm]
        print(f"  {arm:<16} steps_to_first_correct mean {d['delay_steps_mean']:.1f}  per-seed {d['delay_steps_per_seed']}")
        print(f"  {'':<16} episodes_to_majority_correct mean {d['delay_eps_mean']:.2f}  per-seed {d['delay_eps_per_seed']}")
    print(f"\nresult: {out / 'written_stream_control_report.json'}")


if __name__ == "__main__":
    main()
