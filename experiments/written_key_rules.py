#!/usr/bin/env python
"""Atelier W · Experiment 8 — Choosing a model for control: prediction keys, a surprise guard,
and a control-outcome bandit.

Experiment 7 closed the loop on the A→B→C stream with an online key over anchored writes chosen
by one-step prediction error. It gained on B and C but lost on the old regime A (0.74 vs 0.81
frozen) — the surprise key picked a write hypothesis on A whose prediction error was lower than
P_A's but which controlled no better there.

This experiment asks what selection rule should replace one-step surprise, on the same 9-chunk
stream and planner (running-cost CEM, H=8, S=128, 10 iters, top-16, 3 seeds, no labels):

  frozen_A       P_A always (no adaptation)
  key_one_step   EWMA (alpha=0.2) of each hypothesis' 1-step prediction error (neutral init)
  key_h8         EWMA of each hypothesis' 8-step rollout error over the executed actions
                 (horizon-matched prediction; updates only at steps 9..14 of each episode)
  key_guard      P_A by default; switch to the lowest-error write only while P_A's slow EWMA
                 surprise (alpha=0.05) exceeds its Academy-validation envelope
                 (enter > 1.5x A-val mean, exit < 1.1x A-val mean)
  key_bandit     episode-level control-outcome bandit: eps-greedy (0.15) over hypotheses with
                 EWMA (alpha=0.5) of realised probe-space running cost; first 3 arms tried first
  oracle_anchored label key (true regime's hypothesis: A -> P_A, B -> B-write, C -> C-write)
  true_sim       CEM on the true simulator
  random         uniform actions

All hypotheses use the Exp 5/7 anchored writes (P_A, P_A+phi M_B, P_A+phi M_C; fitted on
regime + A residuals, lambda = 3).

Usage:
  ../atelier/.venv/bin/python experiments/written_key_rules.py --seeds 0 1 2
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
import written_dynamics as WD            # noqa: E402
import written_control as WC             # noqa: E402
import written_longhorizon as WL         # noqa: E402
import written_sequence as WS            # noqa: E402
import written_stream_control as SC      # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
ARMS = ["frozen_A", "key_one_step", "key_h8", "key_guard", "key_bandit",
        "oracle_anchored", "true_sim", "random"]
KEYED_ARMS = ["key_one_step", "key_h8", "key_guard", "key_bandit", "oracle_anchored"]
ALPHA = 0.2            # fast one-step EWMA (Exp 5/7 protocol)
GUARD_ALPHA = 0.05     # slow EWMA for the P_A surprise envelope
GUARD_ENTER = 1.5      # enter write mode when eA > GUARD_ENTER * A-val mean error
GUARD_EXIT = 1.1       # exit write mode when eA < GUARD_EXIT * A-val mean error
BANDIT_ALPHA = 0.5
BANDIT_EPS = 0.15
H_ROLLOUT = 8


# --------------------------------------------------------------------------- #
# selection rules
# --------------------------------------------------------------------------- #
class OneStepKey:
    """EWMA of one-step prediction error (Exp 7 key, neutral zero init; ties -> P_A)."""

    def __init__(self, alpha=ALPHA):
        self.s = np.zeros(3)
        self.alpha = alpha

    def choose(self, ep_i=0):
        return int(np.argmin(self.s))

    def observe(self, preds, states, actions, dev):
        t = len(actions) - 1
        if t < 1:
            return
        zpb, zcb = states[t - 1][None].to(dev), states[t][None].to(dev)
        ab = torch.from_numpy(np.asarray(actions[t], np.float32))[None].to(dev)
        znd = states[t + 1].to(dev)
        for j, f in enumerate(preds):
            with torch.no_grad():
                err = float(((f(zpb, zcb, ab)[0] - znd) ** 2).mean().item())
            self.s[j] = (1 - self.alpha) * self.s[j] + self.alpha * err


class H8Key:
    """EWMA of 8-step rollout prediction error along the actions the controller executed."""

    def __init__(self, h=H_ROLLOUT, alpha=ALPHA):
        self.h = h
        self.s = np.zeros(3)
        self.alpha = alpha

    def choose(self, ep_i=0):
        return int(np.argmin(self.s))

    def observe(self, preds, states, actions, dev):
        t = len(actions) - 1
        s0 = t - self.h + 1
        if s0 < 1:
            return
        target = states[t + 1].to(dev)
        for j, f in enumerate(preds):
            with torch.no_grad():
                zp = states[s0 - 1][None].to(dev)
                zc = states[s0][None].to(dev)
                for sidx in range(s0, t + 1):
                    a = torch.from_numpy(np.asarray(actions[sidx], np.float32))[None].to(dev)
                    zn = f(zp, zc, a)
                    zp, zc = zc, zn
                err = float(((zc[0] - target) ** 2).mean().item())
            self.s[j] = (1 - self.alpha) * self.s[j] + self.alpha * err


class GuardKey:
    """P_A unless its slow-EWMA surprise leaves its Academy-validation envelope; then the
    lowest-error write hypothesis."""

    def __init__(self, a_mean, enter=GUARD_ENTER, exit_=GUARD_EXIT,
                 alpha_fast=ALPHA, alpha_slow=GUARD_ALPHA):
        self.a_mean = a_mean
        self.tau_hi = enter * a_mean
        self.tau_lo = exit_ * a_mean
        self.alpha_fast = alpha_fast
        self.alpha_slow = alpha_slow
        self.eA = 0.0
        self.s = np.zeros(3)
        self.in_write = False
        self.n_enter = 0
        self.n_write_steps = 0

    def choose(self, ep_i=0):
        if not self.in_write:
            return 0
        self.n_write_steps += 1
        return 1 + int(np.argmin(self.s[1:]))

    def observe(self, preds, states, actions, dev):
        t = len(actions) - 1
        if t < 1:
            return
        zpb, zcb = states[t - 1][None].to(dev), states[t][None].to(dev)
        ab = torch.from_numpy(np.asarray(actions[t], np.float32))[None].to(dev)
        znd = states[t + 1].to(dev)
        errs = []
        for j, f in enumerate(preds):
            with torch.no_grad():
                errs.append(float(((f(zpb, zcb, ab)[0] - znd) ** 2).mean().item()))
        self.eA = (1 - self.alpha_slow) * self.eA + self.alpha_slow * errs[0]
        for j in range(3):
            self.s[j] = (1 - self.alpha_fast) * self.s[j] + self.alpha_fast * errs[j]
        if not self.in_write and self.eA > self.tau_hi:
            self.in_write = True
            self.n_enter += 1
        elif self.in_write and self.eA < self.tau_lo:
            self.in_write = False


class CostBandit:
    """Episode-level eps-greedy bandit over hypotheses using EWMA realised cost (lower better)."""

    def __init__(self, alpha=BANDIT_ALPHA, eps=BANDIT_EPS, seed=0):
        self.cost = np.zeros(3)
        self.tried = np.zeros(3, bool)
        self.alpha = alpha
        self.eps = eps
        self.rng = np.random.default_rng(500 + seed)
        self.n_explore = 0

    def choose(self, ep_i=0):
        if not self.tried.all():
            return int(np.flatnonzero(~self.tried)[0])
        if self.rng.random() < self.eps:
            self.n_explore += 1
            return int(self.rng.integers(3))
        return int(np.argmin(self.cost))

    def update(self, k, cost):
        if not self.tried[k]:
            self.cost[k] = cost
            self.tried[k] = True
        else:
            self.cost[k] = (1 - self.alpha) * self.cost[k] + self.alpha * cost


# --------------------------------------------------------------------------- #
# runners
# --------------------------------------------------------------------------- #
def run_step_rule(wm, preds, W, dev, episodes, regimes, rule):
    """Closed-loop stream with a per-step key rule (observe() gets the full episode history)."""
    E = wm["E"]
    out = []
    for ep_i, ((s0, goal), reg) in enumerate(zip(episodes, regimes)):
        dyn = SC.DYN[SC.REGIMES[reg]]
        rng = np.random.default_rng(7000 + ep_i)
        s = s0.copy()
        z0 = SC._encode_one(E, s, dev)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        keys = []
        states = [z0]
        actions = []
        for t in range(WC.CTRL_STEPS):
            k = rule.choose(ep_i)
            keys.append(k)
            with torch.no_grad():
                a = WL.cem_plan_cost(preds[k], zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                     S=SC.S_PLAN, iters=SC.ITERS_PLAN, H=SC.H_PLAN, topk=SC.TOPK_PLAN,
                                     cost_mode="run")
            s = WC.step_state(s, a, dyn)
            znew = SC._encode_one(E, s, dev)
            actions.append(a)
            states.append(znew)
            rule.observe(preds, states, actions, dev)
            zp, zc = zc, znew
        d = float(np.linalg.norm(s[:2] - goal))
        out.append({"success": float(d < WC.SUCCESS_R), "dist": d, "keys": "".join(str(k) for k in keys)})
    return out


def run_bandit(wm, preds, W, dev, episodes, regimes, bandit):
    """Closed-loop stream with an episode-level control-outcome bandit."""
    E = wm["E"]
    out = []
    for ep_i, ((s0, goal), reg) in enumerate(zip(episodes, regimes)):
        dyn = SC.DYN[SC.REGIMES[reg]]
        rng = np.random.default_rng(7000 + ep_i)
        k = bandit.choose(ep_i)
        s = s0.copy()
        z0 = SC._encode_one(E, s, dev)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        costs = []
        for t in range(WC.CTRL_STEPS):
            with torch.no_grad():
                a = WL.cem_plan_cost(preds[k], zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                     S=SC.S_PLAN, iters=SC.ITERS_PLAN, H=SC.H_PLAN, topk=SC.TOPK_PLAN,
                                     cost_mode="run")
            s = WC.step_state(s, a, dyn)
            znew = SC._encode_one(E, s, dev)
            with torch.no_grad():
                pos = WC.probe_pos(znew[None].to(dev), W)[0]
                costs.append(float(((pos - gt) ** 2).sum().item()))
            zp, zc = zc, znew
        bandit.update(k, float(np.mean(costs)))
        d = float(np.linalg.norm(s[:2] - goal))
        out.append({"success": float(d < WC.SUCCESS_R), "dist": d, "keys": str(k) * WC.CTRL_STEPS})
    return out


# --------------------------------------------------------------------------- #
# guard calibration from the Academy's own A validation episodes
# --------------------------------------------------------------------------- #
@torch.no_grad()
def a_val_error(E, P_A, seed, dev):
    """Mean one-step P_A error on the Academy validation episodes (A data)."""
    data = WD.simulate(WD.DYN_A, WD.N_VAL, seed * 1000 + 2)
    obs = torch.from_numpy(data["obs"]); acts = data["actions"]
    n, T1 = obs.shape[0], obs.shape[1]
    Z = E(obs.reshape(-1, 1, 32, 32).to(dev)).reshape(n, T1, 32).cpu()
    errs = []
    for ep in range(n):
        zp = Z[ep, 0:T1 - 2].to(dev)
        zc = Z[ep, 1:T1 - 1].to(dev)
        zn = Z[ep, 2:T1].cpu()
        a = torch.from_numpy(acts[ep, 1:T1 - 1]).to(dev)
        pred = P_A(zp, zc, a).cpu()
        errs.append(((pred - zn) ** 2).mean(1).numpy())
    return float(np.concatenate(errs).mean())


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
    MB, lamB = WS.fit_write(E, P_A, "B", True, dev, mu, sd, R, b, seed)
    MC, lamC = WS.fit_write(E, P_A, "C", True, dev, mu, sd, R, b, seed)
    preds = SC.make_preds(P_A, wt_dev, MB, MC, dev)
    a_mean = a_val_error(E, P_A, seed, dev)
    log(f"  [seed {seed}] anchored writes lam B/C = {lamB:g}/{lamC:g}; A-val mean 1-step P_A error = {a_mean:.4f} "
        f"(guard enter > {GUARD_ENTER*a_mean:.4f}, exit < {GUARD_EXIT*a_mean:.4f})")

    n_total = sum(cnt for _, cnt in chunks)
    regimes = []
    for reg, cnt in chunks:
        regimes += [SC.REGIMES.index(reg)] * cnt
    episodes = WL.control_episodes_n(seed, n_total)
    W = WC.make_probe(wm, dev)

    rules = {
        "key_one_step": (OneStepKey(alpha), "step"),
        "key_h8": (H8Key(H_ROLLOUT, alpha), "step"),
        "key_guard": (GuardKey(a_mean), "step"),
        "key_bandit": (CostBandit(BANDIT_ALPHA, BANDIT_EPS, seed), "bandit"),
    }
    res = {}
    for arm in ARMS:
        t1 = time.time()
        if arm == "frozen_A":
            eps = SC.run_fixed(wm, preds[0], W, dev, episodes, regimes)
        elif arm == "true_sim":
            eps = SC.run_true_sim(episodes, regimes)
        elif arm == "random":
            eps = SC.run_random(episodes, regimes)
        elif arm == "oracle_anchored":
            eps = SC.run_keyed(wm, preds, W, dev, episodes, regimes, oracle=True, alpha=alpha)
        else:
            rule, kind = rules[arm]
            eps = run_bandit(wm, preds, W, dev, episodes, regimes, rule) if kind == "bandit" else \
                run_step_rule(wm, preds, W, dev, episodes, regimes, rule)
        summ = SC.summarize_arm(eps, regimes, chunks)
        res[arm] = {"episodes": eps, "summary": summ}
        extra = ""
        if summ["key_acc_step"] is not None:
            extra = f" key_acc={summ['key_acc_step']:.2f} delay_eps={summ['delay_eps']}"
        if isinstance(rules.get(arm, (None,))[0], GuardKey):
            g = rules[arm][0]
            extra += f" guard_enters={g.n_enter} write_steps={g.n_write_steps}"
            res[arm]["guard_stats"] = {"n_enter": g.n_enter, "write_steps": g.n_write_steps}
        if isinstance(rules.get(arm, (None,))[0], CostBandit):
            bd = rules[arm][0]
            extra += f" bandit_explore={bd.n_explore}"
            res[arm]["bandit_stats"] = {"n_explore": bd.n_explore}
        log(f"  [seed {seed}] {arm:<16} success={summ['success']:.3f} dist={summ['dist']:.3f} "
            f"by_regime={ {k: round(v['success'], 3) for k, v in summ['by_regime'].items()} }{extra} "
            f"({time.time()-t1:.1f}s)")
    rec = {"seed": seed, "lams": {"B": lamB, "C": lamC}, "a_val_mean": a_mean, "arms": res,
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
             "by_regime": {}, "by_chunk": [], "recovery_curve": []}
        for rname in SC.REGIMES:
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
    ap.add_argument("--episodes-per-chunk", type=int, default=12)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    dev = torch.device("cpu") if args.device == "cpu" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    chunks = [(r, args.episodes_per_chunk) for _ in range(args.cycles) for r in SC.REGIMES]
    out = Path(args.results); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[written_key_rules] device={dev} seeds={args.seeds} chunks={chunks} alpha={args.alpha} "
          f"guard=({GUARD_ENTER}x,{GUARD_EXIT}x) bandit=(a={BANDIT_ALPHA},eps={BANDIT_EPS},H8={H_ROLLOUT})", flush=True)
    recs = []
    for sd in args.seeds:
        print(f"[written_key_rules] seed {sd}", flush=True)
        recs.append(run_seed(sd, dev, chunks, args.alpha))
        (out / "written_key_rules_partial.json").write_text(
            json.dumps({"per_seed": recs}, indent=2, default=float) + "\n")
    agg = aggregate(recs, chunks)
    rep = {"project": "Atelier W — The Written Hand",
           "stage": "experiment 8 — model selection for control: prediction keys, surprise guard, control-outcome bandit",
           "device": str(dev), "total_seconds": time.time() - t0,
           "config": {"seeds": args.seeds, "chunks": chunks, "episodes": sum(c for _, c in chunks),
                      "episodes_per_chunk": args.episodes_per_chunk, "cycles": args.cycles, "alpha": args.alpha,
                      "guard_alpha": GUARD_ALPHA, "guard_enter": GUARD_ENTER, "guard_exit": GUARD_EXIT,
                      "bandit_alpha": BANDIT_ALPHA, "bandit_eps": BANDIT_EPS, "h_rollout": H_ROLLOUT,
                      "ctrl_steps": WC.CTRL_STEPS, "success_r": WC.SUCCESS_R, "plan_H": SC.H_PLAN,
                      "plan_S": SC.S_PLAN, "plan_iters": SC.ITERS_PLAN, "plan_topk": SC.TOPK_PLAN,
                      "cost": "running stage cost (sum of squared probe-position errors over H)",
                      "dyn_A": WD.DYN_A, "dyn_B": WD.DYN_B, "dyn_C": WS.DYN_C, "arms": ARMS},
           "lams": {str(r["seed"]): r["lams"] for r in recs},
           "a_val_mean": {str(r["seed"]): r["a_val_mean"] for r in recs},
           **agg, "per_seed": recs}
    (out / "written_key_rules_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")

    with open(out / "written_key_rules_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "arm", "key", "mean", "std"])
        for arm in ARMS:
            d = agg["arms"][arm]
            w.writerow(["overall", arm, "success", f"{d['success']['mean']:.4f}", f"{d['success']['std']:.4f}"])
            w.writerow(["overall", arm, "dist", f"{d['dist']['mean']:.4f}", f"{d['dist']['std']:.4f}"])
            for rname in SC.REGIMES:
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

    print("\n================ Atelier W — Experiment 8: Choosing a model for control ================")
    print(f"stream: {chunks}; {WC.CTRL_STEPS} steps/ep; planner H={SC.H_PLAN}, S={SC.S_PLAN}, "
          f"{SC.ITERS_PLAN} iters, top-{SC.TOPK_PLAN}, running cost")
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
    print(f"\nresult: {out / 'written_key_rules_report.json'}")


if __name__ == "__main__":
    main()
