#!/usr/bin/env python
"""Figure for Atelier W experiment 9 (reads results/written_ensemble_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_ensemble_report.json").read_text())
diag = r["diagnostics"]
ctrl = r["control"]["12"]
cfg = r["config"]
betas = cfg["betas"]
ens_arms = [f"ens_b{str(b).replace('.', 'p')}" for b in betas]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.9), dpi=140, facecolor="#0b0e14",
                                    gridspec_kw={"width_ratios": [1.0, 1.0, 1.22]})
for a in (ax1, ax2, ax3):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")

H = ["1", "4", "8", "12", "16"]
styles = {
    "frozen_A": ("#9a9384", "--", "o", "frozen A"),
    "written_single": ("#ffb454", "-", "s", "single write"),
    "ens_mean": ("#8ef0aa", "-", "v", "ensemble mean (K=3)"),
    "joint_oracle": ("#f2e7cf", "-.", "x", "joint oracle"),
}
for ax, reg, title in ((ax1, "A", "A · rollout MSE on old dynamics A (test)"),
                       (ax2, "B", "B · rollout MSE on shifted dynamics B (test)")):
    for name, (col, ls, mk, lab) in styles.items():
        ys = [diag[reg][name][h] for h in H]
        ax.plot(H, ys, ls, marker=mk, color=col, lw=1.6, ms=4.6, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(H)
    ax.set_xlabel("open-loop rollout horizon (steps)", color="#9a9384", fontsize=8)
    if reg == "A":
        ax.set_ylabel("latent MSE (log)", color="#9a9384", fontsize=8)
    ax.set_title(title, color="#ece6da", fontsize=9.6, loc="left")
    ax.tick_params(colors="#9a9384", labelsize=7.5)
    ax.grid(True, which="both", color="#1c2230", lw=0.5, alpha=0.8)
    if reg == "B":
        ax.legend(fontsize=6.2, frameon=False, labelcolor="#cfc7b4", loc="upper left")

# ------------------------------------------------------------------ C: control H=12
arms = ["frozen_A", "written_single"] + ens_arms + ["joint_oracle", "true_sim"]
labels = ["Frozen\nA", "Single\nwrite"] + [f"Ensemble\nβ = {b:g}" for b in betas] + ["Joint\noracle", "True\nsim"]
x = np.arange(len(arms)); w = 0.38
am = [ctrl["A"][a]["success_mean"] for a in arms]
ae = [ctrl["A"][a]["success_std"] for a in arms]
bm = [ctrl["B"][a]["success_mean"] for a in arms]
be = [ctrl["B"][a]["success_std"] for a in arms]
ax3.bar(x - w / 2, am, w, yerr=ae, color="#4fa3c7", label="A — old dynamics", error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax3.bar(x + w / 2, bm, w, yerr=be, color="#e08a5a", label="B — shifted dynamics", error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
for xi, v, e in zip(x, am, ae):
    ax3.text(xi - w / 2, v + e + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color="#cfc7b4")
for xi, v, e in zip(x, bm, be):
    ax3.text(xi + w / 2, v + e + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color="#e4ddce")
ax3.set_xticks(x); ax3.set_xticklabels(labels, fontsize=6.6, color="#cfc7b4")
ax3.set_ylim(0, 1.26)
ax3.set_ylabel("goal-reaching success", color="#9a9384", fontsize=8)
ax3.set_title("C · CEM goal-reaching at H = 12, running cost (30 eps/regime × 3 seeds)", color="#ece6da", fontsize=9.6, loc="left")
ax3.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax3.grid(axis="y", color="#1c2230", lw=0.6); ax3.set_axisbelow(True)
ax3.legend(fontsize=6.4, frameon=False, labelcolor="#cfc7b4", loc="upper left")

fig.tight_layout()
out = ROOT / "results" / "fig_written_ensemble.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
