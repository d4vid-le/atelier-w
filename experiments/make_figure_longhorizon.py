#!/usr/bin/env python
"""Figure for Atelier W experiment 6 (reads results/written_longhorizon_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_longhorizon_report.json").read_text())

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.8), dpi=140, facecolor="#0b0e14",
                                    gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
for a in (ax1, ax2, ax3):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")

ARMS = ["frozen_A", "written_tanh_shrunk", "written_anchored", "naive_B", "joint_oracle", "true_sim"]
LABELS = ["Frozen\nA", "Tanh\nγ*", "Anchored\nwrite", "Naive\n12 ep", "Joint\noracle", "True\nsim"]
x = np.arange(len(ARMS)); w = 0.38


def draw_grouped(ax, block, title, annotate=True):
    am = [block["A"][arm]["success_mean"] for arm in ARMS]
    ae = [block["A"][arm]["success_std"] for arm in ARMS]
    bm = [block["B"][arm]["success_mean"] for arm in ARMS]
    be = [block["B"][arm]["success_std"] for arm in ARMS]
    ax.bar(x - w / 2, am, w, yerr=ae, color="#4fa3c7", label="A — old dynamics",
           error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
    ax.bar(x + w / 2, bm, w, yerr=be, color="#e08a5a", label="B — shifted dynamics",
           error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
    ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=6.6, color="#cfc7b4")
    ax.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
    ax.set_title(title, color="#ece6da", fontsize=9.6, loc="left")
    ax.grid(axis="y", color="#1c2230", lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(0, 1.26)
    if annotate:
        for xi, v, e in zip(x, am, ae):
            ax.text(xi - w / 2, v + e + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.7, color="#cfc7b4")
        for xi, v, e in zip(x, bm, be):
            ax.text(xi + w / 2, v + e + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.7, color="#e4ddce")


c = r["control"]["8"]
draw_grouped(ax1, c, f"A · CEM control H = 8, running cost\n(S={r['config']['S']}, {r['config']['iters']} iters, {r['config']['episodes']} eps × 3 seeds)")
ax1.set_ylabel("goal-reaching success (final dist < 0.12)", color="#9a9384", fontsize=8)
ax1.legend(fontsize=6.4, frameon=False, labelcolor="#cfc7b4", loc="upper left", ncol=1)

c = r["control"]["12"]
draw_grouped(ax2, c, "B · CEM control H = 12, running cost\n(same budget; true_sim ceiling 1.00)")
ax2.set_ylim(0, 1.26)

if "terminal_diag_H8" in r:
    term = r["terminal_diag_H8"]
    run = r["control"]["8"]
    tm = [term["B"][arm]["success_mean"] for arm in ARMS]
    te = [term["B"][arm]["success_std"] for arm in ARMS]
    rm = [run["B"][arm]["success_mean"] for arm in ARMS]
    re = [run["B"][arm]["success_std"] for arm in ARMS]
    ax3.bar(x - w / 2, tm, w, yerr=te, color="#a6544e", label="terminal-only cost (Exp 3/4 objective)",
            error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
    ax3.bar(x + w / 2, rm, w, yerr=re, color="#e08a5a", label="running stage cost (Exp 6 objective)",
            error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
    for xi, v, e in zip(x, tm, te):
        ax3.text(xi - w / 2, v + e + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.7, color="#cfc7b4")
    for xi, v, e in zip(x, rm, re):
        ax3.text(xi + w / 2, v + e + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.7, color="#e4ddce")
    ax3.text(0.98, 0.96, "regime B at H = 8; even true_sim\nis capped at 0.74 by terminal cost",
             transform=ax3.transAxes, ha="right", va="top", fontsize=6.2, color="#b9b09d")
    ax3.set_ylim(0, 1.28)
else:
    ax3.axis("off")
ax3.set_xticks(x); ax3.set_xticklabels(LABELS, fontsize=6.6, color="#cfc7b4")
ax3.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax3.set_title("C · Why Exp 4's H = 8 was under-powered: the objective\n(regime B, H = 8, same CEM budget)", color="#ece6da", fontsize=9.6, loc="left")
ax3.grid(axis="y", color="#1c2230", lw=0.6); ax3.set_axisbelow(True)
ax3.legend(fontsize=6.2, frameon=False, labelcolor="#cfc7b4", loc="upper left")

fig.tight_layout()
out = ROOT / "results" / "fig_written_longhorizon.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
