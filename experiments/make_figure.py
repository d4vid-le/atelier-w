#!/usr/bin/env python
"""Figure for Atelier W experiment 1 (reads results/written_hand_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_hand_report.json").read_text())
arms = ["slow_hand_only", "joint_oracle", "when_learned", "mixup_320", "kcenter_80_mixup",
        "written_linear_rank8", "written_linear", "written_kernel", "naive"]
labels = ["Slow Hand only\n(do nothing)", "Joint oracle", "When learned (floor)",
          "Mixup 320\n(0.59 MB, SGD)", "K-center 80\n(0.16 MB, SGD)",
          "Written Hand\nrank-8 (16 KB)", "Written Hand\nfull (263 KB)",
          "Written Hand\nkernel (1.3 MB)", "Naive SGD"]
cols = ["#8ef0aa", "#f2e7cf", "#9a9384", "#ffb454", "#ffb454",
        "#6ee7ff", "#6ee7ff", "#6ee7ff", "#ff6b7a"]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=140, facecolor="#0b0e14")
for ax, key, title in ((axes[0], "old", "Old domains (photo, art, cartoon)"),
                       (axes[1], "all", "All four domains")):
    ax.set_facecolor("#0b0e14")
    x = np.arange(len(arms))
    vals = [r["arms"][a][key]["mean"] for a in arms]
    errs = [r["arms"][a][key]["std"] for a in arms]
    ax.bar(x, vals, yerr=errs, color=cols, width=0.72, error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=6.8, color="#cfc7b4")
    ax.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
    ax.set_title(title, color="#ece6da", fontsize=10, loc="left")
    ax.set_ylim(0.0, max(vals) * 1.18)
    for s in ax.spines.values():
        s.set_color("#2a3140")
    ax.grid(axis="y", color="#1c2230", lw=0.6)
    ax.set_axisbelow(True)
    for xi, v, e in zip(x, vals, errs):
        ax.text(xi, v + e + 0.00025, f"{v:.4f}", ha="center", va="bottom", fontsize=6.2, color="#e4ddce")
fig.suptitle("Atelier W · Experiment 1 — the Written Hand (5 seeds, 64×64 Studio, PACS) — lower is better",
             color="#f2e7cf", fontsize=10.5, x=0.01, ha="left")
fig.text(0.01, 0.01,
         "The Academy hand alone (0.0128 old / 0.0120 all) beats every room-trained closed-form arm and mixup_320; "
         "the oracle is only 0.0006 below it.",
         color="#9a9384", fontsize=7.2)
fig.tight_layout(rect=(0, 0.045, 1, 0.94))
out = ROOT / "results" / "fig_written_hand.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
