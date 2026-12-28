#!/usr/bin/env python
"""Figure for Atelier W experiment 2 (reads results/written_dynamics_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_dynamics_report.json").read_text())
arms = ["frozen_A", "naive_B_1pass", "naive_B", "written_unkeyed", "written_anchored",
        "written_keyed", "written_kernel_unkeyed", "written_kernel_keyed", "joint_unkeyed", "joint_oracle"]
labels = ["Frozen A\n(no adapt)", "Naive SGD\n1 pass", "Naive SGD\n12 epochs", "Written linear\nunkeyed",
          "Written linear\nanchored", "Written linear\nkeyed", "Written kernel\nunkeyed", "Written kernel\nkeyed",
          "Joint SGD\nunkeyed", "Joint oracle\n(regime key)"]
cols = ["#9a9384", "#ffb454", "#ffb454", "#6ee7ff", "#6ee7ff", "#6ee7ff", "#6ee7ff", "#6ee7ff", "#8ef0aa", "#f2e7cf"]
x = np.arange(len(arms)); w = 0.38
a_m = [r["arms"][a]["frozen_A_A"]["mean"] for a in arms]; a_s = [r["arms"][a]["frozen_A_A"]["std"] for a in arms]
b_m = [r["arms"][a]["frozen_A_B"]["mean"] for a in arms]; b_s = [r["arms"][a]["frozen_A_B"]["std"] for a in arms]
fig, ax = plt.subplots(figsize=(11.5, 4.7), dpi=140, facecolor="#0b0e14")
ax.set_facecolor("#0b0e14")
ax.bar(x - w / 2, a_m, w, yerr=a_s, color="#4fa3c7", label="A-test — old dynamics (retention)", error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax.bar(x + w / 2, b_m, w, yerr=b_s, color="#e08a5a", label="B-test — shifted dynamics (adaptation)", error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.9, color="#cfc7b4")
ax.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax.set_ylabel("next-latent MSE (lower is better)", color="#9a9384", fontsize=8)
ax.set_title("Atelier W · Experiment 2 — written dynamics on a puck world (3 seeds, 32×32)", color="#ece6da", fontsize=10.5, loc="left")
for s in ax.spines.values(): s.set_color("#2a3140")
ax.grid(axis="y", color="#1c2230", lw=0.6); ax.set_axisbelow(True)
leg = ax.legend(fontsize=7.5, frameon=False, labelcolor="#cfc7b4", loc="upper right")
ax.set_ylim(0, max(b_m) * 1.2)
for xi, v in zip(x, b_m):
    ax.text(xi + w / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=5.8, color="#e4ddce")
for xi, v in zip(x, a_m):
    ax.text(xi - w / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=5.8, color="#e4ddce")
fig.tight_layout()
out = ROOT / "results" / "fig_written_dynamics.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
