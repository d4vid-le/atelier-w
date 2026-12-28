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
arms = ["frozen_A", "naive_B_1pass", "naive_B", "written_linear_keyed", "written_tanh512_keyed",
        "written_tanh2048_keyed", "written_quad_unkeyed", "written_quad_keyed", "written_quad_anchored",
        "joint_unkeyed", "joint_oracle"]
labels = ["Frozen A\n(no adapt)", "Naive SGD\n1 pass", "Naive SGD\n12 epochs", "Written linear\nkeyed (9 KB)",
          "Written tanh512\nkeyed (74 KB)", "Written tanh2048\nkeyed (271 KB)", "Written quad\nunkeyed (292 KB)",
          "Written quad\nkeyed (292 KB)", "Written quad\nanchored (A+B)", "Joint SGD\nunkeyed", "Joint oracle\n(key)"]

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=140, facecolor="#0b0e14",
                              gridspec_kw={"width_ratios": [2.4, 1.0]})
for a in (ax, ax2):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")

x = np.arange(len(arms)); w = 0.38
a_m = [r["arms"][a]["frozen_A_A"]["mean"] for a in arms]; a_s = [r["arms"][a]["frozen_A_A"]["std"] for a in arms]
b_m = [r["arms"][a]["frozen_A_B"]["mean"] for a in arms]; b_s = [r["arms"][a]["frozen_A_B"]["std"] for a in arms]
ax.bar(x - w / 2, a_m, w, yerr=a_s, color="#4fa3c7", label="A-test — old dynamics (retention)",
       error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax.bar(x + w / 2, b_m, w, yerr=b_s, color="#e08a5a", label="B-test — shifted dynamics (adaptation)",
       error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=6.4, color="#cfc7b4")
ax.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax.set_ylabel("next-latent MSE (lower is better)", color="#9a9384", fontsize=8)
ax.set_title("A · written dynamics on a puck world (3 seeds, 32×32)", color="#ece6da", fontsize=10, loc="left")
ax.grid(axis="y", color="#1c2230", lw=0.6); ax.set_axisbelow(True)
ax.legend(fontsize=7.0, frameon=False, labelcolor="#cfc7b4", loc="upper right")
ax.set_ylim(0, max(b_m + a_m) * 1.22)
for xi, v in zip(x, b_m):
    ax.text(xi + w / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6, color="#e4ddce")
for xi, v in zip(x, a_m):
    ax.text(xi - w / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6, color="#e4ddce")
ax.axvspan(6.5, 8.5, color="#6ee7ff", alpha=0.06)

# right: online key from surprise
ok = r["online_key"]
names = ["always A\n(frozen)", "always B\n(keyed)", "online key\nfrom surprise", "oracle key"]
vals = [ok["frozen_A_mse"]["mean"], ok["static_B_mse"]["mean"], ok["online_mse"]["mean"], ok["oracle_mse"]["mean"]]
errs = [ok["frozen_A_mse"]["std"], ok["static_B_mse"]["std"], ok["online_mse"]["std"], ok["oracle_mse"]["std"]]
cols = ["#9a9384", "#e08a5a", "#6ee7ff", "#f2e7cf"]
xx = np.arange(len(names))
ax2.bar(xx, vals, 0.62, yerr=errs, color=cols, error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax2.set_xticks(xx); ax2.set_xticklabels(names, fontsize=6.8, color="#cfc7b4")
ax2.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax2.set_title("B · online key from surprise (A→B→A→B stream)", color="#ece6da", fontsize=9.5, loc="left")
ax2.grid(axis="y", color="#1c2230", lw=0.6); ax2.set_axisbelow(True)
ax2.set_ylim(0, max(vals) * 1.25)
for xi, v in zip(xx, vals):
    ax2.text(xi, v + 0.0025, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color="#e4ddce")
ax2.text(0.02, 0.955, f"key accuracy {ok['frac_correct']['mean'] * 100:.1f}%  ·  delays (transitions) {ok['delays_per_seed']}",
         transform=ax2.transAxes, fontsize=6.3, color="#9a9384", va="top")
fig.tight_layout()
out = ROOT / "results" / "fig_written_dynamics.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
