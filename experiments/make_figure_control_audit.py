#!/usr/bin/env python
"""Figure for Pre-10A (reads results/control_audit_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "control_audit_report.json").read_text())
agg = r["aggregate"]

ARMS = ["frozen_A", "own", "anchored", "naive_B_1pass", "naive_B_12ep", "joint_unkeyed",
        "joint_oracle", "adapter_B", "adapter_BA", "true_sim"]
LABELS = ["Frozen\nA", "Own\n(B only)", "Anchored\n(B+A)", "SGD\n1-pass", "SGD\n12 ep",
          "Joint\nunkeyed", "Joint\noracle", "Adapter\nB (Adam)", "Adapter\nBA (Adam)", "True\nsim"]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=140, facecolor="#0b0e14",
                                    gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
for a in (ax1, ax2, ax3):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")

x = np.arange(len(ARMS)); w = 0.38
for ax, H, title in (
        (ax1, "8", "A · Primary endpoint: mean final distance at H = 8\n(5 seeds × 64 fresh test episodes/regime)"),
        (ax2, "12", "B · Mean final distance at H = 12\n(same episodes, same CEM budget)")):
    am = [agg[H]["A"][a]["final_dist"]["mean"] for a in ARMS]
    ae = [agg[H]["A"][a]["final_dist"]["std"] for a in ARMS]
    bm = [agg[H]["B"][a]["final_dist"]["mean"] for a in ARMS]
    be = [agg[H]["B"][a]["final_dist"]["std"] for a in ARMS]
    ax.bar(x - w / 2, am, w, yerr=ae, color="#4fa3c7", label="A — old dynamics",
           error_kw=dict(ecolor="#9a9384", lw=0.8, capsize=1.5))
    ax.bar(x + w / 2, bm, w, yerr=be, color="#e08a5a", label="B — shifted dynamics",
           error_kw=dict(ecolor="#9a9384", lw=0.8, capsize=1.5))
    for xi, v, e in zip(x, am, ae):
        ax.text(xi - w / 2, v + e + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=4.6, color="#cfc7b4")
    for xi, v, e in zip(x, bm, be):
        ax.text(xi + w / 2, v + e + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=4.6, color="#e4ddce")
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=6.0, color="#cfc7b4")
    ax.set_ylim(0, 0.148)
    ax.set_ylabel("mean final true distance to goal (lower is better)", color="#9a9384", fontsize=8)
    ax.set_title(title, color="#ece6da", fontsize=9.2, loc="left")
    ax.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
    ax.grid(axis="y", color="#1c2230", lw=0.6); ax.set_axisbelow(True)
ax1.legend(fontsize=6.4, frameon=False, labelcolor="#cfc7b4", loc="upper left")

# ------------------------------------------------------------------ C: optimism gap (regime B)
g8 = [agg["8"]["B"][a]["gap_plan_mean"]["mean"] for a in ARMS]
g8e = [agg["8"]["B"][a]["gap_plan_mean"]["std"] for a in ARMS]
g12 = [agg["12"]["B"][a]["gap_plan_mean"]["mean"] for a in ARMS]
g12e = [agg["12"]["B"][a]["gap_plan_mean"]["std"] for a in ARMS]
ax3.bar(x - w / 2, g8, w, yerr=g8e, color="#f2c14e", label="H = 8",
        error_kw=dict(ecolor="#9a9384", lw=0.8, capsize=1.5))
ax3.bar(x + w / 2, g12, w, yerr=g12e, color="#d95f5f", label="H = 12",
        error_kw=dict(ecolor="#9a9384", lw=0.8, capsize=1.5))
for xi, v, e in zip(x, g8, g8e):
    ax3.text(xi - w / 2, v + e + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=4.6, color="#cfc7b4")
for xi, v, e in zip(x, g12, g12e):
    ax3.text(xi + w / 2, v + e + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=4.6, color="#e4ddce")
ax3.axhline(0, color="#9a9384", lw=0.8)
ax3.set_xticks(x)
ax3.set_xticklabels(LABELS, fontsize=6.0, color="#cfc7b4")
ax3.set_ylim(0, 0.60)
ax3.set_ylabel("optimism gap on B: realised − predicted plan cost", color="#9a9384", fontsize=8)
ax3.set_title("C · Optimism gap on regime B (higher = more optimistic)", color="#ece6da", fontsize=9.2, loc="left")
ax3.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax3.grid(axis="y", color="#1c2230", lw=0.6); ax3.set_axisbelow(True)
ax3.legend(fontsize=6.4, frameon=False, labelcolor="#cfc7b4", loc="upper right")

fig.tight_layout()
out = ROOT / "results" / "fig_control_audit.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
