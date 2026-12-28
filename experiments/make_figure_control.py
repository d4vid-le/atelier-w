#!/usr/bin/env python
"""Figure for Atelier W experiment 3 (reads results/written_control_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_control_report.json").read_text())
H = [1, 2, 4, 8, 12, 16]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=140, facecolor="#0b0e14",
                              gridspec_kw={"width_ratios": [1.15, 1.35]})
for a in (ax, ax2):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")

# --- A: rollout MSE on B (log)
styles = {
    "frozen_A": ("#9a9384", "-", "o", "frozen A (no adapt)"),
    "written_quad_keyed": ("#ffb454", "--", "s", "written quad, keyed"),
    "written_tanh_keyed": ("#6ee7ff", "-", "^", "written tanh2048, keyed"),
    "naive_B": ("#e08a5a", "-", "D", "naive SGD 12 ep"),
    "joint_oracle": ("#f2e7cf", "-", "x", "joint oracle (key)"),
}
for arm, (col, ls, mk, lab) in styles.items():
    ys = []
    for h in H:
        v = r["rollouts"]["B"][arm][str(h)]["mean"]
        ys.append(v if (isinstance(v, (int, float)) and np.isfinite(v) and v > 0) else np.nan)
    xs = [h for h, y in zip(H, ys) if np.isfinite(y)]
    yv = [y for y in ys if np.isfinite(y)]
    ax.plot(xs, yv, ls, marker=mk, color=col, lw=1.6, ms=4.5, label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(H); ax.set_xticklabels([str(h) for h in H], color="#cfc7b4")
ax.set_xlabel("open-loop rollout horizon (steps)", color="#9a9384", fontsize=8)
ax.set_ylabel("latent MSE on shifted dynamics B (log)", color="#9a9384", fontsize=8)
ax.set_title("A · written dynamics under its own rollout (B regime, 3 seeds)", color="#ece6da", fontsize=10, loc="left")
ax.tick_params(colors="#9a9384", labelsize=7.5)
ax.grid(True, which="both", color="#1c2230", lw=0.5, alpha=0.8)
ax.legend(fontsize=6.8, frameon=False, labelcolor="#cfc7b4", loc="lower right")
ax.annotate("quad write explodes\n(h8: 7.7e26 → NaN)", xy=(4, 6.42), xytext=(5.6, 30),
            color="#ffb454", fontsize=6.8, arrowprops=dict(arrowstyle="->", color="#ffb454", lw=0.9))
ax.set_ylim(0.012, 200)

# --- B: control success A and B
arms = ["frozen_A", "written_quad_keyed", "written_tanh_keyed", "naive_B_1pass", "naive_B",
        "joint_unkeyed", "joint_oracle", "true_sim", "random"]
labels = ["Frozen A", "Written\nquad", "Written\ntanh", "Naive\n1 pass", "Naive\n12 ep",
          "Joint\nunkeyed", "Joint\noracle", "True sim", "Random"]
x = np.arange(len(arms)); w = 0.38
am = [r["control"]["A"][a]["success_mean"] for a in arms]; ae = [r["control"]["A"][a]["success_std"] for a in arms]
bm = [r["control"]["B"][a]["success_mean"] for a in arms]; be = [r["control"]["B"][a]["success_std"] for a in arms]
ax2.bar(x - w / 2, am, w, yerr=ae, color="#4fa3c7", label="A — old dynamics (retention)", error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax2.bar(x + w / 2, bm, w, yerr=be, color="#e08a5a", label="B — shifted dynamics (adaptation)", error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=6.8, color="#cfc7b4")
ax2.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax2.set_title("B · CEM goal-reaching with each model (14 episodes × 14 steps, success)", color="#ece6da", fontsize=10, loc="left")
ax2.grid(axis="y", color="#1c2230", lw=0.6); ax2.set_axisbelow(True)
ax2.set_ylim(0, 1.18)
ax2.legend(fontsize=7.0, frameon=False, labelcolor="#cfc7b4", loc="upper left")
for xi, v in zip(x, am):
    ax2.text(xi - w / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.9, color="#cfc7b4")
for xi, v in zip(x, bm):
    ax2.text(xi + w / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.9, color="#e4ddce")
fig.tight_layout()
out = ROOT / "results" / "fig_written_control.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
