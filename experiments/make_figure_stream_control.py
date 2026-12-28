#!/usr/bin/env python
"""Figure for Atelier W experiment 7 (reads results/written_stream_control_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_stream_control_report.json").read_text())
arms = r["arms"]
ps = r["per_seed"]
chunks = r["config"]["chunks"]
n_pos = chunks[0][1]
n_chunks = len(chunks)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.9), dpi=140, facecolor="#0b0e14",
                                    gridspec_kw={"width_ratios": [1.05, 1.0, 1.08]})
for a in (ax1, ax2, ax3):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")


def block_vals(arm, lo, hi):
    """Per-seed mean success over switch-chunks (chunks 1..) at episode positions lo..hi-1."""
    vals = []
    for x in ps:
        eps = x["arms"][arm]["episodes"]
        vv = []
        for ci in range(1, n_chunks):
            for k in range(lo, hi):
                vv.append(eps[ci * n_pos + k]["success"])
        vals.append(float(np.mean(vv)))
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


# ------------------------------------------------------------------ A: recovery
blocks = [("1", 0, 1), ("2", 1, 2), ("3–4", 2, 4), ("5–8", 4, 8), ("9–12", 8, 12)]
rec_arms = [("frozen_A", "#9a9384", "frozen A"),
            ("online_anchored", "#8ef0aa", "online · anchored"),
            ("oracle_anchored", "#f2e7cf", "label oracle · anchored"),
            ("online_own", "#6ee7ff", "online · own"),
            ("oracle_own", "#4fa3c7", "label oracle · own")]
xb = np.arange(len(blocks)); wb = 0.165
for i, (arm, col, lab) in enumerate(rec_arms):
    ms, es = zip(*[block_vals(arm, lo, hi) for _, lo, hi in blocks])
    ax1.bar(xb + (i - 2) * wb, ms, wb, yerr=es, color=col, label=lab,
            error_kw=dict(ecolor="#9a9384", lw=0.8, capsize=1.2))
ax1.set_xticks(xb)
ax1.set_xticklabels([b[0] for b in blocks], color="#cfc7b4", fontsize=7.3)
ax1.set_xlabel("episodes after a regime switch", color="#9a9384", fontsize=8)
ax1.set_ylabel("goal-reaching success", color="#9a9384", fontsize=8)
ax1.set_title("A · Recovery after a switch (8 switches × 3 seeds)", color="#ece6da", fontsize=9.6, loc="left")
ax1.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax1.grid(axis="y", color="#1c2230", lw=0.6); ax1.set_axisbelow(True)
ax1.set_ylim(0, 1.16)
ax1.legend(fontsize=6.1, frameon=False, labelcolor="#cfc7b4", loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.2)

# ------------------------------------------------------------------ B: by regime
show = ["frozen_A", "online_anchored", "oracle_anchored", "online_own", "oracle_own", "true_sim"]
labels = ["Frozen\nA", "Online\nanchored", "Oracle\nanchored", "Online\nown", "Oracle\nown", "True\nsim"]
xb2 = np.arange(len(show)); w = 0.26
for k, (reg, col) in enumerate((("A", "#4fa3c7"), ("B", "#e08a5a"), ("C", "#b48ead"))):
    ms = [arms[arm]["by_regime"][reg]["success"]["mean"] for arm in show]
    es = [arms[arm]["by_regime"][reg]["success"]["std"] for arm in show]
    ax2.bar(xb2 + (k - 1) * w, ms, w, yerr=es, color=col, label=f"regime {reg}",
            error_kw=dict(ecolor="#9a9384", lw=0.9, capsize=1.5))
    for xi, v, e in zip(xb2, ms, es):
        ax2.text(xi + (k - 1) * w, v + e + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2, color="#cfc7b4")
ax2.set_xticks(xb2); ax2.set_xticklabels(labels, fontsize=6.6, color="#cfc7b4")
ax2.set_ylim(0, 1.28)
ax2.set_ylabel("goal-reaching success", color="#9a9384", fontsize=8)
ax2.set_title("B · Success by regime (3 cycles pooled)", color="#ece6da", fontsize=9.6, loc="left")
ax2.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax2.grid(axis="y", color="#1c2230", lw=0.6); ax2.set_axisbelow(True)
ax2.legend(fontsize=6.2, frameon=False, labelcolor="#cfc7b4", loc="upper center", ncol=3, columnspacing=0.8,
           handlelength=1.2, bbox_to_anchor=(0.5, 1.0))

# ------------------------------------------------------------------ C: by chunk
xc = np.arange(n_chunks)
c_arms = [("frozen_A", "#9a9384", "--", "o", 1.3, "frozen A"),
          ("online_anchored", "#8ef0aa", "-", "v", 1.8, "online · anchored"),
          ("oracle_anchored", "#f2e7cf", "--", "x", 1.3, "label oracle · anchored"),
          ("online_own", "#6ee7ff", "-", "^", 1.8, "online · own"),
          ("true_sim", "#ffffff", ":", ".", 1.0, "true sim")]
for arm, col, ls, mk, lw, lab in c_arms:
    ys = [c["success"]["mean"] for c in arms[arm]["by_chunk"]]
    ax3.plot(xc, ys, ls, marker=mk, color=col, lw=lw, ms=4.0, label=lab)
ax3.set_xticks(xc)
ax3.set_xticklabels([f"{i+1}\n{c[0]}" for i, c in enumerate(chunks)], fontsize=6.6, color="#cfc7b4")
ax3.set_ylim(0.62, 1.04)
ax3.set_xlabel("chunk (regime label below)", color="#9a9384", fontsize=8)
ax3.set_ylabel("goal-reaching success", color="#9a9384", fontsize=8)
ax3.set_title("C · Success by chunk along the A→B→C stream (3 seeds)", color="#ece6da", fontsize=9.6, loc="left")
ax3.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax3.grid(True, color="#1c2230", lw=0.5, alpha=0.8)
leg = ax3.legend(fontsize=5.9, frameon=True, labelcolor="#cfc7b4", loc="lower left", ncol=2, columnspacing=0.7,
                 handlelength=1.2, facecolor="#0b0e14", edgecolor="#2a3140", framealpha=0.85)

fig.tight_layout()
out = ROOT / "results" / "fig_written_stream_control.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
