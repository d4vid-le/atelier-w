#!/usr/bin/env python
"""Figure for Atelier W experiment 8 (reads results/written_key_rules_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_key_rules_report.json").read_text())
arms = r["arms"]
chunks = r["config"]["chunks"]
n_chunks = len(chunks)

STYLE = {
    "frozen_A": ("#9a9384", "frozen A"),
    "key_one_step": ("#6ee7ff", "1-step key"),
    "key_h8": ("#8ef0aa", "8-step key"),
    "key_guard": ("#ffb454", "guard key"),
    "key_bandit": ("#d98fb0", "bandit key"),
    "oracle_anchored": ("#f2e7cf", "label oracle"),
    "true_sim": ("#ffffff", "true sim"),
    "random": ("#555b66", "random"),
}

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.9), dpi=140, facecolor="#0b0e14",
                                    gridspec_kw={"width_ratios": [1.0, 1.06, 1.1]})
for a in (ax1, ax2, ax3):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")

# ------------------------------------------------------------------ A: overall
order = ["frozen_A", "key_one_step", "key_h8", "key_guard", "key_bandit", "oracle_anchored", "true_sim", "random"]
x = np.arange(len(order))
ms = [arms[a]["success"]["mean"] for a in order]
es = [arms[a]["success"]["std"] for a in order]
cols = [STYLE[a][0] for a in order]
ax1.bar(x, ms, 0.68, yerr=es, color=cols, error_kw=dict(ecolor="#9a9384", lw=0.9, capsize=2))
for xi, v, e in zip(x, ms, es):
    ax1.text(xi, v + e + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0, color="#e4ddce")
ax1.set_xticks(x); ax1.set_xticklabels([STYLE[a][1] for a in order], rotation=28, ha="right", fontsize=6.8, color="#cfc7b4")
ax1.set_ylim(0, 1.22)
ax1.set_ylabel("goal-reaching success (stream pooled)", color="#9a9384", fontsize=8)
ax1.set_title("A · Overall success along the A→B→C stream (3 seeds)", color="#ece6da", fontsize=9.6, loc="left")
ax1.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax1.grid(axis="y", color="#1c2230", lw=0.6); ax1.set_axisbelow(True)

# ------------------------------------------------------------------ B: by regime
show = ["frozen_A", "key_one_step", "key_h8", "key_guard", "key_bandit", "oracle_anchored"]
labels = ["Frozen\nA", "1-step\nkey", "8-step\nkey", "Guard\nkey", "Bandit\nkey", "Label\noracle"]
xb = np.arange(len(show)); w = 0.26
for k, (reg, col) in enumerate((("A", "#4fa3c7"), ("B", "#e08a5a"), ("C", "#b48ead"))):
    rm = [arms[a]["by_regime"][reg]["success"]["mean"] for a in show]
    re = [arms[a]["by_regime"][reg]["success"]["std"] for a in show]
    ax2.bar(xb + (k - 1) * w, rm, w, yerr=re, color=col, label=f"regime {reg}",
            error_kw=dict(ecolor="#9a9384", lw=0.9, capsize=1.5))
    for xi, v, e in zip(xb, rm, re):
        ax2.text(xi + (k - 1) * w, v + e + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.1, color="#cfc7b4")
ax2.set_xticks(xb); ax2.set_xticklabels(labels, fontsize=6.7, color="#cfc7b4")
ax2.set_ylim(0, 1.30)
ax2.set_ylabel("goal-reaching success", color="#9a9384", fontsize=8)
ax2.set_title("B · Success by regime (true_sim = 1.00 everywhere)", color="#ece6da", fontsize=9.6, loc="left")
ax2.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax2.grid(axis="y", color="#1c2230", lw=0.6); ax2.set_axisbelow(True)
ax2.legend(fontsize=6.2, frameon=False, labelcolor="#cfc7b4", loc="upper center", ncol=3, columnspacing=0.8,
           handlelength=1.2, bbox_to_anchor=(0.5, 1.0))

# ------------------------------------------------------------------ C: by chunk
xc = np.arange(n_chunks)
c_order = ["frozen_A", "key_one_step", "key_h8", "key_guard", "key_bandit", "oracle_anchored"]
markers = {"frozen_A": "o", "key_one_step": "v", "key_h8": "D", "key_guard": "s", "key_bandit": "^",
           "oracle_anchored": "x"}
styles = {"frozen_A": "--", "key_one_step": "-", "key_h8": "-", "key_guard": "-", "key_bandit": "-",
          "oracle_anchored": "--"}
for arm in c_order:
    col, lab = STYLE[arm]
    ys = [c["success"]["mean"] for c in arms[arm]["by_chunk"]]
    ax3.plot(xc, ys, styles[arm], marker=markers[arm], color=col, lw=1.7 if arm.startswith("key_") else 1.3,
             ms=4.0, label=lab)
ax3.set_xticks(xc)
ax3.set_xticklabels([f"{i+1}\n{c[0]}" for i, c in enumerate(chunks)], fontsize=6.6, color="#cfc7b4")
ax3.set_ylim(0.55, 1.05)
ax3.set_xlabel("chunk (regime label below)", color="#9a9384", fontsize=8)
ax3.set_ylabel("goal-reaching success", color="#9a9384", fontsize=8)
ax3.set_title("C · Success by chunk along the stream (3 seeds)", color="#ece6da", fontsize=9.6, loc="left")
ax3.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax3.grid(True, color="#1c2230", lw=0.5, alpha=0.8)
ax3.legend(fontsize=5.9, frameon=True, labelcolor="#cfc7b4", loc="lower left", ncol=2, columnspacing=0.7,
           handlelength=1.2, facecolor="#0b0e14", edgecolor="#2a3140", framealpha=0.85)

fig.tight_layout()
out = ROOT / "results" / "fig_written_key_rules.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
