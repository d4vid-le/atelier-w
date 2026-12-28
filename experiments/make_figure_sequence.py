#!/usr/bin/env python
"""Figure for Atelier W experiment 5 (reads results/written_sequence_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_sequence_report.json").read_text())
ps = r["per_seed"]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=140, facecolor="#0b0e14",
                              gridspec_kw={"width_ratios": [1.55, 1.0]})
for a in (ax, ax2):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")

# ---- A: stream MSE by policy -------------------------------------------------
def vals(mode, key):
    return np.array([x[mode][key] for x in ps], float)

pol = [("frozen A\n(no key)", np.array([x["own"]["frozen_mse"] for x in ps]), "#9a9384"),
       ("own\nstatic B", vals("own", "static_B_mse"), "#7c6f5a"),
       ("own\nstatic C", vals("own", "static_C_mse"), "#7c6f5a"),
       ("own\noracle", vals("own", "oracle_mse"), "#e08a5a"),
       ("own\nonline key", vals("own", "online_mse"), "#6ee7ff"),
       ("anchored\nstatic B", vals("anchored", "static_B_mse"), "#7c6f5a"),
       ("anchored\nstatic C", vals("anchored", "static_C_mse"), "#7c6f5a"),
       ("anchored\noracle", vals("anchored", "oracle_mse"), "#e08a5a"),
       ("anchored\nonline key", vals("anchored", "online_mse"), "#8ef0aa")]
x = np.arange(len(pol))
m = [v.mean() for _, v, _ in pol]; sd = [v.std(ddof=1) for _, v, _ in pol]; cols = [c for _, _, c in pol]
ax.bar(x, m, 0.68, yerr=sd, color=cols, error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
ax.set_xticks(x); ax.set_xticklabels([lab for lab, _, _ in pol], fontsize=6.3, color="#cfc7b4")
ax.set_ylabel("mean next-latent MSE over the stream (lower is better)", color="#9a9384", fontsize=8)
ax.set_title("A · A→B→C→A→B→C→A→B→C stream (9 chunks, 4,140 transitions, 3 seeds)", color="#ece6da", fontsize=10, loc="left")
ax.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax.grid(axis="y", color="#1c2230", lw=0.6); ax.set_axisbelow(True); ax.set_ylim(0, max(m) * 1.18)
for xi, v in enumerate(m):
    ax.text(xi, v + sd[xi] + 0.001, f"{v:.4f}", ha="center", va="bottom", fontsize=5.8, color="#e4ddce")
ax.axvline(4.5, color="#2a3140", lw=1, ls=":")

# ---- B: per-regime online MSE ----------------------------------------------
regs = ["A", "B", "C"]
xb = np.arange(3); w = 0.26
fr = [r["frozen_regime_mse"][k] for k in regs]
ow = [r["own"][f"regime_online_{k}"] for k in regs]
an = [r["anchored"][f"regime_online_{k}"] for k in regs]
ax2.bar(xb - w, fr, w, color="#9a9384", label="frozen A (no write)")
ax2.bar(xb, ow, w, color="#6ee7ff", label="own writes · online key")
ax2.bar(xb + w, an, w, color="#8ef0aa", label="anchored writes · online key")
ax2.set_xticks(xb); ax2.set_xticklabels(["A (old)", "B (exp 2–4)", "C (new)"], fontsize=7.5, color="#cfc7b4")
ax2.set_ylabel("per-regime stream MSE", color="#9a9384", fontsize=8)
ax2.set_title("B · per-regime error under online key", color="#ece6da", fontsize=9.8, loc="left")
ax2.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
ax2.grid(axis="y", color="#1c2230", lw=0.6); ax2.set_axisbelow(True)
ax2.legend(fontsize=6.6, frameon=False, labelcolor="#cfc7b4", loc="upper right")
for i, (a, b, c) in enumerate(zip(fr, ow, an)):
    ax2.text(i - w, a + 0.001, f"{a:.3f}", ha="center", va="bottom", fontsize=5.8, color="#cfc7b4")
    ax2.text(i, b + 0.001, f"{b:.3f}", ha="center", va="bottom", fontsize=5.8, color="#cfc7b4")
    ax2.text(i + w, c + 0.001, f"{c:.3f}", ha="center", va="bottom", fontsize=5.8, color="#cfc7b4")
ax2.set_ylim(0, max(fr + ow + an) * 1.22)
fig.tight_layout()
out = ROOT / "results" / "fig_written_sequence.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
