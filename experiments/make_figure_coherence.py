#!/usr/bin/env python
"""Figure for Atelier W experiment 4 (reads results/written_coherence_report.json)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "written_coherence_report.json").read_text())
H = [1, 2, 4, 8, 12, 16]

fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.8), dpi=140, facecolor="#0b0e14",
                                   gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
for a in (ax, ax2, ax3):
    a.set_facecolor("#0b0e14")
    for s in a.spines.values():
        s.set_color("#2a3140")

styles = {
    "frozen_A": ("#9a9384", "-", "o", "frozen A (no adapt)"),
    "written_tanh": ("#ffb454", "--", "s", "written tanh γ=1"),
    "written_tanh_shrunk": ("#6ee7ff", "-", "^", "written tanh, γ* shrunk"),
    "written_anchored_shrunk": ("#8ef0aa", "-", "v", "written anchored, γ*"),
    "naive_B": ("#e08a5a", "-", "D", "naive SGD 12 ep"),
    "joint_oracle": ("#f2e7cf", "-", "x", "joint oracle (key)"),
}
for arm, (col, ls, mk, lab) in styles.items():
    ys = [r["rollouts"]["B"][arm][str(h)]["mean"] for h in H]
    ax.plot(H, ys, ls, marker=mk, color=col, lw=1.6, ms=4.5, label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(H); ax.set_xticklabels([str(h) for h in H], color="#cfc7b4")
ax.set_xlabel("open-loop rollout horizon (steps)", color="#9a9384", fontsize=8)
ax.set_ylabel("latent MSE on shifted dynamics B (log)", color="#9a9384", fontsize=8)
ax.set_title("A · rollout coherence on B (3 seeds)", color="#ece6da", fontsize=10, loc="left")
ax.tick_params(colors="#9a9384", labelsize=7.5)
ax.grid(True, which="both", color="#1c2230", lw=0.5, alpha=0.8)
ax.legend(fontsize=6.5, frameon=False, labelcolor="#cfc7b4", loc="upper left")

arms = ["frozen_A", "written_tanh", "written_tanh_shrunk", "written_anchored_shrunk", "naive_B",
        "joint_oracle", "true_sim"]
labels = ["Frozen A", "Tanh\nγ=1", "Tanh\nγ*", "Anchored\nγ*", "Naive\n12 ep", "Joint\noracle", "True\nsim"]
x = np.arange(len(arms)); w = 0.38
for a, Hh, title in ((ax2, "4", "B · CEM control, horizon H = 4"), (ax3, "8", "C · CEM control, horizon H = 8")):
    am = [r["control"][Hh]["A"][arm]["success_mean"] for arm in arms]
    ae = [r["control"][Hh]["A"][arm]["success_std"] for arm in arms]
    bm = [r["control"][Hh]["B"][arm]["success_mean"] for arm in arms]
    be = [r["control"][Hh]["B"][arm]["success_std"] for arm in arms]
    a.bar(x - w / 2, am, w, yerr=ae, color="#4fa3c7", label="A — old dynamics", error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
    a.bar(x + w / 2, bm, w, yerr=be, color="#e08a5a", label="B — shifted dynamics", error_kw=dict(ecolor="#9a9384", lw=1, capsize=2))
    a.set_xticks(x); a.set_xticklabels(labels, fontsize=6.4, color="#cfc7b4")
    a.tick_params(axis="y", colors="#9a9384", labelsize=7.5)
    a.set_title(title, color="#ece6da", fontsize=9.5, loc="left")
    a.grid(axis="y", color="#1c2230", lw=0.6); a.set_axisbelow(True)
    a.set_ylim(0, 1.12)
    if Hh == "4":
        a.legend(fontsize=6.5, frameon=False, labelcolor="#cfc7b4", loc="upper left")
    for xi, v in zip(x, am):
        a.text(xi - w / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color="#cfc7b4")
    for xi, v in zip(x, bm):
        a.text(xi + w / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color="#e4ddce")
fig.tight_layout()
out = ROOT / "results" / "fig_written_coherence.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print("wrote", out)
