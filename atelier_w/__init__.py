"""Atelier W — shared library for the puck-world experiments (Experiments 2–9 + audits).

Modules
-------
puckworld : the 32x32 puck world (A/B/C dynamics), rendering, episode simulation.
models    : LeWM-style encoder / predictor / SIGReg, Academy training, encoding.
writes    : closed-form writes (ridge, tanh/quad features, own/anchored writes, ensemble,
            shrinkage selection) and memory accounting.
cem       : running-cost CEM planner (single model, true simulator, ensemble pessimism),
            probe, rollout curves, control episode generation and fixed pools.
keys      : causal selection rules over hypotheses (one-step, 8-step, guard, bandit).
pools     : fixed per-seed episode pools (train / val / probe / validation / test).
metrics   : paired deltas, bootstrap CIs, summaries, memory/compute accounting helpers.

The frozen research scripts in `experiments/` are kept untouched as the record of
Experiments 1–9 (`exp9-frozen` tag). New work imports from `atelier_w`.
"""

from . import puckworld, models, writes, cem, keys, pools, metrics  # noqa: F401

__all__ = ["puckworld", "models", "writes", "cem", "keys", "pools", "metrics"]
__version__ = "0.1.0"
