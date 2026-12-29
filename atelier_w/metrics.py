"""Evaluation helpers: summaries, paired deltas, bootstrap CIs, memory/compute accounting.

Phase-0 convention for new pre-registered work (see Pre-10A):
  * primary endpoint : mean final distance (continuous, lower is better)
  * secondary        : success @ 0.12 (threshold)
  * evidence         : paired per-seed (or per-episode) deltas + bootstrap CIs
"""
from __future__ import annotations

import numpy as np


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "n": int(len(v))}


def paired_deltas(a, b):
    """Element-wise a - b (same length; e.g. per-seed or per-episode paired endpoints)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must match: {a.shape} vs {b.shape}")
    return a - b


def bootstrap_ci_mean(values, n_boot: int = 10000, level: float = 0.95, seed: int = 0):
    """Percentile bootstrap CI for the mean of `values` (deterministic given seed)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(v))}


def paired_summary(a, b, n_boot: int = 10000, seed: int = 0):
    """Paired summary of a - b: mean delta, bootstrap CI, and fraction of positive deltas."""
    d = paired_deltas(a, b)
    ci = bootstrap_ci_mean(d, n_boot=n_boot, seed=seed)
    return {"delta_mean": float(d.mean()), "ci_lo": ci["lo"], "ci_hi": ci["hi"],
            "frac_positive": float((d > 0).mean()), "n": int(len(d))}


def ci_excludes_zero(ci: dict) -> bool:
    """True when a bootstrap CI lies strictly above or below 0."""
    return bool(ci["lo"] > 0 or ci["hi"] < 0)


def memory_report(D: int, read_bytes: int, write_state_itemsize: int = 4) -> dict:
    """Both sides of the memory ledger for a feature-based write of width D."""
    return {"D": int(D),
            "read_state_bytes_M": int(read_bytes),
            "write_state_bytes_A": int(D * D * write_state_itemsize),
            "write_state_itemsize": int(write_state_itemsize)}


def format_bytes(n: int) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
