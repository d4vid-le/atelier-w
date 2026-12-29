"""Fixed episode pools per seed.

Simulator pools (data seeds = seed * 1000 + offset, the Exp 2–9 convention):
    A train/val/test  offsets 1 / 2 / 3   (240 / 60 / 80 episodes)
    B train/val/test  offsets 4 / 5 / 6
    C train/val       offsets 8 / 9

Control-episode pools are fixed index ranges of the deterministic `control_episodes_n(seed, n)`
stream (`rng = default_rng(seed * 991 + 5)`), with CEM noise rng seed = 7000 + global index:
    stream_legacy :   0 .. 107   (Exp 7/8 stream — exploratory, already examined)
    probe_legacy  : 200 .. 223   (Exp 8/9 probes — exploratory, small)
    validation    : 300 .. 363   (64 fresh episodes per seed — selection only)
    test          : 1000 .. 1063 (64 fresh episodes per seed — final evaluation only)

New confirmatory work must use `validation` for any choice and `test` once, never reusing
episodes across roles.
"""
from __future__ import annotations

from . import puckworld as PW
from .cem import control_episodes_n

SIM_OFFSETS = {
    ("A", "train"): 1, ("A", "val"): 2, ("A", "test"): 3,
    ("B", "train"): 4, ("B", "val"): 5, ("B", "test"): 6,
    ("C", "train"): 8, ("C", "val"): 9,
}
SIM_SIZES = {"train": PW.N_TRAIN, "val": PW.N_VAL, "test": PW.N_TEST}

CONTROL_POOLS = {
    "stream_legacy": (0, 108),
    "probe_legacy": (200, 224),
    "validation": (300, 364),
    "test": (1000, 1064),
}
CONTROL_RNG_BASE = 7000


def sim_data_seed(seed: int, regime: str, role: str) -> int:
    return seed * 1000 + SIM_OFFSETS[(regime, role)]


def sim_episodes(seed: int, regime: str, role: str) -> dict:
    return PW.simulate(PW.DYN[regime], SIM_SIZES[role], sim_data_seed(seed, regime, role))


def sim_transitions(seed: int, regime: str, role: str) -> dict:
    return PW.to_transitions(sim_episodes(seed, regime, role))


def control_pool_indices(name: str) -> list[int]:
    start, end = CONTROL_POOLS[name]
    return list(range(start, end))


def control_rng_seed(index: int) -> int:
    """CEM noise seed for a global control-episode index (Exp 6–9 convention)."""
    return CONTROL_RNG_BASE + index


def control_pool(seed: int, name: str):
    """List of (s0, goal) for a named control pool of a seed."""
    start, end = CONTROL_POOLS[name]
    return control_episodes_n(seed, end)[start:end]


def control_pool_with_indices(seed: int, name: str):
    """List of (global_index, s0, goal) for a named pool."""
    idx = control_pool_indices(name)
    eps = control_pool(seed, name)
    return [(i, s0, g) for i, (s0, g) in zip(idx, eps)]
