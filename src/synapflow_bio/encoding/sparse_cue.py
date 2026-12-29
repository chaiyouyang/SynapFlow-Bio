"""Deterministic sparse cue generators for Bio-1 synthetic benchmarks."""

from __future__ import annotations

import numpy as np


def generate_sparse_cues(
    n_cues: int = 32,
    n_channels: int = 256,
    active_k: int = 16,
    max_overlap: int = 4,
    seed: int = 100,
) -> list[list[int]]:
    """Generate distinct sparse binary cues with bounded pairwise overlap."""
    rng = np.random.default_rng(seed)
    cues: list[list[int]] = []
    sets: list[set[int]] = []
    attempts = 0
    while len(cues) < n_cues:
        attempts += 1
        if attempts > 50_000:
            raise RuntimeError("Could not satisfy max_overlap constraint")
        cand = sorted(int(x) for x in rng.choice(n_channels, size=active_k, replace=False))
        cand_set = set(cand)
        if any(len(cand_set & prev) > max_overlap for prev in sets):
            continue
        cues.append(cand)
        sets.append(cand_set)
    return cues


def drop_active_bits(cue: list[int], drop_k: int, rng: np.random.Generator) -> list[int]:
    if drop_k <= 0 or drop_k >= len(cue):
        return list(cue)
    keep = sorted(int(x) for x in rng.choice(cue, size=len(cue) - drop_k, replace=False))
    return keep


def replace_active_bits(
    cue: list[int],
    replace_k: int,
    n_channels: int,
    rng: np.random.Generator,
) -> list[int]:
    if replace_k <= 0:
        return list(cue)
    cue_set = set(cue)
    keep = list(rng.choice(cue, size=max(0, len(cue) - replace_k), replace=False))
    inactive = [c for c in range(n_channels) if c not in cue_set]
    repl = list(rng.choice(inactive, size=replace_k, replace=False))
    return sorted(int(x) for x in (keep + repl))


def generate_similar_distractors(
    cues: list[list[int]],
    overlap_k: int,
    n_channels: int,
    seed: int,
) -> list[list[int]]:
    """Create unseen distractor cues sharing overlap_k bits with each original cue."""
    rng = np.random.default_rng(seed)
    existing = {tuple(c) for c in cues}
    distractors: list[list[int]] = []
    for cue in cues:
        replace_k = len(cue) - overlap_k
        while True:
            d = replace_active_bits(cue, replace_k, n_channels, rng)
            if tuple(d) not in existing:
                distractors.append(d)
                existing.add(tuple(d))
                break
    return distractors


def generate_unseen_cues(
    existing_cues: list[list[int]],
    n_unseen: int,
    n_channels: int,
    active_k: int,
    max_overlap: int,
    seed: int,
) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    existing_sets = [set(c) for c in existing_cues]
    unseen: list[list[int]] = []
    attempts = 0
    while len(unseen) < n_unseen:
        attempts += 1
        if attempts > 50_000:
            raise RuntimeError("Could not generate unseen cues")
        cand = sorted(int(x) for x in rng.choice(n_channels, size=active_k, replace=False))
        cand_set = set(cand)
        if any(len(cand_set & prev) > max_overlap for prev in existing_sets):
            continue
        unseen.append(cand)
        existing_sets.append(cand_set)
    return unseen
