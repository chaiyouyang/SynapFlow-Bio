"""Local associative weight computation from normalized presynaptic traces."""

from __future__ import annotations

import math


def compute_candidate_weights(
    selected_sources: list[tuple[int, float]],
    group_gain: float,
    max_edge_weight: float,
) -> list[tuple[int, float]]:
    """Compute bounded normalized causal weights for candidate E -> O synapses."""
    if not selected_sources:
        return []
    total_trace = sum(val for _, val in selected_sources)
    if total_trace <= 0.0 or not math.isfinite(total_trace):
        return []

    weights: list[tuple[int, float]] = []
    for src, trace_val in selected_sources:
        w = min(max_edge_weight, group_gain * (trace_val / total_trace))
        if not math.isfinite(w) or w <= 0.0:
            return []
        weights.append((src, round(float(w), 6)))
    return weights
