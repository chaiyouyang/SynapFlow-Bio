"""Autonomous local synapse growth (candidate -> trial -> mature_frozen)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from synapflow_bio.core.config import BioConfig
from synapflow_bio.neurons.populations import PopulationLayout
from synapflow_bio.plasticity.associative import compute_candidate_weights
from synapflow_bio.synapses.graph import SynapseGraph


@dataclass
class GrowthOutcome:
    added_group_id: str | None
    added_edges: list[dict[str, Any]]
    rejected_reason: str | None
    empty_neighborhood_miss: bool


class SynapseGrowthManager:
    """Proposes, checks, and promotes local E -> O synapse groups on feedback."""

    def __init__(self, cfg: BioConfig, layout: PopulationLayout) -> None:
        self.cfg = cfg
        self.layout = layout

    def grow_for_target(
        self,
        graph: SynapseGraph,
        target_out: int,
        e_traces_at_fb: dict[int, float],
        step: int,
        reason: str = "single_shot_feedback",
    ) -> GrowthOutcome:
        cfg = self.cfg
        dst_global = self.layout.out_id_to_global(target_out)

        # Enforce total new synapse budget
        current_grown = len(graph.iter_mature_edges())
        if current_grown >= cfg.max_new_synapses_total:
            graph.rejected_candidate_count += 1
            return GrowthOutcome(None, [], "synapse_budget_exhausted", False)

        neighborhood = graph.candidate_neighborhoods[target_out]
        existing_active_srcs = graph.active_sources_to_dst(dst_global)

        # Strictly local selection inside pre-fixed N(target_out)
        eligible: list[tuple[int, float]] = []
        for src in neighborhood:
            if src in existing_active_srcs:
                continue
            tr = e_traces_at_fb.get(src, 0.0)
            if tr >= cfg.trace_min:
                eligible.append((src, tr))

        if not eligible:
            # Allow checking if existing active edges already cover all active sources
            graph.empty_neighborhood_misses += 1
            graph.rejected_candidate_count += 1
            return GrowthOutcome(None, [], "empty_neighborhood_miss", True)

        # Rank by descending causal trace, tie-break deterministically by neuron ID
        eligible.sort(key=lambda item: (-item[1], item[0]))
        k_budget = min(
            cfg.max_candidates_per_feedback,
            cfg.max_new_synapses_total - current_grown,
        )
        selected = eligible[:k_budget]

        src_weights = compute_candidate_weights(
            selected,
            group_gain=cfg.group_gain,
            max_edge_weight=cfg.max_edge_weight,
        )
        if not src_weights:
            graph.rejected_candidate_count += 1
            return GrowthOutcome(None, [], "invalid_candidate_weights", False)

        group_id = graph.allocate_group_id()
        edge_specs = [(src, dst_global, w, 1) for src, w in src_weights]
        group = graph.promote_mature_group(
            group_id=group_id,
            target_out=target_out,
            edge_specs=edge_specs,
            created_step=step,
            reason=reason,
        )

        added_edges = [
            {
                "src": src,
                "dst": dst_global,
                "weight": w,
                "delay": 1,
                "group_id": group_id,
            }
            for src, w in src_weights
        ]
        return GrowthOutcome(group.group_id, added_edges, None, False)
