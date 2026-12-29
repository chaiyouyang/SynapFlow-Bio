"""Sparse adjacency graph with immutable mature edges and versioned group mask."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from synapflow_bio.core.config import BioConfig
from synapflow_bio.neurons.populations import PopulationLayout
from synapflow_bio.synapses.fingerprint import compute_mature_fingerprint
from synapflow_bio.synapses.groups import SynapseEdge, SynapseGroup


class SynapseGraph:
    """Maintains fixed topology, grown mature frozen groups, and active mask."""

    def __init__(self, cfg: BioConfig, layout: PopulationLayout) -> None:
        self.cfg = cfg
        self.layout = layout
        self.next_edge_id: int = 0
        self.next_group_seq: int = 0

        # Fixed initial structural edges (never mutated)
        self.fixed_edges: list[SynapseEdge] = []
        # Immutable mature grown edges (appended only on promotion; numeric weights frozen forever)
        self._mature_edges: dict[int, SynapseEdge] = {}
        # Group metadata & versioned activation mask (active=True vs dormant=False)
        self.groups: dict[str, SynapseGroup] = {}
        self.active_group_mask: dict[str, bool] = {}

        # Optional plastic mutable edges (used ONLY by the fixed_plastic_edges control baseline)
        self.plastic_edges: dict[int, dict[str, Any]] = {}

        # Fast sparse adjacency: src -> list of (edge_id, dst, delay, group_id, is_fixed)
        self.outgoing_fixed: list[list[SynapseEdge]] = [[] for _ in range(layout.n_total)]
        self.outgoing_mature: dict[int, list[SynapseEdge]] = defaultdict(list)

        # Pre-fixed local candidate neighborhood N(out_id) -> tuple of global E neuron IDs
        self.candidate_neighborhoods: dict[int, tuple[int, ...]] = {}

        # Counters for rejected candidates and total grown edges
        self.rejected_candidate_count: int = 0
        self.empty_neighborhood_misses: int = 0

    def initialize_random_topology(self, rng: np.random.Generator) -> None:
        """Draw fixed sparse random topology strictly before seeing any task/label map."""
        cfg = self.cfg
        lay = self.layout

        def sample_targets(pool: list[int], src: int, k: int) -> list[int]:
            candidates = [t for t in pool if t != src]
            k_eff = min(k, len(candidates))
            if k_eff == 0:
                return []
            idx = rng.choice(len(candidates), size=k_eff, replace=False)
            return [candidates[int(i)] for i in sorted(idx)]

        e_pool = list(range(lay.e_start, lay.e_end))
        i_pool = list(range(lay.i_start, lay.i_end))
        o_pool = list(range(lay.out_start, lay.out_end))

        # 1) Input -> E sparse fixed projections
        for src in range(lay.in_start, lay.in_end):
            for dst in sample_targets(e_pool, src, cfg.in_to_e_out_degree):
                delay = 1
                self._add_fixed_edge(src, dst, cfg.w_in_e, delay)

        # 2) Recurrent E/I loop (optional for bio_no_recurrence ablation)
        if cfg.enable_recurrence:
            for src in e_pool:
                for dst in sample_targets(e_pool, src, cfg.e_to_e_out_degree):
                    delay = int(rng.integers(cfg.delay_min, cfg.delay_max + 1))
                    self._add_fixed_edge(src, dst, cfg.w_ee, delay)
                for dst in sample_targets(i_pool, src, cfg.e_to_i_out_degree):
                    delay = int(rng.integers(cfg.delay_min, cfg.delay_max + 1))
                    self._add_fixed_edge(src, dst, cfg.w_ei, delay)

            for src in i_pool:
                for dst in sample_targets(e_pool, src, cfg.i_to_e_out_degree):
                    delay = int(rng.integers(cfg.delay_min, cfg.delay_max + 1))
                    self._add_fixed_edge(src, dst, cfg.w_ie, delay)
                for dst in sample_targets(i_pool, src, cfg.i_to_i_out_degree):
                    delay = int(rng.integers(cfg.delay_min, cfg.delay_max + 1))
                    self._add_fixed_edge(src, dst, cfg.w_ii, delay)

        # 3) Output lateral inhibition (delay=1, WTA competition among output neurons)
        if cfg.o_lateral_inh != 0.0:
            for src in o_pool:
                for dst in o_pool:
                    if dst != src:
                        self._add_fixed_edge(src, dst, cfg.o_lateral_inh, 1)

        # 4) Pre-fixed local candidate neighborhood N(out_id) in E population
        for out_id in range(lay.n_out):
            idx = rng.choice(len(e_pool), size=cfg.candidate_neighborhood_size, replace=False)
            self.candidate_neighborhoods[out_id] = tuple(e_pool[int(i)] for i in sorted(idx))

    def _add_fixed_edge(self, src: int, dst: int, weight: float, delay: int) -> SynapseEdge:
        edge = SynapseEdge(
            edge_id=self.next_edge_id,
            src=src,
            dst=dst,
            weight=float(weight),
            delay=int(delay),
            group_id="FIXED_INIT",
            kind="fixed_initial",
        )
        self.next_edge_id += 1
        self.fixed_edges.append(edge)
        self.outgoing_fixed[src].append(edge)
        return edge

    def allocate_group_id(self) -> str:
        self.next_group_seq += 1
        return f"G{self.next_group_seq:04d}"

    def promote_mature_group(
        self,
        group_id: str,
        target_out: int,
        edge_specs: list[tuple[int, int, float, int]],
        created_step: int,
        reason: str = "single_shot_feedback",
    ) -> SynapseGroup:
        """Append immutable mature edges and activate group via mask."""
        edge_ids: list[int] = []
        for src, dst, weight, delay in edge_specs:
            edge = SynapseEdge(
                edge_id=self.next_edge_id,
                src=int(src),
                dst=int(dst),
                weight=float(weight),
                delay=int(delay),
                group_id=group_id,
                kind="grown",
            )
            self.next_edge_id += 1
            self._mature_edges[edge.edge_id] = edge
            self.outgoing_mature[edge.src].append(edge)
            edge_ids.append(edge.edge_id)

        group = SynapseGroup(
            group_id=group_id,
            target_out=target_out,
            edge_ids=edge_ids,
            created_step=created_step,
            state="mature_frozen",
            reason=reason,
        )
        self.groups[group_id] = group
        self.active_group_mask[group_id] = True
        return group

    def set_group_active(self, group_id: str, active: bool) -> None:
        if group_id not in self.groups:
            raise KeyError(f"Unknown group_id: {group_id}")
        self.active_group_mask[group_id] = bool(active)
        self.groups[group_id].state = "mature_frozen" if active else "dormant"

    def active_sources_to_dst(self, dst_global: int) -> set[int]:
        srcs: set[int] = set()
        for edge in self._mature_edges.values():
            if edge.dst == dst_global and self.active_group_mask.get(edge.group_id, False):
                srcs.add(edge.src)
        return srcs

    def iter_mature_edges(self) -> list[SynapseEdge]:
        return list(self._mature_edges.values())

    def mature_fingerprint(self) -> str:
        """SHA-256 fingerprint over ALL mature edges (active + dormant)."""
        return compute_mature_fingerprint(self._mature_edges.values())

    def stats(self) -> dict[str, int]:
        active_groups = sum(1 for v in self.active_group_mask.values() if v)
        dormant_groups = sum(1 for v in self.active_group_mask.values() if not v)
        active_grown_edges = sum(
            1 for e in self._mature_edges.values() if self.active_group_mask.get(e.group_id, False)
        )
        dormant_grown_edges = len(self._mature_edges) - active_grown_edges
        return {
            "fixed_edges": len(self.fixed_edges),
            "mature_grown_edges_total": len(self._mature_edges),
            "active_grown_edges": active_grown_edges,
            "dormant_grown_edges": dormant_grown_edges,
            "total_edges_active": len(self.fixed_edges) + active_grown_edges,
            "groups_total": len(self.groups),
            "groups_active": active_groups,
            "groups_dormant": dormant_groups,
            "rejected_candidates": self.rejected_candidate_count,
            "empty_neighborhood_misses": self.empty_neighborhood_misses,
        }

    def export_grown_edges_summary(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for edge in self._mature_edges.values():
            out.append(
                {
                    "edge_id": edge.edge_id,
                    "src": edge.src,
                    "dst": edge.dst,
                    "weight": round(edge.weight, 5),
                    "delay": edge.delay,
                    "group_id": edge.group_id,
                    "active": self.active_group_mask.get(edge.group_id, False),
                }
            )
        return out

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "next_edge_id": self.next_edge_id,
            "next_group_seq": self.next_group_seq,
            "fixed_edges": [e.to_dict() for e in self.fixed_edges],
            "mature_edges": [e.to_dict() for e in self._mature_edges.values()],
            "groups": {gid: g.to_dict() for gid, g in self.groups.items()},
            "active_group_mask": dict(self.active_group_mask),
            "candidate_neighborhoods": {
                str(k): list(v) for k, v in self.candidate_neighborhoods.items()
            },
            "rejected_candidate_count": self.rejected_candidate_count,
            "empty_neighborhood_misses": self.empty_neighborhood_misses,
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        self.next_edge_id = int(data["next_edge_id"])
        self.next_group_seq = int(data["next_group_seq"])
        self.fixed_edges = [SynapseEdge.from_dict(d) for d in data["fixed_edges"]]
        self.outgoing_fixed = [[] for _ in range(self.layout.n_total)]
        for e in self.fixed_edges:
            self.outgoing_fixed[e.src].append(e)

        self._mature_edges = {}
        self.outgoing_mature = defaultdict(list)
        for d in data["mature_edges"]:
            e = SynapseEdge.from_dict(d)
            self._mature_edges[e.edge_id] = e
            self.outgoing_mature[e.src].append(e)

        self.groups = {gid: SynapseGroup.from_dict(gd) for gid, gd in data["groups"].items()}
        self.active_group_mask = {gid: bool(v) for gid, v in data["active_group_mask"].items()}
        self.candidate_neighborhoods = {
            int(k): tuple(int(x) for x in v) for k, v in data["candidate_neighborhoods"].items()
        }
        self.rejected_candidate_count = int(data.get("rejected_candidate_count", 0))
        self.empty_neighborhood_misses = int(data.get("empty_neighborhood_misses", 0))
