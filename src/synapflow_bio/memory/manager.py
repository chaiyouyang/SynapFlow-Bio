"""High-level BioNetwork orchestrator (predict, teach, correct, snapshot, rollback)."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from synapflow_bio.core.config import BioConfig
from synapflow_bio.core.engine_event import EventDrivenEngine
from synapflow_bio.core.engine_sync import run_sync_reference
from synapflow_bio.core.types import TeachResult, TrialTrace
from synapflow_bio.encoding.chinese import LabelRegistry
from synapflow_bio.growth.neurogenesis_stub import NeurogenesisMonitor
from synapflow_bio.growth.synapse_growth import SynapseGrowthManager
from synapflow_bio.homeostasis.threshold import ThresholdHomeostasis
from synapflow_bio.memory.correction import deactivate_conflicting_groups
from synapflow_bio.memory.snapshot import load_snapshot_file, save_snapshot_file
from synapflow_bio.neurons.populations import PopulationLayout
from synapflow_bio.plasticity.traces import ActivityTraces
from synapflow_bio.synapses.graph import SynapseGraph


class BioNetwork:
    """Self-organizing sparse event-driven SNN with immutable mature synapses."""

    def __init__(self, cfg: BioConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else BioConfig()
        self.cfg.validate()
        self.layout = PopulationLayout.from_config(self.cfg)
        self.rng = np.random.default_rng(self.cfg.seed)

        self.graph = SynapseGraph(self.cfg, self.layout)
        self.graph.initialize_random_topology(self.rng)

        self.thresholds = self._init_thresholds()
        self.engine = EventDrivenEngine(self.cfg, self.layout)
        self.traces = ActivityTraces(self.cfg.trace_decay, self.cfg.max_ticks)
        self.growth = SynapseGrowthManager(self.cfg, self.layout)
        self.homeostasis = ThresholdHomeostasis(self.cfg, self.layout)
        self.neurogenesis = NeurogenesisMonitor()
        self.label_registry = LabelRegistry(n_out=self.cfg.n_out)

        self.step_count: int = 0
        self.current_version_id: str = "v0000"
        self.version_history: list[dict[str, Any]] = []
        self._version_states: dict[str, dict[str, Any]] = {}
        self.total_deliveries_lifetime: int = 0
        self.total_cpu_seconds_lifetime: float = 0.0
        self.paused: bool = False

        # Save baseline genesis version v0000
        self._record_version(
            version_id="v0000",
            parent_version_id="",
            action="genesis",
            target_out=None,
            deactivated_groups=[],
            added_group_id=None,
            note="初始稀疏随机拓扑（未接触任何标签）",
        )

    def _init_thresholds(self) -> np.ndarray:
        lay = self.layout
        th = np.ones(lay.n_total, dtype=np.float64)
        th[lay.e_start : lay.e_end] = self.cfg.theta_e_init
        th[lay.i_start : lay.i_end] = self.cfg.theta_i_init
        th[lay.out_start : lay.out_end] = self.cfg.theta_out_init
        return th

    def _rng_hash(self) -> str:
        raw = json.dumps(self.rng.bit_generator.state, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def _capture_version_checkpoint(self) -> dict[str, Any]:
        return {
            "active_group_mask": dict(self.graph.active_group_mask),
            "thresholds": [float(x) for x in self.thresholds],
            "ema_rates": [float(x) for x in self.homeostasis.ema_rates],
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "step_count": self.step_count,
        }

    def _record_version(
        self,
        version_id: str,
        parent_version_id: str,
        action: str,
        target_out: int | None,
        deactivated_groups: list[str],
        added_group_id: str | None,
        note: str = "",
    ) -> None:
        fp = self.graph.mature_fingerprint()
        entry = {
            "version_id": version_id,
            "parent_version_id": parent_version_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "action": action,
            "target_out": target_out,
            "target_label": self.label_registry.get_label(target_out),
            "deactivated_groups": list(deactivated_groups),
            "added_group_id": added_group_id,
            "active_groups": sum(1 for v in self.graph.active_group_mask.values() if v),
            "total_mature_edges": len(self.graph.iter_mature_edges()),
            "mature_fingerprint": fp[:16],
            "rng_hash": self._rng_hash(),
            "note": note,
        }
        self.version_history.append(entry)
        self._version_states[version_id] = self._capture_version_checkpoint()
        self.current_version_id = version_id

    def predict(
        self,
        cue_channels: list[int],
        t_end: int | None = None,
        record_v_limit: int = 0,
    ) -> TrialTrace:
        """Pure closed-book inference.

        Reads ONLY the loaded network snapshot and current cue_channels.
        Does NOT accept target_out, labels, teaching logs, or override maps.
        Does NOT mutate weights, masks, thresholds, or RNG state.
        """
        t0 = time.perf_counter()
        trace = self.engine.run_trial(
            graph=self.graph,
            thresholds=self.thresholds,
            cue_channels=cue_channels,
            trace_helper=self.traces,
            t_end=t_end,
            record_v_limit=record_v_limit,
        )
        dt = time.perf_counter() - t0
        self.total_deliveries_lifetime += trace.deliveries
        self.total_cpu_seconds_lifetime += dt
        return trace

    def predict_sync_reference(
        self,
        cue_channels: list[int],
        t_end: int | None = None,
        record_v: bool = False,
    ) -> tuple[TrialTrace, np.ndarray]:
        """Run synchronous reference simulation for equivalence verification."""
        return run_sync_reference(
            cfg=self.cfg,
            layout=self.layout,
            graph=self.graph,
            thresholds=self.thresholds,
            cue_channels=cue_channels,
            trace_helper=self.traces,
            t_end=t_end,
            record_v=record_v,
        )

    def teach(
        self,
        cue_channels: list[int],
        target_out: int,
        note: str = "",
        record_v_limit: int = 0,
        force_grow_if_correct: bool = False,
    ) -> TeachResult:
        """Single-shot experience: predict first (sealed) -> teacher feedback -> local growth."""
        if self.paused:
            raise RuntimeError("网络处于暂停状态，请先恢复后再教学。")

        prev_fp = self.graph.mature_fingerprint()
        parent_vid = self.current_version_id

        # 1) Sealed prediction BEFORE seeing target_out
        pre_trace = self.predict(cue_channels, record_v_limit=record_v_limit)
        was_correct = (not pre_trace.refused) and (pre_trace.predicted_out == target_out)
        is_correction = (not pre_trace.refused) and (pre_trace.predicted_out != target_out)

        self.step_count += 1
        deactivated_groups: list[str] = []
        added_group_id: str | None = None
        added_edges: list[dict[str, Any]] = []
        rejected_reason: str | None = None
        empty_miss = False

        # Verify previously existing mature edges stay numerically immutable
        prev_mature_snapshot = {
            e.edge_id: (e.src, e.dst, e.weight, e.delay, e.group_id)
            for e in self.graph.iter_mature_edges()
        }

        # 2) Teacher feedback arrives at T_fb
        if is_correction and pre_trace.predicted_out is not None:
            deactivated_groups = deactivate_conflicting_groups(
                self.graph,
                pre_trace,
                wrong_out=pre_trace.predicted_out,
                target_out=target_out,
            )

        if (not was_correct) or force_grow_if_correct:
            reason = "correction" if is_correction else "single_shot_feedback"
            outcome = self.growth.grow_for_target(
                graph=self.graph,
                target_out=target_out,
                e_traces_at_fb=pre_trace.e_traces_at_fb,
                step=self.step_count,
                reason=reason,
            )
            added_group_id = outcome.added_group_id
            added_edges = outcome.added_edges
            rejected_reason = outcome.rejected_reason
            empty_miss = outcome.empty_neighborhood_miss
            self.neurogenesis.observe_feedback_failure(empty_miss)

        # 3) Slow homeostatic threshold update (training only)
        self.homeostasis.update(self.thresholds, pre_trace.e_spike_counts)

        # 4) Verify strict numerical immutability of all pre-existing mature edges
        curr_mature_map = {
            e.edge_id: (e.src, e.dst, e.weight, e.delay, e.group_id)
            for e in self.graph.iter_mature_edges()
        }
        fingerprint_ok = all(curr_mature_map.get(eid) == sig for eid, sig in prev_mature_snapshot.items())
        new_fp = self.graph.mature_fingerprint()
        if not prev_mature_snapshot and not added_group_id:
            fingerprint_ok = prev_fp == new_fp

        # 5) Commit version entry
        new_vid = f"v{self.step_count:04d}"
        action = "correction" if is_correction else ("reinforce" if was_correct else "teach")
        self._record_version(
            version_id=new_vid,
            parent_version_id=parent_vid,
            action=action,
            target_out=target_out,
            deactivated_groups=deactivated_groups,
            added_group_id=added_group_id,
            note=note,
        )

        return TeachResult(
            version_id=new_vid,
            parent_version_id=parent_vid,
            pre_trace=pre_trace,
            target_out=target_out,
            was_correct_before=was_correct,
            is_correction=is_correction,
            deactivated_groups=deactivated_groups,
            added_group_id=added_group_id,
            added_edges=added_edges,
            rejected_reason=rejected_reason,
            empty_neighborhood_miss=empty_miss,
            mature_fingerprint=new_fp,
            fingerprint_ok=fingerprint_ok,
        )

    def rollback(self, version_id: str) -> dict[str, Any]:
        """Rollback active_group_mask, thresholds, homeostasis, and RNG to a prior version."""
        if version_id not in self._version_states:
            raise KeyError(f"Unknown version_id: {version_id}")

        cp = self._version_states[version_id]
        # Restore active_group_mask; any group created after version_id becomes dormant (weights kept!)
        saved_mask = cp["active_group_mask"]
        for gid in self.graph.groups:
            active = bool(saved_mask.get(gid, False))
            self.graph.set_group_active(gid, active)

        self.thresholds = np.asarray(cp["thresholds"], dtype=np.float64)
        self.homeostasis.ema_rates = np.asarray(cp["ema_rates"], dtype=np.float64)
        self.rng.bit_generator.state = copy.deepcopy(cp["rng_state"])
        prev_vid = self.current_version_id
        self.current_version_id = version_id

        return {
            "rolled_back_from": prev_vid,
            "current_version_id": version_id,
            "active_groups": sum(1 for v in self.graph.active_group_mask.values() if v),
            "mature_fingerprint": self.graph.mature_fingerprint(),
        }

    def verify_immutability_against(self, reference_edges: dict[int, tuple[int, int, float, int, str]]) -> bool:
        curr = {
            e.edge_id: (e.src, e.dst, e.weight, e.delay, e.group_id)
            for e in self.graph.iter_mature_edges()
        }
        return all(curr.get(eid) == sig for eid, sig in reference_edges.items())

    def snapshot_mature_signatures(self) -> dict[int, tuple[int, int, float, int, str]]:
        return {
            e.edge_id: (e.src, e.dst, e.weight, e.delay, e.group_id)
            for e in self.graph.iter_mature_edges()
        }

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "cfg": self.cfg.to_dict(),
            "graph": self.graph.to_state_dict(),
            "thresholds": [float(x) for x in self.thresholds],
            "homeostasis": self.homeostasis.to_state_dict(),
            "rng_state": self.rng.bit_generator.state,
            "label_registry": self.label_registry.to_state_dict(),
            "step_count": self.step_count,
            "current_version_id": self.current_version_id,
            "version_history": self.version_history,
            "version_states": self._version_states,
            "total_deliveries_lifetime": self.total_deliveries_lifetime,
            "total_cpu_seconds_lifetime": self.total_cpu_seconds_lifetime,
        }

    def save_snapshot(self, path: str | Path) -> dict[str, Any]:
        return save_snapshot_file(path, self.to_state_dict())

    @classmethod
    def load_snapshot(cls, path: str | Path) -> BioNetwork:
        state = load_snapshot_file(path)
        cfg = BioConfig.from_dict(state["cfg"])
        net = cls.__new__(cls)
        net.cfg = cfg
        net.layout = PopulationLayout.from_config(cfg)
        net.rng = np.random.default_rng(cfg.seed)
        net.rng.bit_generator.state = copy.deepcopy(state["rng_state"])

        net.graph = SynapseGraph(cfg, net.layout)
        net.graph.load_state_dict(state["graph"])
        net.thresholds = np.asarray(state["thresholds"], dtype=np.float64)
        net.engine = EventDrivenEngine(cfg, net.layout)
        net.traces = ActivityTraces(cfg.trace_decay, cfg.max_ticks)
        net.growth = SynapseGrowthManager(cfg, net.layout)
        net.homeostasis = ThresholdHomeostasis(cfg, net.layout)
        net.homeostasis.load_state_dict(state["homeostasis"])
        net.neurogenesis = NeurogenesisMonitor()
        net.label_registry = LabelRegistry(n_out=cfg.n_out)
        net.label_registry.load_state_dict(state["label_registry"])

        net.step_count = int(state["step_count"])
        net.current_version_id = str(state["current_version_id"])
        net.version_history = list(state["version_history"])
        net._version_states = dict(state["version_states"])
        net.total_deliveries_lifetime = int(state.get("total_deliveries_lifetime", 0))
        net.total_cpu_seconds_lifetime = float(state.get("total_cpu_seconds_lifetime", 0.0))
        net.paused = False
        return net
