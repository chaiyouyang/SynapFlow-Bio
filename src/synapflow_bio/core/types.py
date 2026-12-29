"""Core data structures for SynapFlow Bio 0.1 trials and traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrialTrace:
    """Complete verifiable trace of a single prediction trial."""

    cue_channels: list[int]
    t_end: int
    ticks_simulated: int
    deliveries: int
    spikes_by_tick: list[list[int]] = field(default_factory=list)
    output_counts: list[int] = field(default_factory=list)
    e_spike_counts: dict[int, int] = field(default_factory=dict)
    e_last_spike_tick: dict[int, int] = field(default_factory=dict)
    e_traces_at_fb: dict[int, float] = field(default_factory=dict)
    i_spike_total: int = 0
    e_spike_total: int = 0
    out_spike_total: int = 0
    group_output_deliveries: dict[str, dict[int, float]] = field(default_factory=dict)
    v_history: dict[int, list[float]] = field(default_factory=dict)
    predicted_out: int | None = None
    margin: int = 0
    refused: bool = True
    refusal_reason: str = "no_spikes"
    guard_hit: bool = False
    guard_reason: str = ""
    self_excitation_detected: bool = False
    nan_detected: bool = False
    engine: str = "event_driven"

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "cue_channels": list(self.cue_channels),
            "t_end": self.t_end,
            "ticks_simulated": self.ticks_simulated,
            "deliveries": self.deliveries,
            "spikes_by_tick": [list(s) for s in self.spikes_by_tick],
            "output_counts": list(self.output_counts),
            "e_spike_total": self.e_spike_total,
            "i_spike_total": self.i_spike_total,
            "out_spike_total": self.out_spike_total,
            "active_e_count": len(self.e_spike_counts),
            "group_output_deliveries": {
                gid: {str(k): round(float(v), 6) for k, v in out_map.items()}
                for gid, out_map in self.group_output_deliveries.items()
            },
            "v_history": {
                str(nid): [round(float(val), 4) for val in vals]
                for nid, vals in self.v_history.items()
            },
            "predicted_out": self.predicted_out,
            "margin": self.margin,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "guard_hit": self.guard_hit,
            "guard_reason": self.guard_reason,
            "self_excitation_detected": self.self_excitation_detected,
            "nan_detected": self.nan_detected,
            "engine": self.engine,
        }


@dataclass
class TeachResult:
    """Outcome of a single teach (predict -> teacher feedback -> local growth) step."""

    version_id: str
    parent_version_id: str
    pre_trace: TrialTrace
    target_out: int
    was_correct_before: bool
    is_correction: bool
    deactivated_groups: list[str]
    added_group_id: str | None
    added_edges: list[dict[str, Any]]
    rejected_reason: str | None
    empty_neighborhood_miss: bool
    mature_fingerprint: str
    fingerprint_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "parent_version_id": self.parent_version_id,
            "pre_trace": self.pre_trace.to_compact_dict(),
            "target_out": self.target_out,
            "was_correct_before": self.was_correct_before,
            "is_correction": self.is_correction,
            "deactivated_groups": list(self.deactivated_groups),
            "added_group_id": self.added_group_id,
            "added_edges": list(self.added_edges),
            "rejected_reason": self.rejected_reason,
            "empty_neighborhood_miss": self.empty_neighborhood_miss,
            "mature_fingerprint": self.mature_fingerprint,
            "fingerprint_ok": self.fingerprint_ok,
        }
