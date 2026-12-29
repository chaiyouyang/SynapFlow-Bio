"""Synapse edge and group lifecycle records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SynapseEdge:
    """Immutable synaptic edge record.

    Mature frozen edges live in an immutable tuple-backed registry; their
    numeric weight is NEVER modified after promotion. Activation/deactivation
    occurs exclusively through SynapseGraph.active_group_mask.
    """

    edge_id: int
    src: int
    dst: int
    weight: float
    delay: int
    group_id: str
    kind: str  # 'fixed_initial' | 'grown'

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "src": self.src,
            "dst": self.dst,
            "weight": self.weight,
            "delay": self.delay,
            "group_id": self.group_id,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SynapseEdge:
        return cls(
            edge_id=int(data["edge_id"]),
            src=int(data["src"]),
            dst=int(data["dst"]),
            weight=float(data["weight"]),
            delay=int(data["delay"]),
            group_id=str(data["group_id"]),
            kind=str(data["kind"]),
        )


@dataclass
class SynapseGroup:
    """Immutable-ID group of synapses born from a single learning event."""

    group_id: str
    target_out: int
    edge_ids: list[int] = field(default_factory=list)
    created_step: int = 0
    state: str = "candidate"  # 'candidate' | 'trial' | 'mature_frozen' | 'dormant' | 'rejected'
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "target_out": self.target_out,
            "edge_ids": list(self.edge_ids),
            "created_step": self.created_step,
            "state": self.state,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SynapseGroup:
        return cls(
            group_id=str(data["group_id"]),
            target_out=int(data["target_out"]),
            edge_ids=[int(eid) for eid in data["edge_ids"]],
            created_step=int(data.get("created_step", 0)),
            state=str(data.get("state", "mature_frozen")),
            reason=str(data.get("reason", "")),
        )
