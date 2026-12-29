"""Reserved Bio-2 neurogenesis interface (strictly disabled in Bio-1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class NeurogenesisMonitor:
    """Tracks local pressure signals for future Bio-2 neurogenesis without creating neurons."""

    enabled: bool = False
    allocated_neurons: int = 0
    max_bio2_budget_per_round: int = 16
    pressure_events: int = 0

    def observe_feedback_failure(self, was_empty_neighborhood: bool) -> None:
        if was_empty_neighborhood:
            self.pressure_events += 1

    def status_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "stage": "Bio-2 预留（Bio-1 未启用）",
            "allocated_neurons": self.allocated_neurons,
            "max_budget_per_round": self.max_bio2_budget_per_round,
            "pressure_events_observed": self.pressure_events,
        }
