"""Slow firing-rate homeostatic threshold adaptation (frozen during closed-book tests)."""

from __future__ import annotations

from typing import Any

import numpy as np

from synapflow_bio.core.config import BioConfig
from synapflow_bio.neurons.populations import PopulationLayout


class ThresholdHomeostasis:
    """Adapts E neuron firing thresholds slowly toward target_e_rate."""

    def __init__(self, cfg: BioConfig, layout: PopulationLayout) -> None:
        self.cfg = cfg
        self.layout = layout
        self.ema_rates = np.full(layout.n_e, cfg.target_e_rate, dtype=np.float64)
        self.ema_alpha = 0.05

    def update(self, thresholds: np.ndarray, e_spike_counts: dict[int, int]) -> None:
        """Update E thresholds ONLY during training trials when enabled."""
        if not self.cfg.enable_homeostasis:
            return
        lay = self.layout
        lr = self.cfg.homeostasis_lr
        target = self.cfg.target_e_rate
        tmin = self.cfg.theta_min
        tmax = self.cfg.theta_max
        alpha = self.ema_alpha

        for local_idx in range(lay.n_e):
            gid = lay.e_start + local_idx
            fired = 1.0 if e_spike_counts.get(gid, 0) > 0 else 0.0
            rate = (1.0 - alpha) * self.ema_rates[local_idx] + alpha * fired
            self.ema_rates[local_idx] = rate
            new_theta = float(thresholds[gid]) + lr * (rate - target)
            thresholds[gid] = min(tmax, max(tmin, new_theta))

    def to_state_dict(self) -> dict[str, Any]:
        return {"ema_rates": [float(x) for x in self.ema_rates]}

    def load_state_dict(self, data: dict[str, Any]) -> None:
        self.ema_rates = np.asarray(data["ema_rates"], dtype=np.float64)
