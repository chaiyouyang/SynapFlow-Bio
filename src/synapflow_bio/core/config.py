"""Configuration definitions for SynapFlow Bio 0.1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class BioConfig:
    """Immutable configuration for a SynapFlow Bio 0.1 network."""

    seed: int = 100

    # Populations (explicit ID ranges: IN, E, I, OUT)
    n_in: int = 256
    n_e: int = 512
    n_i: int = 128
    n_out: int = 32

    # Discrete LIF dynamics
    beta: float = 0.85
    v_reset: float = 0.0
    theta_e_init: float = 1.0
    theta_i_init: float = 0.95
    theta_out_init: float = 1.0
    theta_min: float = 0.55
    theta_max: float = 2.20
    refractory_ticks: int = 2
    input_current: float = 1.25

    # Initial sparse random topology
    in_to_e_out_degree: int = 24
    w_in_e: float = 0.42
    e_to_e_out_degree: int = 12
    e_to_i_out_degree: int = 4
    i_to_e_out_degree: int = 12
    i_to_i_out_degree: int = 4
    w_ee: float = 0.18
    w_ei: float = 0.32
    w_ie: float = -0.42
    w_ii: float = -0.20
    o_lateral_inh: float = -0.55
    enable_recurrence: bool = True
    delay_min: int = 1
    delay_max: int = 3

    # Prediction, local trace, and synapse growth
    t_pred: int = 16
    t_fb: int = 17
    trace_decay: float = 0.94
    trace_min: float = 0.05
    candidate_neighborhood_size: int = 128
    max_candidates_per_feedback: int = 8
    group_gain: float = 3.2
    max_edge_weight: float = 1.25
    max_new_synapses_total: int = 4096

    # Output competition decoder
    min_output_spikes: int = 1
    min_output_margin: int = 1

    # Homeostatic threshold adaptation
    enable_homeostasis: bool = True
    target_e_rate: float = 0.08
    homeostasis_lr: float = 0.015

    # Guardrails
    max_ticks: int = 64
    max_deliveries: int = 100_000
    max_rss_mib: int = 1024
    single_thread: bool = True

    @property
    def n_total(self) -> int:
        return self.n_in + self.n_e + self.n_i + self.n_out

    def validate(self) -> None:
        if not (0.0 < self.beta < 1.0):
            raise ValueError(f"beta must be in (0, 1), got {self.beta}")
        if self.delay_min < 1 or self.delay_max < self.delay_min:
            raise ValueError("delay_min must be >= 1 and delay_max >= delay_min")
        if self.refractory_ticks < 0:
            raise ValueError("refractory_ticks must be >= 0")
        if self.candidate_neighborhood_size > self.n_e or self.candidate_neighborhood_size < 1:
            raise ValueError("candidate_neighborhood_size must be in [1, n_e]")
        if self.max_candidates_per_feedback < 1:
            raise ValueError("max_candidates_per_feedback must be >= 1")
        if self.t_fb <= self.t_pred:
            raise ValueError("t_fb must be strictly greater than t_pred")
        if self.t_pred > self.max_ticks:
            raise ValueError("t_pred cannot exceed max_ticks")
        if not (0.0 < self.trace_decay <= 1.0):
            raise ValueError("trace_decay must be in (0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BioConfig:
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> BioConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)
