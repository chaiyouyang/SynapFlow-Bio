"""Configuration for SynapFlow Bio 0.3 RC1 (disambiguated symbol names per P0-4)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Bio03Config:
    seed: int = 101
    device: str = "cuda:0"

    # Population sizes (total 640 base E/I; scalable via experiments)
    n_in_vis: int = 64
    n_in_lang: int = 64
    n_e: int = 256
    n_i: int = 64
    n_out: int = 16
    n_branches: int = 4

    # Heterogeneous time constants -> gamma_i = exp(-1 / tau_i) (no beta collision!)
    tau_min: float = 2.0
    tau_max: float = 24.0
    refractory_ticks: int = 2
    theta_init: float = 1.0
    theta_min: float = 0.45
    theta_max: float = 2.2

    # Four-clock protocol (P0-4)
    ticks_per_frame: int = 8
    delay_max: int = 2

    # Learning weights (disambiguated: alpha_err, eta_mod, eta_lr, eta_i)
    alpha_err: float = 1.0
    eta_mod: float = 1.0
    eta_lr: float = 0.08
    eta_i: float = 0.02
    rho_elig: float = 0.85

    # Newborn cold-start (P0-1)
    newborn_theta_ratio: float = 0.65
    kappa_sub: float = 0.25
    ttl_newborn: int = 16

    # Bounded decaying protection (P0-5)
    lambda_p: float = 0.98
    p_max: float = 10.0
    p_floor_critical: float = 2.0

    # Sliding-window autocorrelation-adjusted LP (P0-6)
    lp_window: int = 32
    lp_kappa: float = 1.5
    lp_cost_lambda: float = 0.01

    # Bounded 3-stage memory capacities (P0-7)
    episodic_cap: int = 4096
    candidate_cap: int = 2048
    mature_cap: int = 8192
    max_new_neurons_per_stage: int = 64

    # Safety guardrails
    max_deliveries_per_trial: int = 100_000
    vram_budget_mib: int = 18 * 1024

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
