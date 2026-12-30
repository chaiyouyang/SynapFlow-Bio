"""Configuration for SynapFlow Bio 0.4.1 (Scale S, English Only, strict anti-bypass)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Provenance(str, Enum):
    REAL_ENV = "REAL_ENV"
    VERIFIED_FEEDBACK = "VERIFIED_FEEDBACK"
    USER_ASSERTION = "USER_ASSERTION"
    USER_QUESTION = "USER_QUESTION"
    USER_QUOTE = "USER_QUOTE"
    USER_HYPOTHESIS = "USER_HYPOTHESIS"
    SELF_GENERATED = "SELF_GENERATED"
    IMAGINED = "IMAGINED"
    SLEEP_REPLAY = "SLEEP_REPLAY"
    EVAL = "EVAL"


@dataclass(frozen=True)
class ProvenancePolicy:
    src_rel_cap: float
    write_perm: str
    g_wm: int
    g_cand: int
    g_fact: int
    g_homeo: int
    g_ext_grow: int
    g_sleep_shadow: int


PROVENANCE_MATRIX: dict[Provenance, ProvenancePolicy] = {
    Provenance.REAL_ENV: ProvenancePolicy(1.00, "FACT_PROMOTABLE", 1, 1, 1, 1, 1, 0),
    Provenance.VERIFIED_FEEDBACK: ProvenancePolicy(1.00, "FACT_PROMOTABLE", 1, 1, 1, 1, 1, 0),
    Provenance.USER_ASSERTION: ProvenancePolicy(0.85, "FACT_PROMOTABLE", 1, 1, 1, 1, 1, 0),
    Provenance.USER_QUESTION: ProvenancePolicy(0.00, "WM_ONLY", 1, 0, 0, 0, 0, 0),
    Provenance.USER_QUOTE: ProvenancePolicy(0.30, "WM_ONLY", 1, 0, 0, 0, 0, 0),
    Provenance.USER_HYPOTHESIS: ProvenancePolicy(0.00, "WM_ONLY", 1, 0, 0, 0, 0, 0),
    Provenance.SELF_GENERATED: ProvenancePolicy(0.00, "WM_ONLY", 1, 0, 0, 0, 0, 0),
    Provenance.IMAGINED: ProvenancePolicy(0.00, "WM_ONLY", 1, 0, 0, 0, 0, 0),
    Provenance.SLEEP_REPLAY: ProvenancePolicy(0.00, "COMPRESS_ONLY", 1, 0, 0, 0, 0, 1),
    Provenance.EVAL: ProvenancePolicy(0.00, "NONE", 1, 0, 0, 0, 0, 0),
}


@dataclass
class Bio041Config:
    """Scale S parameters with explicit E/I profile switch for BIO-0027 paired ablation."""

    seed: int = 301
    device: str = "cuda:0"
    ei_profile: str = "balanced_80_20"  # "legacy_91_9" | "balanced_80_20"

    # Scale S exact total (4,096 neurons, 131,072 synapses)
    n_vis: int = 256
    n_char_in: int = 128
    n_wm_slots: int = 4
    wm_slot_dim: int = 128
    n_ep_pop: int = 512
    n_char_out: int = 128
    n_act: int = 32
    n_total: int = 4096
    n_synapses_init: int = 131_072
    n_branches: int = 4
    max_neurons: int = 8192

    # Multi-clock & single-path delay
    t_frame: int = 8
    d_max: int = 4

    # LIF membrane dynamics
    tau_min: float = 2.0
    tau_max: float = 12.0
    v_reset: float = 0.0
    v_min: float = -2.0
    v_max: float = 4.0
    ref_e: int = 2
    ref_i: int = 1
    theta_init: float = 1.0
    theta_min: float = 0.55
    theta_max: float = 2.20
    tau_ahp: float = 10.0
    alpha_ahp: float = 0.25

    # E/I initialization & Brunel balance knobs (BIO-0027)
    brunel_calibrated: bool = True
    w_exc_base: float = 0.32
    w_inh_raw: float = 0.32       # used ONLY when brunel_calibrated=False (legacy bug ablation)
    g_inh: float = 4.5
    w_max: float = 4.0
    ext_gain: float = 1.0
    bg_noise_std: float = 0.08
    bg_drive: float = 0.0
    kappa_nmda: float = 3.0
    kappa_inh: float = 6.0

    # Synaptic filtering & e-prop local eligibility traces (Bellec et al. 2020)
    rho_z: float = 0.65
    rho_elig: float = 0.80
    gamma_pd: float = 0.30
    v_scale_pd: float = 1.0
    eta_readout: float = 0.08
    eta_hidden: float = 0.025
    eta_inh: float = 0.008
    lambda_self: float = 0.35
    lambda_dfa: float = 0.65
    dfa_scale: float = 0.45
    temp_sm: float = 2.5
    delta_clip: float = 2.0
    r_target: float = 0.06
    eta_theta: float = 0.001
    alpha_r_bar: float = 0.05

    # Autonomous PBWM gate (M2)
    rho_hold: float = 0.99
    rho_clear: float = 0.15
    rho_neutral: float = 0.80
    alpha_wm_write: float = 0.85
    wm_drive_gain: float = 1.15
    eta_gate: float = 0.06
    rho_gate_elig: float = 0.92
    gate_eps: float = 0.20

    # Safety & generation limits
    max_gen_len: int = 32
    gpu0_limit_mib: int = 18 * 1024
    gpu1_limit_mib: int = 8 * 1024

    @property
    def n_wm(self) -> int:
        return self.n_wm_slots * self.wm_slot_dim

    @property
    def n_inh(self) -> int:
        if self.ei_profile == "legacy_91_9":
            return 352
        if self.ei_profile == "balanced_80_20":
            return 820
        raise ValueError(f"Unknown ei_profile: {self.ei_profile}")

    @property
    def n_ctx(self) -> int:
        fixed = self.n_vis + self.n_char_in + self.n_wm + self.n_ep_pop + self.n_char_out + self.n_act
        return self.n_total - fixed - self.n_inh

    @property
    def n_exc(self) -> int:
        return self.n_total - self.n_inh
