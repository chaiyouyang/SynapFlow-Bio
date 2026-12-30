"""Configuration for SynapFlow Bio 0.4.2 — SynapGenesis learning kernel (Scale S, English Only)."""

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
class SynapGenesisConfig:
    """Scale S configuration supporting population coding, WTA, output homeostasis, and 4-action PBWM."""

    seed: int = 301
    device: str = "cuda:0"
    ei_profile: str = "balanced_80_20"  # "legacy_91_9" | "balanced_80_20"
    vocab_size: int = 101

    # Output population coding (P0-3)
    pop_k: int = 1                      # 1 | 4 | 8 neurons per output token
    expand_out_diag: bool = False       # False => strict 4,096 equal budget; True => keep n_ctx=1708

    # Fixed populations
    n_vis: int = 256
    n_char_in: int = 128
    n_wm_slots: int = 4
    wm_slot_dim: int = 128
    n_ep_pop: int = 512
    n_act: int = 32
    n_base_total: int = 4096
    n_synapses_init: int = 131_072
    n_branches: int = 4

    # Multi-clock & single-path causal delay
    t_frame: int = 12
    d_max: int = 4

    # Heterogeneous LIF membrane dynamics (extended tau_max for multi-char memory)
    tau_min: float = 2.0
    tau_max: float = 48.0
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

    # E/I initialization & Brunel balance
    brunel_calibrated: bool = True
    w_exc_base: float = 0.34
    w_inh_raw: float = 0.34
    g_inh: float = 1.0
    w_max: float = 4.0
    ext_gain: float = 1.0
    bg_noise_std: float = 0.04
    bg_drive: float = 0.24
    kappa_nmda: float = 3.0
    kappa_inh: float = 6.0
    char_drive_gain: float = 1.65

    # Output lateral inhibition WTA & homeostasis (P0-3)
    use_out_wta: bool = False
    w_out_wta: float = 0.35
    use_out_homeo: bool = False
    eta_out_homeo: float = 0.015
    r_out_target: float = 0.04
    use_out_bias: bool = True
    center_out_bias: bool = True
    out_bias_clip: float = 0.60

    # SynapGenesis local eligibility traces (zero BPTT)
    rho_z: float = 0.72
    rho_elig: float = 0.86
    gamma_pd: float = 0.35
    v_scale_pd: float = 1.0
    eta_readout: float = 0.22
    eta_hidden: float = 0.045
    eta_inh: float = 0.010
    lambda_self: float = 0.35
    lambda_dfa: float = 0.65
    dfa_scale: float = 0.45
    temp_sm: float = 2.0
    delta_clip: float = 2.0
    r_target: float = 0.06
    eta_theta: float = 0.001
    alpha_r_bar: float = 0.05

    # Bounded real synaptic sprouting (P0-4 true growth ablation)
    growth_enabled: bool = False
    sprout_max_per_cycle: int = 32
    sprout_cap_syn: int = 139_264
    sprout_w_init: float = 0.08

    # On-policy 4-action PBWM (P0-2: MAINTAIN=0, WRITE=1, CLEAR=2, NEUTRAL=3)
    gate_mode: str = "onpolicy_4act_full"  # onpolicy_4act_full | onpolicy_4act_lowdim | onpolicy_4act_lowdim_td
    gate_lowdim: int = 32
    rho_hold: float = 0.995
    rho_clear: float = 0.15
    rho_neutral: float = 0.80
    alpha_wm_write: float = 0.90
    wm_drive_gain: float = 1.45
    eta_gate: float = 0.08
    eta_critic: float = 0.05
    gamma_td: float = 0.96
    lam_td: float = 0.85
    rho_gate_elig: float = 0.94
    gate_temp: float = 1.0

    # Decoding & safety
    id_perm_seed: int | None = None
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
    def n_char_out(self) -> int:
        if self.pop_k == 1:
            return 128
        return int(self.vocab_size * self.pop_k)

    @property
    def n_out_used(self) -> int:
        return int(self.vocab_size * self.pop_k)

    @property
    def n_ctx(self) -> int:
        if self.expand_out_diag:
            return 1708
        fixed = self.n_vis + self.n_char_in + self.n_wm + self.n_ep_pop + self.n_char_out + self.n_act + self.n_inh
        ctx = self.n_base_total - fixed
        if ctx <= 128:
            raise ValueError(f"n_ctx too small ({ctx}) for pop_k={self.pop_k}")
        return ctx

    @property
    def n_total(self) -> int:
        return (
            self.n_vis
            + self.n_char_in
            + self.n_ctx
            + self.n_wm
            + self.n_ep_pop
            + self.n_char_out
            + self.n_act
            + self.n_inh
        )

    @property
    def n_exc(self) -> int:
        return self.n_total - self.n_inh
