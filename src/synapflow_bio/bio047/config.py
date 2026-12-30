"""Configuration for SynapGenesis Bio 0.4.7 (Scale S 4,096 neurons, 131,072 base synapses, English Only, BIO-0046 / BIO-0047)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

REGION_NAMES: tuple[str, ...] = ("P_ctx_fast", "P_ctx_slow", "P_wm", "P_ep", "P_char_out")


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
class SynapGenesis047Config:
    """Scale S (4,096 neurons, 131,072 base synapses) config for Bio 0.4.7."""

    seed: int = 201
    device: str = "cuda:0"
    ei_profile: str = "balanced_80_20"
    vocab_size: int = 101
    pop_k: int = 8

    # Exact 4,096 neuron budget
    n_vis: int = 256
    n_char_in: int = 128
    n_wm_slots: int = 4
    wm_slot_dim: int = 128
    n_ep_pop: int = 512
    n_act: int = 32
    n_base_total: int = 4096
    n_synapses_init: int = 131_072

    # Multi-clock & delay
    t_frame: int = 12
    d_max: int = 4

    # Membrane dynamics
    tau_min: float = 2.0
    tau_max: float = 36.0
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

    # E/I balance & baseline background current
    w_exc_base: float = 0.34
    g_inh: float = 1.0
    w_max: float = 4.0
    ext_gain: float = 1.0
    bg_noise_std: float = 0.025
    bg_drive: float = 0.0
    kappa_nmda: float = 3.0
    kappa_inh: float = 6.0
    char_drive_gain: float = 1.65

    # Region-adaptive slow excitability b_R
    region_bg_mode: str = "global_zero"     # global_zero | global_low | region_fixed | region_adaptive
    global_low_bg: float = 0.03
    adapt_char_out_bg: bool = True
    use_theta_homeo: bool = True
    theta_align_region_targets: bool = True
    eta_b: float = 0.005
    b_max: float = 0.20
    alpha_r_region: float = 0.05
    r_target_ctx_fast: float = 0.025
    r_target_ctx_slow: float = 0.020
    r_target_wm: float = 0.030
    r_target_ep: float = 0.030
    r_target_char_out: float = 0.040
    region_fixed_bg_ctx_fast: float = 0.02
    region_fixed_bg_ctx_slow: float = 0.02
    region_fixed_bg_wm: float = 0.04
    region_fixed_bg_ep: float = 0.08
    region_fixed_bg_char_out: float = 0.00

    # Representation & readout switches
    use_ctx_sparse_comp: bool = True
    w_ctx_comp: float = 0.015
    use_ctx_decorr: bool = True
    eta_decorr: float = 0.008
    use_ctx_fast_slow: bool = True
    use_pre_centered_elig: bool = True
    alpha_z_bar: float = 0.05
    use_ff_dc_cancel: bool = False
    alpha_ff_dc: float = 0.85

    # Output homeostasis
    use_out_homeo: bool = True
    eta_out_homeo: float = 0.012
    r_out_target: float = 0.04
    use_out_bias: bool = True
    center_out_bias: bool = True
    out_bias_clip: float = 0.60

    # SynapGenesis local eligibility traces (zero BPTT)
    rho_z: float = 0.72
    rho_elig: float = 0.86
    gamma_pd: float = 0.35
    v_scale_pd: float = 1.0
    eta_readout: float = 0.28
    eta_hidden: float = 0.055
    eta_inh: float = 0.014
    lambda_self: float = 0.35
    lambda_dfa: float = 0.65
    dfa_scale: float = 0.45
    temp_sm: float = 2.2
    delta_clip: float = 2.0
    r_target: float = 0.06
    eta_theta: float = 0.001
    alpha_r_bar: float = 0.05

    # Bio 0.4.7 Fast Hebbian Associative Binding (BIO-0047 §1)
    # W_eff = clip(W_long + gamma_h * H_fast, 0, w_max) on masked synapses only; W_long immutable.
    fast_hebbian_mode: str = "off"          # off | synchronous | delayed | shuffled_pretrace | frozen_random
    fast_hebbian_scope: str = "c2o_only"    # c2o_only (24,240 syn) | ctx_rec_plus_c2o
    fast_write_phase: str = "input_only"    # input_only | input_and_gen | frozen_gen
    gamma_h: float = 1.0
    rho_h: float = 0.96
    eta_h: float = 0.45
    h_max: float = 1.80
    lam_z_fast: float = 0.88
    alpha_r_fast: float = 0.05
    frozen_random_h_rms: float = 0.15

    # Bio 0.4.7 Scheduled Local Rollout (zero BPTT)
    multistep_rollout_prob: float = 0.0

    # Stage 2 WM parameters (kept for parity & ablation)
    wm_arch: str = "indep_4x128"
    wm_policy_mode: str = "no_wm"
    wm_content_mode: str = "internal_repr"
    wm_gain_mode: str = "fixed"
    wm_alpha_init: float = 1.50
    wm_alpha_max: float = 2.50
    eta_wm_alpha: float = 0.06
    gate_lowdim: int = 32
    b_wm_density: float = 0.25
    b_wm_scale: float = 0.45
    eta_wm_soft: float = 0.08
    rho_gate_elig: float = 0.94
    wm_comp_temp: float = 0.50
    gate_init_bias: float = -1.2
    rho_hold: float = 0.995
    rho_clear: float = 0.15
    rho_neutral: float = 0.80
    alpha_wm_write: float = 0.92
    eta_gate: float = 0.08
    eta_critic: float = 0.06
    gate_temp: float = 1.0
    gamma_td: float = 0.96
    lam_td: float = 0.85

    # Stage 1/4: P_ep & multi-step attractor-chain sleep (BIO-0047 §4)
    ep_encode_mode: str = "centered_topk"
    ep_direct_synapses: int = 0
    ep_extra_bg: float = 0.06
    ep_settle_frames: int = 0
    ep_min_valid_coverage: float = 0.90
    alpha_ep_bar: float = 0.08
    ep_comp_beta: float = 0.65
    ep_cue_k: int = 16
    ep_cue_max: int = 32
    ep_cue_drive_gain: float = 2.0
    sleep_noise_mult: float = 1.5
    sleep_min_margin: float = 1.5
    eta_sleep_consolidate: float = 0.06
    sleep_k_steps: int = 1

    # Safety & decoding
    max_gen_len: int = 24

    def region_target_rates(self) -> tuple[float, float, float, float, float]:
        return (
            float(self.r_target_ctx_fast),
            float(self.r_target_ctx_slow),
            float(self.r_target_wm),
            float(self.r_target_ep),
            float(self.r_target_char_out),
        )

    def region_fixed_bg_values(self) -> tuple[float, float, float, float, float]:
        return (
            float(self.region_fixed_bg_ctx_fast),
            float(self.region_fixed_bg_ctx_slow),
            float(self.region_fixed_bg_wm),
            float(self.region_fixed_bg_ep),
            float(self.region_fixed_bg_char_out),
        )

    @property
    def n_wm(self) -> int:
        return self.n_wm_slots * self.wm_slot_dim

    @property
    def n_inh(self) -> int:
        return 820 if self.ei_profile == "balanced_80_20" else 352

    @property
    def n_char_out(self) -> int:
        return 128 if self.pop_k == 1 else int(self.vocab_size * self.pop_k)

    @property
    def n_out_used(self) -> int:
        return int(self.vocab_size * self.pop_k)

    @property
    def n_ctx(self) -> int:
        fixed = self.n_vis + self.n_char_in + self.n_wm + self.n_ep_pop + self.n_char_out + self.n_act + self.n_inh
        return self.n_base_total - fixed

    @property
    def n_total(self) -> int:
        return self.n_base_total

    @property
    def n_exc(self) -> int:
        return self.n_total - self.n_inh
