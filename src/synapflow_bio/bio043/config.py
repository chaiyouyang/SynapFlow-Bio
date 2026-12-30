"""Configuration for SynapGenesis Bio 0.4.3 (strict Scale S 4,096 neurons, English Only)."""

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
class SynapGenesis043Config:
    """Scale S (4,096 neurons) configuration supporting P0-1..P0-6 clean ablations."""

    seed: int = 301
    device: str = "cuda:0"
    ei_profile: str = "balanced_80_20"
    vocab_size: int = 101
    pop_k: int = 8                      # eq_k8_pop_homeo default from Bio 0.4.2 P0-3

    # Exact 4,096 neuron budget
    n_vis: int = 256
    n_char_in: int = 128
    n_wm_slots: int = 4
    wm_slot_dim: int = 128
    n_ep_pop: int = 512
    n_act: int = 32
    n_base_total: int = 4096
    n_synapses_init: int = 131_072      # Group B sets 133_760 for exact parameter-matched static control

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

    # E/I balance
    w_exc_base: float = 0.34
    g_inh: float = 1.0
    w_max: float = 4.0
    ext_gain: float = 1.0
    bg_noise_std: float = 0.025
    bg_drive: float = 0.24
    kappa_nmda: float = 3.0
    kappa_inh: float = 6.0
    char_drive_gain: float = 1.65

    # P0-1 representation de-collapse mechanisms
    use_ctx_sparse_comp: bool = False   # delayed d=1 lateral basket inhibition inside P_ctx
    w_ctx_comp: float = 0.015
    use_ctx_decorr: bool = False        # local anti-Hebbian excess-coactivation depression on ctx->ctx
    eta_decorr: float = 0.008
    use_ctx_fast_slow: bool = False     # split P_ctx into fast (tau 1.5..5) and slow (tau 18..64) pools

    # Output homeostasis (eq_k8_pop_homeo baseline)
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

    # P0-3 sprouting controls
    sprout_max_per_cycle: int = 16
    sprout_cap_syn: int = 133_760
    sprout_w_init: float = 0.08
    theta_sprout: float = 0.04          # local unsupervised P_ctx error pressure threshold

    # P0-2 curriculum PBWM (on-policy 4-action + entropy reg + salience modulation)
    gate_lowdim: int = 32
    rho_hold: float = 0.995
    rho_clear: float = 0.15
    rho_neutral: float = 0.80
    alpha_wm_write: float = 0.92
    wm_drive_gain: float = 1.50
    eta_gate: float = 0.08
    eta_critic: float = 0.06
    beta_ent: float = 0.03
    use_salience_elig: bool = True
    rho_gate_elig: float = 0.94
    gamma_td: float = 0.96
    lam_td: float = 0.85

    # Safety & decoding
    max_gen_len: int = 24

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
