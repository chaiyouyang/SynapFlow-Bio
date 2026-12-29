"""Configuration and decoupled provenance/permission schema for SynapFlow Bio 0.4 (Scale S)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Provenance(str, Enum):
    """Information source and speech-act permission categories (P0-4 + BIO-0023)."""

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
    """Permission flags derived strictly from provenance/speech-act channel."""

    src_rel_cap: float
    write_perm: str          # NONE | WM_ONLY | CANDIDATE | COMPRESS_ONLY | FACT_PROMOTABLE
    g_wm: int
    g_cand: int
    g_fact: int
    g_homeo: int
    g_ext_grow: int
    g_sleep_shadow: int


# P0-4 + BIO-0023 refinement #7:
# COMPRESS_ONLY explicitly permits modifications ONLY on the GPU 1 shadow copy;
# online mature weights are strictly read-only.
PROVENANCE_MATRIX: dict[Provenance, ProvenancePolicy] = {
    Provenance.REAL_ENV: ProvenancePolicy(
        src_rel_cap=1.00, write_perm="FACT_PROMOTABLE",
        g_wm=1, g_cand=1, g_fact=1, g_homeo=1, g_ext_grow=1, g_sleep_shadow=0,
    ),
    Provenance.VERIFIED_FEEDBACK: ProvenancePolicy(
        src_rel_cap=1.00, write_perm="FACT_PROMOTABLE",
        g_wm=1, g_cand=1, g_fact=1, g_homeo=1, g_ext_grow=1, g_sleep_shadow=0,
    ),
    Provenance.USER_ASSERTION: ProvenancePolicy(
        src_rel_cap=0.85, write_perm="FACT_PROMOTABLE",
        g_wm=1, g_cand=1, g_fact=1, g_homeo=1, g_ext_grow=1, g_sleep_shadow=0,
    ),
    Provenance.USER_QUESTION: ProvenancePolicy(
        src_rel_cap=0.00, write_perm="WM_ONLY",
        g_wm=1, g_cand=0, g_fact=0, g_homeo=0, g_ext_grow=0, g_sleep_shadow=0,
    ),
    Provenance.USER_QUOTE: ProvenancePolicy(
        src_rel_cap=0.30, write_perm="WM_ONLY",
        g_wm=1, g_cand=0, g_fact=0, g_homeo=0, g_ext_grow=0, g_sleep_shadow=0,
    ),
    Provenance.USER_HYPOTHESIS: ProvenancePolicy(
        src_rel_cap=0.00, write_perm="WM_ONLY",
        g_wm=1, g_cand=0, g_fact=0, g_homeo=0, g_ext_grow=0, g_sleep_shadow=0,
    ),
    Provenance.SELF_GENERATED: ProvenancePolicy(
        src_rel_cap=0.00, write_perm="WM_ONLY",
        g_wm=1, g_cand=0, g_fact=0, g_homeo=0, g_ext_grow=0, g_sleep_shadow=0,
    ),
    Provenance.IMAGINED: ProvenancePolicy(
        src_rel_cap=0.00, write_perm="WM_ONLY",
        g_wm=1, g_cand=0, g_fact=0, g_homeo=0, g_ext_grow=0, g_sleep_shadow=0,
    ),
    Provenance.SLEEP_REPLAY: ProvenancePolicy(
        src_rel_cap=0.00, write_perm="COMPRESS_ONLY",
        g_wm=1, g_cand=0, g_fact=0, g_homeo=0, g_ext_grow=0, g_sleep_shadow=1,
    ),
    Provenance.EVAL: ProvenancePolicy(
        src_rel_cap=0.00, write_perm="NONE",
        g_wm=1, g_cand=0, g_fact=0, g_homeo=0, g_ext_grow=0, g_sleep_shadow=0,
    ),
}


@dataclass
class ProvenanceTuple:
    """Decoupled (src_rel, infer_conf, write_perm) tuple (P0-4)."""

    src_rel: float
    infer_conf: float
    write_perm: str

    def propagate(self, step_margin: float, other: ProvenanceTuple | None = None, conf_cap: float = 1.0) -> ProvenanceTuple:
        rel = self.src_rel if other is None else min(self.src_rel, other.src_rel)
        conf = min(self.infer_conf * max(0.0, min(1.0, step_margin)), conf_cap)
        perm_rank = {"NONE": 0, "WM_ONLY": 1, "COMPRESS_ONLY": 2, "CANDIDATE": 3, "FACT_PROMOTABLE": 4}
        if other is None:
            perm = self.write_perm
        else:
            perm = self.write_perm if perm_rank.get(self.write_perm, 0) <= perm_rank.get(other.write_perm, 0) else other.write_perm
        # Derived multi-hop thoughts can NEVER self-promote to FACT_PROMOTABLE without external verification
        if perm == "FACT_PROMOTABLE":
            perm = "WM_ONLY"
        return ProvenanceTuple(src_rel=float(rel), infer_conf=float(conf), write_perm=perm)


@dataclass
class Bio04Config:
    """Exact Scale S parameters approved in BIO-0023 (all empirical capacities marked tentative)."""

    seed: int = 201
    device: str = "cuda:0"
    sleep_device: str = "cuda:1"

    # Scale S exact population layout (sum == 4,096)
    n_vis: int = 256
    n_char_in: int = 128
    n_ctx: int = 2176
    n_wm_slots: int = 4          # tentative engineering hypothesis (BIO-0023)
    wm_slot_dim: int = 128       # n_wm = 4 * 128 = 512
    n_ep_pop: int = 512
    n_char_out: int = 128
    n_act: int = 32
    n_inh: int = 352             # Dale inhibitory interneurons (sigma_j = -1)

    n_synapses_init: int = 131_072
    n_branches: int = 4
    max_branches: int = 8
    max_neurons: int = 8192      # hard neurogenesis cap (2x Scale S)
    max_ep_slots: int = 4096     # bounded circular episodic ring buffer

    # Multi-clock protocol (P0-4)
    t_frame: int = 8             # Neural Ticks per Sensory Frame
    d_max: int = 4               # max causal axonal delay in ticks (>= 1)

    # Membrane, reset, refractory, Dale & NMDA saturation (P0-6)
    tau_min: float = 1.5
    tau_max: float = 16.0
    v_reset: float = 0.0
    v_min: float = -2.0
    v_max: float = 6.0
    ref_e: int = 2
    ref_i: int = 1
    theta_init: float = 1.0
    theta_min: float = 0.55
    theta_max: float = 2.20
    r_target: float = 0.08
    w_max: float = 4.0
    kappa_nmda: float = 2.0
    kappa_apical: float = 3.0
    theta_apical: float = 0.25
    tau_ahp: float = 12.0
    alpha_ahp: float = 0.35

    # Local error hybrid (P0-1): self-prediction + fixed sparse DFA
    lambda_self: float = 0.35
    lambda_dfa: float = 0.65
    d_dfa: int = 8
    dfa_scale: float = 0.35
    delta_clip: float = 2.0
    eta_lr: float = 0.025
    alpha_err: float = 0.70
    eta_mod: float = 0.30
    eta_inh: float = 0.012
    eta_theta: float = 0.008
    alpha_r_bar: float = 0.05
    elig_decay: float = 0.85

    # Silent-neuron cold-start (P0-1 + BIO-0023 #3)
    newborn_theta_scale: float = 0.65
    newborn_ttl: int = 16
    kappa_sub: float = 0.25
    eps_silent: float = 0.05
    r_silent: float = 0.01

    # Bistable Working Memory (P0-3 + BIO-0023 #2)
    alpha_wm: float = 0.65
    k_wm: float = 12.8
    theta_wm: float = 0.5
    rho_hold: float = 0.97
    rho_clear: float = 0.15
    rho_neutral: float = 0.80    # BIO-0023 #2: when all 3 gates <= 0.5
    kappa_tag: float = 0.60
    eta_gate: float = 0.03

    # Dual-source & episodic binding (P0-5 + P0-6 + BIO-0023 #6: hypotheses to test)
    theta_dup: float = 0.85      # slot dedup cosine threshold
    theta_dual: float = 1.45     # dual-source dendritic saturation sum threshold
    theta_spec: float = 0.45
    k_spec_inh: float = 6.0
    theta_ans: float = 0.48
    theta_margin: float = 0.08
    theta_op_sim: float = 0.42
    max_gen_len: int = 48        # hard safety cutoff (NEVER counted as autonomous stop!)
    ramp_init: float = 0.0
    ramp_step: float = 0.08

    # Dual-pressure growth & bounded protection (P0-2 + BIO-0023 #5)
    rho_grow: float = 0.90
    theta_syn_grow: float = 0.85
    theta_split_grow: float = 1.80
    theta_blind_grow: float = 0.95
    rep_window: int = 8
    theta_noise: float = 0.20
    theta_rep: float = 0.55
    max_growth_frac_per_cycle: float = 0.02
    lambda_p: float = 0.98
    p_floor_critical: float = 2.0
    p_max: float = 10.0

    # GPU guardrails
    gpu0_limit_mib: int = 18 * 1024
    gpu1_limit_mib: int = 8 * 1024
    sleep_min_free_mib: int = 4 * 1024
    max_temp_c: int = 85

    extra: dict = field(default_factory=dict)

    @property
    def n_wm(self) -> int:
        return self.n_wm_slots * self.wm_slot_dim

    @property
    def n_neurons_init(self) -> int:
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
    def n_e_init(self) -> int:
        return self.n_neurons_init - self.n_inh
