"""Configuration for SynapGenesis Bio 0.5 (Candidate C, Spec-RC1 / BIO-0057)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Bio05Config:
    """Formal configuration aligned with docs/architecture/SynapFlow-Bio-0.5-Spec.md."""

    seed: int = 201
    device: str = "cuda:0"

    # Slow cortex dimensions (aligned with SynapGenesis047Config)
    vocab_size: int = 101
    pop_k: int = 8
    n_char_in: int = 128
    n_ctx_fast: int = 514
    n_ctx_slow: int = 514
    n_wm: int = 512
    n_ep_pop: int = 512
    n_vis: int = 256
    n_act: int = 32
    n_cortex_total: int = 4096
    n_base_synapses: int = 131_072

    # Hippocampal sparse index pool H_idx
    n_idx: int = 8192
    k_target: int = 16
    fan_in_k: int = 32
    fan_in_sal: int = 18
    fan_in_frame: int = 10
    fan_in_time: int = 4
    d_time: int = 64
    n_hip_inh: int = 128  # real GABAergic interneuron pool matching P_hip_val (128)

    # Clock mapping (BIO-0057 Fix #1):
    # T_frame = 12 cortex ticks:
    #   Ticks 1..5 : ENC half-window (compute causal error, surprise P(t), 2x2 write using h_prev or h_new)
    #   Tick  6    : RET burst sub-clock (run T_hip=8 micro-steps inside tick 6, emit h(t))
    #                enqueue W^{V,E} (delay=2 -> tick 8) & W^{H->I} (delay=1 -> P_hip_inh tick 7 -> -g delay=1 -> tick 8)
    #   Ticks 7..12: RET integration window (tick 8 aligned E/I arrives at P_hip_val -> W_{hip->ctx} -> P_char_out)
    t_frame: int = 12
    t_enc_end: int = 5
    t_hip_burst_tick: int = 6
    t_hip: int = 8
    delay_exc: int = 2
    delay_h2i: int = 1
    delay_i2v: int = 1

    # Key pooling & gating
    key_mode: str = "dual_surprisal"  # naive_decay | surprisal_gated | dual_surprisal | dual_fixed_decay
    lambda_sal: float = 0.92
    lambda_frame: float = 0.55
    lambda_time: float = 0.995
    gamma_frame: float = 0.65
    gamma_time: float = 0.35
    alpha_max: float = 0.55
    beta_surprisal: float = 2.0
    tau_surprisal: float = 0.35
    beta_sent_base: float = 0.85

    # LIF-WTA dynamics (no forced exact k!)
    competition_mode: str = "lif_wta"  # lif_wta | continuous_topk
    gamma_v: float = 0.72
    beta_i: float = 0.65
    g_wta: float = 1.15
    theta_init: float = 0.67
    theta_min: float = 0.15
    theta_max: float = 2.50
    b_new: float = 0.18
    age_decay: float = 0.45
    delta_theta_use: float = 0.08
    gamma_theta_relax: float = 0.005
    delta_theta_mis: float = 1.50
    theta_oja_homeo: float = 0.22  # intrinsic excitability homeostasis countering Oja drive jump (0.5->0.99)
    novelty_dormant_boost: float = 0.06  # transient Lisman-Grace boost on Dormant during mismatch re-recruit

    # Plasticity: Activation-energy normalized Delta-BTSP + Dale push-pull + CM subtraction
    use_energy_norm: bool = True
    eps_act: float = 1e-4
    eta_v_imm: float = 0.75
    eta_v_mat: float = 0.02
    alpha_ltp: float = 1.0
    alpha_ltd: float = 0.65
    gamma_cm: float = 0.50
    w_v_max: float = 3.0
    delta_w_clip: float = 0.85
    g_hip_inh: float = 1.0
    use_push_pull: bool = True
    use_cm_prune: bool = True

    # Surprise plateau P(t)
    beta_p: float = 4.0
    tau_p: float = 0.45

    # Key prototype alignment (sparse Oja on existing W^K)
    plastic_wk: bool = True
    eta_k_imm: float = 0.85
    eta_k_mat: float = 0.05

    # 2x2 reuse / coexistence state machine
    kappa_m: float = 0.35
    mu0_baseline: float = 0.20
    tau_cue_familiar: float = 0.30
    tau_agree: float = 0.55
    mature_uses: int = 2
    enable_coexistence: bool = True

    # Recycling
    recycle_occupancy: float = 0.85
    recycle_frac: float = 0.10
    recency_tau: float = 250.0

    # Cortical readout integration W_{hip->ctx} (514 x 128)
    eta_hc: float = 0.06
    lambda_z_hip: float = 0.5
    ret_gain: float = 2.0
    readout_mode: str = "cortical_128"  # cortical_128 | diag_808
    use_provenance_gate: bool = False  # False => autonomous_no_provenance; True => external_supervision_control

    @property
    def n_char_out(self) -> int:
        return int(self.vocab_size * self.pop_k)

    @property
    def n_ctx(self) -> int:
        return int(self.n_ctx_fast + self.n_ctx_slow)

    @property
    def d_key(self) -> int:
        return int(self.n_ctx_slow + self.n_ctx_fast + self.d_time)

    @property
    def tau_e2(self) -> float:
        return 1.0 / (2.0 * max(1, self.k_target))

    def validate(self) -> None:
        if self.fan_in_sal + self.fan_in_frame + self.fan_in_time != self.fan_in_k:
            raise ValueError(
                f"fan_in split ({self.fan_in_sal}+{self.fan_in_frame}+{self.fan_in_time}) != fan_in_k ({self.fan_in_k})"
            )
        if self.delay_h2i + self.delay_i2v != self.delay_exc:
            raise ValueError("Disynaptic inhibition delay (h2i+i2v) must equal excitatory delay_exc")
        if self.t_hip_burst_tick + self.delay_exc > self.t_frame:
            raise ValueError("Hippocampal signal must arrive at P_hip_val within T_frame")


def matched_budget_summary(cfg: Bio05Config) -> dict[str, int]:
    """Exact-to-the-synapse parameter ledger matching Spec §9–§10."""
    n_wk = cfg.n_idx * cfg.fan_in_k
    v_dim = cfg.n_char_out if cfg.readout_mode == "diag_808" else cfg.n_char_in
    n_wv_dale = 2 * cfg.n_idx * v_dim
    n_h2c = 0 if cfg.readout_mode == "diag_808" else (cfg.n_ctx_fast * cfg.n_char_in)
    n_inh_fix = v_dim
    plastic = (n_wk if cfg.plastic_wk else 0) + n_wv_dale + n_h2c
    fixed = (0 if cfg.plastic_wk else n_wk) + n_inh_fix
    total_neurons = cfg.n_cortex_total + cfg.n_idx + v_dim
    return {
        "n_cortex_total": cfg.n_cortex_total,
        "n_idx": cfg.n_idx,
        "n_hip_inh": v_dim,
        "total_neurons": total_neurons,
        "n_wk": n_wk,
        "n_wv_dale": n_wv_dale,
        "n_h2c": n_h2c,
        "n_inh_fixed": n_inh_fix,
        "plastic_fast_params": plastic,
        "fixed_added_params": fixed,
        "total_added_params": plastic + fixed,
        "total_synapses_with_base": cfg.n_base_synapses + plastic + fixed,
    }
