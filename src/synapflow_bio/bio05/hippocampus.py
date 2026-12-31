"""Hippocampal Sparse Index Pool (Candidate C: FlyHash/DG LIF-WTA + Dale Push-Pull Delta-BTSP)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import Bio05Config

STAGE_DORMANT = 0
STAGE_IMMATURE = 1
STAGE_MATURE = 2


@dataclass
class HipStepTelemetry:
    k_act: int
    s_write: float
    mu_key: float
    s_cons: float
    s_cue: float
    p_plateau: float
    s_norm: float
    action: str  # "none" | "recruit" | "reuse" | "coexist_recruit" | "skip_empty"
    alpha_key: float
    n_recycled: int
    mean_net_norm: float
    mean_cm_norm: float
    w_v_e_min: float
    w_h2i_min: float
    used_mismatch_re_recruit: bool


class HippocampalIndexPool05:
    """Fixed-capacity GPU sparse episodic index pool with true LIF-WTA & Dale push-pull plasticity.

    Implements BIO-0057 mandatory fixes:
      1. Explicit clock mapping: T_hip=8 micro-steps execute inside RET tick 6;
         W^{V,E} (delay=2) and W^{H->I}(delay=1) -> P_hip_inh -> -g_inh(delay=1) converge at tick 8.
      2. Mismatch re-recruitment: protects original Mature indices (zero overwrite),
         applies transient delta_theta_mis, re-runs LIF-WTA to get h_new, and writes STRICTLY with h_new.
      3. Strict separation of long-term frozen state vs intra-episode transient episodic state.
    """

    def __init__(self, cfg: Bio05Config, device: torch.device | str | None = None) -> None:
        cfg.validate()
        self.cfg = cfg
        self.device = torch.device(device or cfg.device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(cfg.seed) + 5000)

        self.v_dim = cfg.n_char_out if cfg.readout_mode == "diag_808" else cfg.n_char_in
        self.step_counter = 0

        # Build sparse FlyHash/DG fan-in indices with exact 18/10/4 channel split
        self.k_src_idx = self._build_channel_fan_in()  # (N_idx, fan_in_k) int64
        self._init_wk_weights()

        # True Dale non-negative value pathways:
        #   W_v_e  : H_idx -> P_hip_val (delay=2)
        #   W_h2i  : H_idx -> P_hip_inh (delay=1) -> fixed -g_hip_inh (delay=1) -> P_hip_val
        self.w_v_e = torch.zeros((cfg.n_idx, self.v_dim), device=self.device, dtype=torch.float32)
        self.w_h2i = torch.zeros((cfg.n_idx, self.v_dim), device=self.device, dtype=torch.float32)

        # Per-neuron lifecycle & homeostatic state (fixed shape, zero dynamic reallocation)
        self.stage = torch.full((cfg.n_idx,), STAGE_DORMANT, device=self.device, dtype=torch.int8)
        self.use_count = torch.zeros(cfg.n_idx, device=self.device, dtype=torch.int32)
        self.age = torch.zeros(cfg.n_idx, device=self.device, dtype=torch.float32)
        self.t_last = torch.full((cfg.n_idx,), -10000, device=self.device, dtype=torch.int32)
        self.sleep_mark = torch.zeros(cfg.n_idx, device=self.device, dtype=torch.float32)
        self.theta = torch.full((cfg.n_idx,), cfg.theta_init, device=self.device, dtype=torch.float32)
        self.b_age = torch.full((cfg.n_idx,), cfg.b_new, device=self.device, dtype=torch.float32)

        # Key channel states & adaptive surprisal baseline
        self.c_sal = torch.zeros(cfg.n_ctx_slow, device=self.device, dtype=torch.float32)
        self.c_sal_bar = torch.zeros(cfg.n_ctx_slow, device=self.device, dtype=torch.float32)
        self.c_frame = torch.zeros(cfg.n_ctx_fast, device=self.device, dtype=torch.float32)
        self.c_frame_bar = torch.zeros(cfg.n_ctx_fast, device=self.device, dtype=torch.float32)
        self.c_time = self._sample_unit_time_vec()
        self.s_prev = 0.0
        self.s_sent_bar = 2.0

        # Last-frame retrieval buffers (for causal clock-aligned delivery & next ENC write)
        self.h_prev = torch.zeros(cfg.n_idx, device=self.device, dtype=torch.float32)
        self.h_prev_norm = torch.zeros(cfg.n_idx, device=self.device, dtype=torch.float32)
        self.last_c_key = torch.zeros(cfg.d_key, device=self.device, dtype=torch.float32)
        self.last_v_hat = torch.zeros(self.v_dim, device=self.device, dtype=torch.float32)
        self.last_s_write = 0.0
        self.last_mu_key = 0.0
        self.last_k_act = 0
        self.last_alpha_key = 0.0

        # Delay line queues for explicit clock mapping (ticks 6->7->8)
        self._exc_delay_val = torch.zeros(self.v_dim, device=self.device, dtype=torch.float32)
        self._inh_interneuron_in = torch.zeros(self.v_dim, device=self.device, dtype=torch.float32)
        self._inh_interneuron_state = torch.zeros(self.v_dim, device=self.device, dtype=torch.float32)

        # Save initial random W^K for deterministic episode reset when desired
        self._w_k_init = self.w_k.clone()

    def _build_channel_fan_in(self) -> torch.Tensor:
        c = self.cfg
        off_sal = 0
        off_frm = c.n_ctx_slow
        off_time = c.n_ctx_slow + c.n_ctx_fast
        parts = []
        if c.fan_in_sal > 0:
            s_idx = torch.randint(
                off_sal, off_sal + c.n_ctx_slow, (c.n_idx, c.fan_in_sal), generator=self.gen, device=self.device
            )
            parts.append(s_idx)
        if c.fan_in_frame > 0:
            f_idx = torch.randint(
                off_frm, off_frm + c.n_ctx_fast, (c.n_idx, c.fan_in_frame), generator=self.gen, device=self.device
            )
            parts.append(f_idx)
        if c.fan_in_time > 0:
            t_idx = torch.randint(
                off_time, off_time + c.d_time, (c.n_idx, c.fan_in_time), generator=self.gen, device=self.device
            )
            parts.append(t_idx)
        return torch.cat(parts, dim=1)

    def _init_wk_weights(self) -> None:
        raw = torch.randn((self.cfg.n_idx, self.cfg.fan_in_k), generator=self.gen, device=self.device)
        self.w_k = raw / (raw.norm(dim=1, keepdim=True) + 1e-8)

    def _sample_unit_time_vec(self) -> torch.Tensor:
        v = torch.randn(self.cfg.d_time, generator=self.gen, device=self.device)
        return v / (v.norm() + 1e-8)

    @torch.no_grad()
    def reset_episodic_transient(self, reset_wk_to_init: bool = True, reset_keys: bool = True) -> None:
        """Clear ONLY transient intra-episode hippocampal memory between independent scenarios."""
        self.w_v_e.zero_()
        self.w_h2i.zero_()
        self.stage.fill_(STAGE_DORMANT)
        self.use_count.zero_()
        self.age.zero_()
        self.t_last.fill_(-10000)
        self.sleep_mark.zero_()
        self.theta.fill_(self.cfg.theta_init)
        self.b_age.fill_(self.cfg.b_new)
        if reset_wk_to_init:
            self.w_k.copy_(self._w_k_init)
        self.h_prev.zero_()
        self.h_prev_norm.zero_()
        self.last_v_hat.zero_()
        self.last_s_write = 0.0
        self.last_mu_key = 0.0
        self.last_k_act = 0
        self._exc_delay_val.zero_()
        self._inh_interneuron_in.zero_()
        self._inh_interneuron_state.zero_()
        self.step_counter = 0
        if reset_keys:
            self.reset_key_context(new_time=True)

    @torch.no_grad()
    def reset_key_context(self, new_time: bool = False) -> None:
        """Reset sentence/prompt context traces while KEEPING stored episodic W^K/W^V memories."""
        self.c_sal_bar.zero_()
        self.c_frame_bar.zero_()
        self.last_c_key.zero_()
        self.last_k_act = 0
        self.last_s_write = self.last_mu_key = self.last_alpha_key = 0.0
        self.c_sal.zero_()
        self.c_frame.zero_()
        self.s_prev = 0.0
        self.s_sent_bar = 2.0
        self.h_prev.zero_()
        self.h_prev_norm.zero_()
        self.last_v_hat.zero_()
        self._exc_delay_val.zero_()
        self._inh_interneuron_in.zero_()
        self._inh_interneuron_state.zero_()
        if new_time:
            self.c_time = self._sample_unit_time_vec()

    @torch.no_grad()
    def drift_time_context(self, steps: int = 1) -> None:
        """Slow random-walk drift of cortical temporal context (zero artificial version counters)."""
        lam = float(self.cfg.lambda_time)
        scale = math.sqrt(max(0.0, 1.0 - lam * lam))
        for _ in range(max(1, int(steps))):
            noise = torch.randn(self.cfg.d_time, generator=self.gen, device=self.device)
            noise = noise / (noise.norm() + 1e-8)
            v = lam * self.c_time + scale * noise * math.sqrt(float(self.cfg.d_time)) * 0.25
            self.c_time = v / (v.norm() + 1e-8)

    @torch.no_grad()
    def update_key_context(
        self,
        s_ctx_slow: torch.Tensor,
        s_ctx_fast: torch.Tensor,
        surprisal_t: float,
        drift_time: bool = True,
    ) -> torch.Tensor:
        """Update dual-channel + temporal context key c_key(t) with bounded smoothed surprisal gate."""
        c = self.cfg
        s_t = float(max(0.0, surprisal_t))
        s_smooth = 0.6 * s_t + 0.4 * self.s_prev
        s_rel = s_smooth - self.s_sent_bar
        self.s_sent_bar = c.beta_sent_base * self.s_sent_bar + (1.0 - c.beta_sent_base) * s_t
        self.s_prev = s_t

        if c.key_mode == "naive_decay":
            alpha_k = 0.35
            self.c_sal = c.lambda_frame * self.c_sal + (1.0 - c.lambda_frame) * s_ctx_slow
            self.c_frame = c.lambda_frame * self.c_frame + (1.0 - c.lambda_frame) * s_ctx_fast
        elif c.key_mode == "dual_fixed_decay":
            alpha_k = 0.20
            self.c_sal = (1.0 - alpha_k) * c.lambda_sal * self.c_sal + alpha_k * s_ctx_slow
            self.c_frame = c.lambda_frame * self.c_frame + (1.0 - c.lambda_frame) * s_ctx_fast
        elif c.key_mode == "surprisal_gated":
            alpha_k = c.alpha_max / (1.0 + math.exp(-c.beta_surprisal * (s_rel - c.tau_surprisal)))
            self.c_sal = (1.0 - alpha_k) * c.lambda_sal * self.c_sal + alpha_k * s_ctx_slow
            self.c_frame = self.c_sal.clone()
        else:  # dual_surprisal (official)
            alpha_k = c.alpha_max / (1.0 + math.exp(-c.beta_surprisal * (s_rel - c.tau_surprisal)))
            self.c_sal = (1.0 - alpha_k) * c.lambda_sal * self.c_sal + alpha_k * s_ctx_slow
            self.c_frame = c.lambda_frame * self.c_frame + (1.0 - c.lambda_frame) * s_ctx_fast

        self.last_alpha_key = float(alpha_k)
        # Running mean-centering (removes DC bias)
        self.c_sal_bar = 0.99 * self.c_sal_bar + 0.01 * self.c_sal
        self.c_frame_bar = 0.99 * self.c_frame_bar + 0.01 * self.c_frame
        if drift_time:
            self.drift_time_context(1)

        sal_c = self.c_sal - self.c_sal_bar
        sal_c = sal_c / (sal_c.norm() + 1e-6)
        frm_c = self.c_frame - self.c_frame_bar
        frm_c = frm_c / (frm_c.norm() + 1e-6)

        c_key = torch.cat([sal_c, c.gamma_frame * frm_c, c.gamma_time * self.c_time], dim=0)
        c_key = c_key / (c_key.norm() + 1e-8)
        self.last_c_key.copy_(c_key)
        return c_key

    @torch.no_grad()
    def run_competition(
        self,
        c_key: torch.Tensor,
        theta_mis_override: torch.Tensor | None = None,
        mode_override: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Run T_hip=8 micro-steps of LIF-WTA (inside RET tick 6) or continuous_topk diagnostic.

        Never forces exactly k spikes: allows >k, <k, 0, and natural tie co-firing.
        """
        c = self.cfg
        mode = mode_override or c.competition_mode
        # Gather 32-dim sparse receptive field projection per H_idx unit (divisive dendritic norm -> [-1, 1])
        x_local = c_key[self.k_src_idx]  # (N_idx, fan_in_k)
        x_norm = x_local.norm(dim=1, keepdim=True)
        x_unit = torch.where(x_norm > 1e-6, x_local / (x_norm + 1e-8), torch.zeros_like(x_local))
        drive = (self.w_k * x_unit).sum(dim=1)  # (N_idx,) in [-1, 1], exact prototype match => 1.0

        # Intrinsic excitability homeostasis on Oja-aligned units (BIO-0059 Fix #2):
        # prevents aligned neurons (drive ~0.99 vs random ~0.50) from simultaneously bursting >k on tick 1.
        theta_eff = self.theta.clone()
        if c.plastic_wk and c.theta_oja_homeo > 0.0:
            aligned_mask = self.stage != STAGE_DORMANT
            theta_eff = torch.where(aligned_mask, theta_eff + c.theta_oja_homeo, theta_eff)
        if theta_mis_override is not None:
            theta_eff = theta_eff + theta_mis_override

        if mode == "continuous_topk":
            score = torch.relu(drive + self.b_age - theta_eff)
            k = min(c.k_target, c.n_idx)
            vals, idx = torch.topk(score, k=k)
            h = torch.zeros(c.n_idx, device=self.device, dtype=torch.float32)
            h[idx] = vals
        else:
            # Realistic LIF-WTA over T_hip=8 micro-steps with 1-micro-step feedback delay I_wta
            v = torch.zeros(c.n_idx, device=self.device, dtype=torch.float32)
            h = torch.zeros(c.n_idx, device=self.device, dtype=torch.float32)
            ref = torch.zeros(c.n_idx, device=self.device, dtype=torch.int8)
            i_wta = 0.0
            for tau in range(1, c.t_hip + 1):
                u = drive + self.b_age - c.g_wta * i_wta - theta_eff
                active = ref == 0
                v = torch.where(active, c.gamma_v * v + u, torch.zeros_like(v))
                z = (v >= 0.0) & active
                # Natural tie/burst co-firing (never prune or pad to exactly k!)
                z_f = z.float()
                weight = float(c.t_hip - tau + 1) / float(c.t_hip)
                h = h + weight * z_f
                v = torch.where(z, torch.zeros_like(v), v)
                ref = torch.clamp(ref - 1, min=0)
                ref = torch.where(z, torch.full_like(ref, 2), ref)
                # 1-micro-step delayed global inhibitory feedback surge
                i_wta = c.beta_i * i_wta + float(z_f.sum().item()) / float(max(1, c.k_target))

        k_act = int((h > 0).sum().item())
        h_sum = float(h.sum().item())
        if h_sum >= c.eps_act:
            h_norm = h / h_sum
        else:
            h_norm = torch.zeros_like(h)
        return h, h_norm, k_act

    @torch.no_grad()
    def enqueue_retrieval_burst_tick6(self, c_key: torch.Tensor, *, retrieve: bool = True) -> tuple[torch.Tensor, int]:
        """BIO-0057 Fix #1: Execute T_hip=8 burst inside RET tick 6 and enqueue delay=2 E/I lines."""
        self.last_c_key.copy_(c_key)
        h, h_norm, k_act = self.run_competition(c_key)
        self.h_prev = h
        self.h_prev_norm = h_norm
        self.last_k_act = k_act
        self.step_counter += 1

        # Address formation remains available for write-only operation and E0.
        # No value matrix or stale delay line may reach the internal probe.
        if not retrieve:
            self.last_s_write = self.last_mu_key = 0.0
            self._exc_delay_val.zero_()
            self._inh_interneuron_in.zero_()
            self._inh_interneuron_state.zero_()
            self.last_v_hat.zero_()
            return h_norm, k_act

        # Compute familiarity BEFORE writing
        s_write, mu_key = self.compute_familiarity(c_key, h_norm)
        self.last_s_write = s_write
        self.last_mu_key = mu_key

        if k_act > 0:
            # Delay=2 excitatory drive directly queued for arrival at tick 8
            self._exc_delay_val = h_norm @ self.w_v_e  # (v_dim,)
            # Delay=1 excitatory drive onto real GABAergic interneurons P_hip_inh (arrives tick 7)
            self._inh_interneuron_in = h_norm @ self.w_h2i  # (v_dim,)
            # Update recency & fatigue threshold slightly on active mature hits? Only on ENC reuse/recruit.
        else:
            self._exc_delay_val.zero_()
            self._inh_interneuron_in.zero_()
        return h_norm, k_act

    @torch.no_grad()
    def step_retrieval_interneuron_tick7(self) -> None:
        """Tick 7: real GABAergic interneuron pool P_hip_inh integrates delay=1 drive from H_idx."""
        self._inh_interneuron_state = torch.relu(self._inh_interneuron_in)

    @torch.no_grad()
    def readout_hip_val_tick8(self) -> torch.Tensor:
        """Tick 8: matched-latency convergence on P_hip_val (E delay=2, I delay=1+1=2)."""
        v_hat = self._exc_delay_val - self.cfg.g_hip_inh * self._inh_interneuron_state
        self.last_v_hat = v_hat
        return v_hat

    @torch.no_grad()
    def compute_familiarity(self, c_key: torch.Tensor, h_norm: torch.Tensor) -> tuple[float, float]:
        """Decomposed non-degenerate familiarity (S_write via M_m^net, mu_key ONLY when plastic_wk=True)."""
        nz = torch.nonzero(h_norm > 0, as_tuple=False).squeeze(-1)
        if nz.numel() == 0:
            return 0.0, 0.0
        w_act = h_norm[nz]
        # Net written support (immune to E/I common-mode saturation!)
        net_vec = self.w_v_e[nz] - self.cfg.g_hip_inh * self.w_h2i[nz]
        m_net = net_vec.norm(dim=1)
        s_write_vec = m_net / (m_net + self.cfg.kappa_m)
        s_write = float((w_act * s_write_vec).sum().item())

        if not self.cfg.plastic_wk:
            # Spec §3.6 / BIO-0055 P0-5: fixed random W^K is NOT a stored prototype!
            mu_key = 0.0
        else:
            x_loc = c_key[self.k_src_idx[nz]]  # (k_act, fan_in_k)
            x_loc = x_loc / (x_loc.norm(dim=1, keepdim=True) + 1e-8)
            cos_sim = (self.w_k[nz] * x_loc).sum(dim=1)
            mu0 = self.cfg.mu0_baseline
            mu_vec = torch.clamp((cos_sim - mu0) / max(1e-6, 1.0 - mu0), 0.0, 1.0)
            # Only units that have left Dormant carry stored prototypes
            is_stored = (self.stage[nz] != STAGE_DORMANT).float()
            mu_key = float((w_act * mu_vec * is_stored).sum().item())
        return s_write, mu_key

    @torch.no_grad()
    def _compute_s_norm(self, h_norm: torch.Tensor) -> float:
        """BIO-0055 P0-1: activation-energy normalization preventing 1/16 shrinkage."""
        if not self.cfg.use_energy_norm:
            return 1.0
        if float(h_norm.sum().item()) < self.cfg.eps_act:
            return 0.0
        e2 = float((h_norm * h_norm).sum().item())
        return 1.0 / max(e2, self.cfg.tau_e2)

    @torch.no_grad()
    def _apply_dale_push_pull_update(
        self,
        nz: torch.Tensor,
        h_weights: torch.Tensor,
        delta: torch.Tensor,
        eta_eff: float,
        s_norm: float,
    ) -> tuple[float, float]:
        """True Dale bidirectional LTP/LTD + common-mode subtraction on active rows ONLY."""
        c = self.cfg
        if nz.numel() == 0 or eta_eff <= 0.0 or s_norm <= 0.0:
            return 0.0, 0.0
        # Outer product: (k_act, v_dim)
        coeff = (eta_eff * s_norm) * h_weights[:, None]
        pos_d = torch.relu(delta)[None, :]
        neg_d = torch.relu(-delta)[None, :]

        if c.use_push_pull:
            d_e = coeff * (c.alpha_ltp * pos_d - c.alpha_ltd * neg_d)
            d_i = coeff * (c.alpha_ltp * neg_d - c.alpha_ltd * pos_d)
        else:
            # Additive ablation (demonstrates E/I co-saturation risk)
            d_e = coeff * pos_d
            d_i = coeff * neg_d

        d_e = torch.clamp(d_e, -c.delta_w_clip, c.delta_w_clip)
        d_i = torch.clamp(d_i, -c.delta_w_clip, c.delta_w_clip)

        we = torch.clamp(self.w_v_e[nz] + d_e, 0.0, c.w_v_max)
        wi = torch.clamp(self.w_h2i[nz] + d_i, 0.0, c.w_v_max)

        cm_mean = 0.0
        if c.use_cm_prune:
            cm = torch.minimum(we, wi)
            cm_mean = float(cm.norm(dim=1).mean().item())
            we = we - c.gamma_cm * cm
            wi = wi - c.gamma_cm * cm

        self.w_v_e[nz] = we
        self.w_h2i[nz] = wi
        net_mean = float((we - wi).norm(dim=1).mean().item())
        return net_mean, cm_mean

    @torch.no_grad()
    def _align_wk_oja(self, nz: torch.Tensor, c_key: torch.Tensor, eta_k: float) -> None:
        if not self.cfg.plastic_wk or nz.numel() == 0 or eta_k <= 0.0:
            return
        x_loc = c_key[self.k_src_idx[nz]]
        x_loc = x_loc / (x_loc.norm(dim=1, keepdim=True) + 1e-8)
        wk = self.w_k[nz] + eta_k * (x_loc - self.w_k[nz])
        self.w_k[nz] = wk / (wk.norm(dim=1, keepdim=True) + 1e-8)

    @torch.no_grad()
    def _maybe_recycle(self) -> int:
        c = self.cfg
        active_mask = self.stage != STAGE_DORMANT
        n_active = int(active_mask.sum().item())
        if n_active <= int(c.recycle_occupancy * c.n_idx):
            return 0
        n_rec = max(1, int(c.recycle_frac * n_active))
        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        age_since = (self.step_counter - self.t_last[act_idx]).float().clamp(min=0.0)
        utility = (
            torch.log1p(self.use_count[act_idx].float())
            + torch.exp(-age_since / c.recency_tau)
            + 2.0 * self.sleep_mark[act_idx]
        )
        _, drop_local = torch.topk(-utility, k=n_rec)
        drop_idx = act_idx[drop_local]
        self.w_v_e[drop_idx] = 0.0
        self.w_h2i[drop_idx] = 0.0
        self.w_k[drop_idx] = self._w_k_init[drop_idx]
        self.stage[drop_idx] = STAGE_DORMANT
        self.use_count[drop_idx] = 0
        self.age[drop_idx] = 0.0
        self.t_last[drop_idx] = -10000
        self.sleep_mark[drop_idx] = 0.0
        self.theta[drop_idx] = c.theta_init
        self.b_age[drop_idx] = c.b_new
        return int(drop_idx.numel())

    @torch.no_grad()
    def encode_step_enc_window(
        self,
        y_target_v: torch.Tensor,
        y_pred_joint_v: torch.Tensor,
        provenance_allow: float = 1.0,
        force_write_plateau: float | None = None,
        allow_write: bool = True,
    ) -> HipStepTelemetry:
        """ENC half-window (Ticks 1..5): 2x2 reuse/recruit/coexist + BIO-0057 Fix #2 (write with h_new!)."""
        c = self.cfg
        delta = y_target_v - y_pred_joint_v
        err_l1 = float(delta.abs().sum().item())
        if force_write_plateau is not None:
            p_plat = float(force_write_plateau)
        else:
            p_plat = 1.0 / (1.0 + math.exp(-c.beta_p * (err_l1 - c.tau_p)))
        if c.use_provenance_gate:
            p_plat *= float(provenance_allow)

        # Post-hoc sensory consistency (only observable now that true y_target_v arrived!)
        v_norm = float(self.last_v_hat.norm().item())
        y_norm = float(y_target_v.norm().item())
        if v_norm > 1e-6 and y_norm > 1e-6:
            s_cons = float(torch.dot(self.last_v_hat, y_target_v).item() / (v_norm * y_norm))
        else:
            s_cons = 0.0

        s_write = self.last_s_write
        mu_key = self.last_mu_key if c.plastic_wk else s_write
        s_cue = s_write * (mu_key if c.plastic_wk else 1.0)

        h_use = self.h_prev_norm
        nz = torch.nonzero(h_use > 0, as_tuple=False).squeeze(-1)

        if not allow_write or p_plat <= 0.01:
            return HipStepTelemetry(
                k_act=int(nz.numel()),
                s_write=s_write,
                mu_key=mu_key,
                s_cons=s_cons,
                s_cue=s_cue,
                p_plateau=p_plat,
                s_norm=self._compute_s_norm(h_use),
                action="none",
                alpha_key=self.last_alpha_key,
                n_recycled=0,
                mean_net_norm=0.0,
                mean_cm_norm=0.0,
                w_v_e_min=float(self.w_v_e.min().item()),
                w_h2i_min=float(self.w_h2i.min().item()),
                used_mismatch_re_recruit=False,
            )

        if nz.numel() == 0:
            return HipStepTelemetry(
                k_act=0, s_write=s_write, mu_key=mu_key, s_cons=s_cons, s_cue=s_cue,
                p_plateau=p_plat, s_norm=0.0, action="skip_empty", alpha_key=self.last_alpha_key,
                n_recycled=0, mean_net_norm=0.0, mean_cm_norm=0.0,
                w_v_e_min=float(self.w_v_e.min().item()), w_h2i_min=float(self.w_h2i.min().item()),
                used_mismatch_re_recruit=False,
            )

        # Relax fatigue threshold globally
        self.theta = torch.clamp(
            self.theta - c.gamma_theta_relax * (self.theta - c.theta_init), c.theta_min, c.theta_max
        )

        # 2x2 local state machine
        is_familiar = s_cue >= c.tau_cue_familiar
        has_mature = bool((self.stage[nz] == STAGE_MATURE).any().item())
        used_re_recruit = False

        if is_familiar and s_cons >= c.tau_agree:
            # Case 2: Reuse & Deduplicate (NO new neurons recruited!)
            action = "reuse"
            self.use_count[nz] += 1
            self.t_last[nz] = self.step_counter
            promote = (self.stage[nz] == STAGE_IMMATURE) & (self.use_count[nz] >= c.mature_uses)
            self.stage[nz[promote]] = STAGE_MATURE
            self.age[nz] += 1.0
            self.b_age[nz] = c.b_new * torch.exp(-c.age_decay * self.age[nz])
            self._align_wk_oja(nz, self.last_c_key, c.eta_k_mat)
            s_norm = self._compute_s_norm(h_use)
            net_m, cm_m = self._apply_dale_push_pull_update(nz, h_use[nz], delta, c.eta_v_mat * p_plat, s_norm)
        elif is_familiar and has_mature and s_cons < c.tau_agree and c.enable_coexistence:
            # Case 3 (BIO-0057 Fix #2): Mismatch-driven Coexistence Recruitment!
            # Protect original Mature indices (ZERO W^V overwrite on them!), suppress them transiently,
            # re-run LIF-WTA to obtain h_new, and write STRICTLY using h_new!
            action = "coexist_recruit"
            used_re_recruit = True
            theta_mis = torch.zeros(c.n_idx, device=self.device, dtype=torch.float32)
            mature_in_nz = nz[self.stage[nz] == STAGE_MATURE]
            theta_mis[mature_in_nz] = c.delta_theta_mis
            # Also suppress any active immature units from previous hit so new episode separates cleanly
            theta_mis[nz] = torch.maximum(theta_mis[nz], torch.full_like(theta_mis[nz], c.delta_theta_mis))
            # Novelty-gated excitability burst (Lisman & Grace 2005): lower threshold on Dormant pool
            # during mismatch re-recruitment so fresh neurons win instead of collapsing to k=0 (skip_empty).
            dormant_mask = self.stage == STAGE_DORMANT
            theta_mis = torch.where(dormant_mask, theta_mis - c.novelty_dormant_boost, theta_mis)

            _, h_new_norm, k_new = self.run_competition(self.last_c_key, theta_mis_override=theta_mis)
            nz_new = torch.nonzero(h_new_norm > 0, as_tuple=False).squeeze(-1)
            if nz_new.numel() == 0:
                return HipStepTelemetry(
                    k_act=0, s_write=s_write, mu_key=mu_key, s_cons=s_cons, s_cue=s_cue,
                    p_plateau=p_plat, s_norm=0.0, action="skip_empty", alpha_key=self.last_alpha_key,
                    n_recycled=0, mean_net_norm=0.0, mean_cm_norm=0.0,
                    w_v_e_min=float(self.w_v_e.min().item()), w_h2i_min=float(self.w_h2i.min().item()),
                    used_mismatch_re_recruit=True,
                )
            # Update h_prev to h_new and write STRICTLY with h_new
            self.h_prev_norm = h_new_norm
            self.stage[nz_new] = torch.where(
                self.stage[nz_new] == STAGE_DORMANT,
                torch.full_like(self.stage[nz_new], STAGE_IMMATURE),
                self.stage[nz_new],
            )
            self.use_count[nz_new] += 1
            self.t_last[nz_new] = self.step_counter
            self.age[nz_new] += 1.0
            self.b_age[nz_new] = c.b_new * torch.exp(-c.age_decay * self.age[nz_new])
            self.theta[nz_new] = torch.clamp(self.theta[nz_new] + c.delta_theta_use, c.theta_min, c.theta_max)
            self._align_wk_oja(nz_new, self.last_c_key, c.eta_k_imm)
            s_norm = self._compute_s_norm(h_new_norm)
            net_m, cm_m = self._apply_dale_push_pull_update(
                nz_new, h_new_norm[nz_new], y_target_v, c.eta_v_imm * p_plat, s_norm
            )
            nz = nz_new
        else:
            # Case 1: Novel cue -> Recruit new Dormant->Immature (or update immature)
            action = "recruit"
            self.stage[nz] = torch.where(
                self.stage[nz] == STAGE_DORMANT,
                torch.full_like(self.stage[nz], STAGE_IMMATURE),
                self.stage[nz],
            )
            self.use_count[nz] += 1
            promote = (self.stage[nz] == STAGE_IMMATURE) & (self.use_count[nz] >= c.mature_uses)
            self.stage[nz[promote]] = STAGE_MATURE
            self.t_last[nz] = self.step_counter
            self.age[nz] += 1.0
            self.b_age[nz] = c.b_new * torch.exp(-c.age_decay * self.age[nz])
            self.theta[nz] = torch.clamp(self.theta[nz] + c.delta_theta_use, c.theta_min, c.theta_max)
            self._align_wk_oja(nz, self.last_c_key, c.eta_k_imm)
            s_norm = self._compute_s_norm(h_use)
            # For brand-new immature slots, compute error against their own readout (0 initially)
            own_pred = h_use[nz] @ (self.w_v_e[nz] - c.g_hip_inh * self.w_h2i[nz])
            d_eff = y_target_v - own_pred
            net_m, cm_m = self._apply_dale_push_pull_update(nz, h_use[nz], d_eff, c.eta_v_imm * p_plat, s_norm)

        n_rec = self._maybe_recycle()
        return HipStepTelemetry(
            k_act=int(nz.numel()),
            s_write=s_write,
            mu_key=mu_key,
            s_cons=s_cons,
            s_cue=s_cue,
            p_plateau=p_plat,
            s_norm=s_norm,
            action=action,
            alpha_key=self.last_alpha_key,
            n_recycled=n_rec,
            mean_net_norm=net_m,
            mean_cm_norm=cm_m,
            w_v_e_min=float(self.w_v_e.min().item()),
            w_h2i_min=float(self.w_h2i.min().item()),
            used_mismatch_re_recruit=used_re_recruit,
        )

    # Static fan-in and initial weights belong to the instance, not the episode.
    _EPISODE_TENSORS = (
        "w_k", "w_v_e", "w_h2i", "stage", "use_count", "age", "t_last",
        "sleep_mark", "theta", "b_age", "c_sal", "c_sal_bar", "c_frame",
        "c_frame_bar", "c_time", "h_prev", "h_prev_norm", "last_c_key",
        "last_v_hat", "_exc_delay_val", "_inh_interneuron_in", "_inh_interneuron_state",
    )
    _EPISODE_SCALARS = (
        "step_counter", "s_prev", "s_sent_bar", "last_s_write", "last_mu_key",
        "last_k_act", "last_alpha_key",
    )

    def snapshot_episodic(self) -> dict[str, object]:
        """Independent in-memory checkpoint, including time drift and pending spikes."""
        return {
            **{k: getattr(self, k).clone() for k in self._EPISODE_TENSORS},
            **{k: getattr(self, k) for k in self._EPISODE_SCALARS},
            "rng_state": self.gen.get_state().clone(),
        }

    @torch.no_grad()
    def restore_episodic(self, snap: dict[str, object]) -> None:
        missing = set((*self._EPISODE_TENSORS, *self._EPISODE_SCALARS, "rng_state")) - snap.keys()
        if missing:
            raise ValueError(f"Incomplete episodic snapshot: {sorted(missing)}")
        for k in self._EPISODE_TENSORS:
            getattr(self, k).copy_(snap[k])
        for k in self._EPISODE_SCALARS:
            setattr(self, k, snap[k])
        self.gen.set_state(snap["rng_state"])
