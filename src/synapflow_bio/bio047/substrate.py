"""SynapGenesis047Substrate (Bio 0.4.7): Fast Hebbian associative binding (sync + delayed), TRUE causal P_ctx live-state swap, multi-step attractor-chain sleep (k=1/3/6), and full-chapter BPC evaluation."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .char_codec import EnglishCharCodec047, SpikeDecodeResult047, make_pos_tie_rng
from .config import PROVENANCE_MATRIX, REGION_NAMES, Provenance, SynapGenesis047Config


@dataclass
class FrameSeal047:
    out_counts: torch.Tensor
    tok_counts: torch.Tensor
    first_ticks: torch.Tensor
    pred_rate: torch.Tensor
    frame_act: torch.Tensor
    elig_snapshot: torch.Tensor
    e_alpha_snap: torch.Tensor
    ctx_act: torch.Tensor
    ep_act: torch.Tensor
    wm_act: torch.Tensor
    e_g_soft_snap: torch.Tensor
    e_bg_soft_snap: torch.Tensor
    decode: SpikeDecodeResult047
    wm_action_info: dict[str, float | int]
    ep_first_spike_tick: float
    char_in_first_spike_tick: float
    ep_active_count: int
    ep_path_latency: float


@dataclass
class EpCueRecord047:
    """Compact sparse P_ep internal cue (NO ASCII text, NO target tokens, NO full trajectory)."""

    indices: np.ndarray     # uint16[k]
    values: np.ndarray      # uint8[k]
    span_frames: int = 1

    def byte_size(self) -> int:
        return int(self.indices.nbytes + self.values.nbytes + 2)


class SynapGenesis047Substrate:
    """Unified 4,096-neuron Scale-S recurrent SNN for Bio 0.4.7 (SynapGenesis)."""

    def __init__(self, cfg: SynapGenesis047Config | None = None, codec: EnglishCharCodec047 | None = None) -> None:
        self.cfg = cfg or SynapGenesis047Config()
        self.device = torch.device(self.cfg.device)
        self.codec = codec or EnglishCharCodec047(n_in_dim=self.cfg.n_char_in)
        self.vocab_size = self.codec.vocab_size
        self.pop_k = int(self.cfg.pop_k)

        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)
        self.fb_rng = torch.Generator(device=self.device)
        self.fb_rng.manual_seed(self.cfg.seed + 909)
        self.fast_rng = torch.Generator(device=self.device)
        self.fast_rng.manual_seed(self.cfg.seed + 2709)
        self.sleep_rng = np.random.default_rng(self.cfg.seed + 1909)

        self.n_total = int(self.cfg.n_total)
        self.n_exc = int(self.cfg.n_exc)
        self.n_inh = int(self.cfg.n_inh)
        assert self.n_total == 4096, f"Bio 0.4.7 requires exact 4,096 neurons, got {self.n_total}"

        off = 0
        self.sl_vis = slice(off, off + self.cfg.n_vis); off += self.cfg.n_vis
        self.sl_char_in = slice(off, off + self.cfg.n_char_in); off += self.cfg.n_char_in
        self.sl_ctx = slice(off, off + self.cfg.n_ctx); off += self.cfg.n_ctx
        self.sl_wm = slice(off, off + self.cfg.n_wm); off += self.cfg.n_wm
        self.sl_ep = slice(off, off + self.cfg.n_ep_pop); off += self.cfg.n_ep_pop
        self.sl_char_out = slice(off, off + self.cfg.n_char_out); off += self.cfg.n_char_out
        self.sl_act = slice(off, off + self.cfg.n_act); off += self.cfg.n_act
        assert off == self.n_exc
        self.sl_inh = slice(off, off + self.cfg.n_inh); off += self.cfg.n_inh
        assert off == self.n_total
        self.n_out_used = self.vocab_size * self.pop_k
        self.n_ctx_fast = self.cfg.n_ctx // 2
        self.sl_ctx_fast = slice(self.sl_ctx.start, self.sl_ctx.start + self.n_ctx_fast)
        self.sl_ctx_slow = slice(self.sl_ctx.start + self.n_ctx_fast, self.sl_ctx.stop)

        self.region_slices: tuple[slice, ...] = (
            self.sl_ctx_fast,
            self.sl_ctx_slow,
            self.sl_wm,
            self.sl_ep,
            self.sl_char_out,
        )
        self.region_targets = torch.tensor(self.cfg.region_target_rates(), device=self.device, dtype=torch.float32)

        self.neuron_is_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.bool)
        self.neuron_is_exc[: self.n_exc] = True
        self.neuron_sign = torch.where(self.neuron_is_exc, 1.0, -1.0)

        u_tau = torch.rand(self.n_total, generator=self.torch_gen, device=self.device)
        tau = self.cfg.tau_min * (self.cfg.tau_max / self.cfg.tau_min) ** u_tau
        if self.cfg.use_ctx_fast_slow:
            uf = torch.rand(self.n_ctx_fast, generator=self.torch_gen, device=self.device)
            us = torch.rand(self.cfg.n_ctx - self.n_ctx_fast, generator=self.torch_gen, device=self.device)
            tau[self.sl_ctx_fast] = 1.5 * (5.0 / 1.5) ** uf
            tau[self.sl_ctx_slow] = 18.0 * (64.0 / 18.0) ** us
        self.beta = torch.exp(-1.0 / tau)
        self.beta_ahp = math.exp(-1.0 / self.cfg.tau_ahp)
        self.ref_dur = torch.where(
            self.neuron_is_exc,
            torch.full((self.n_total,), self.cfg.ref_e, device=self.device, dtype=torch.int32),
            torch.full((self.n_total,), self.cfg.ref_i, device=self.device, dtype=torch.int32),
        )

        # Dynamic states
        self.v = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.spikes = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.ref_cnt = torch.zeros(self.n_total, device=self.device, dtype=torch.int32)
        self.ahp = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.theta = torch.full((self.n_total,), self.cfg.theta_init, device=self.device, dtype=torch.float32)
        self.r_bar = torch.full((self.n_total,), self.cfg.r_target, device=self.device, dtype=torch.float32)
        self.b_bias = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)

        self.region_b = torch.zeros(len(REGION_NAMES), device=self.device, dtype=torch.float32)
        self.region_r_bar = self.region_targets.clone()
        self._init_region_bg()
        self.region_bg_history: list[list[float]] = []

        self.ring_len = int(self.cfg.d_max) + 1
        self.spike_hist = torch.zeros((self.ring_len, self.n_total), device=self.device, dtype=torch.float32)
        self.hist_ptr = 0
        self.tick_count = 0

        self.frame_act_accum = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.frame_first_tick = torch.full((self.n_total,), float(self.cfg.t_frame), device=self.device, dtype=torch.float32)
        self.last_i_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.last_i_inh = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.pred_rate_self = torch.full((self.n_total,), self.cfg.r_target, device=self.device, dtype=torch.float32)

        # WM slot architecture
        self.wm_arch = str(self.cfg.wm_arch)
        if self.wm_arch == "shared_1x128":
            self.wm_n_state_slots = 1
            self.wm_slot_vec_dim = 128
        elif self.wm_arch == "single_1x512":
            self.wm_n_state_slots = 1
            self.wm_slot_vec_dim = 512
        else:
            self.wm_n_state_slots = 4
            self.wm_slot_vec_dim = 128
        self.wm_state_dim = self.wm_n_state_slots * self.wm_slot_vec_dim
        self.wm_state = torch.zeros(self.wm_state_dim, device=self.device, dtype=torch.float32)
        self.last_phi = torch.zeros(self.wm_state_dim, device=self.device, dtype=torch.float32)
        self.wm_rec_enabled = True

        init_a = 0.0 if self.cfg.wm_gain_mode == "zero_evolving" else float(self.cfg.wm_alpha_init)
        self.wm_alpha = torch.tensor(init_a, device=self.device, dtype=torch.float32)
        self.z_alpha = torch.zeros(self.cfg.n_wm, device=self.device, dtype=torch.float32)
        self.e_alpha = torch.zeros(self.cfg.n_wm, device=self.device, dtype=torch.float32)
        self.wm_alpha_update_steps = 0
        self.wm_alpha_first_nonzero_step: int | None = None
        self.wm_alpha_first_gt_001_step: int | None = None
        self.e_alpha_norm_last = 0.0
        self.e_g_soft_norm_last = 0.0
        self.m_fb_norm_last = 0.0
        self.i_wm_rms_last = 0.0
        self.psi_wm_nonzero_frac_last = 0.0
        self._last_i_wm_tensor: torch.Tensor | None = None
        self._last_psi_wm_tensor: torch.Tensor | None = None
        self.wm_alpha_history: list[float] = []

        gd = int(self.cfg.gate_lowdim)
        p_raw = torch.randn((gd, self.cfg.n_ctx), generator=self.torch_gen, device=self.device)
        p_mask = (torch.rand((gd, self.cfg.n_ctx), generator=self.torch_gen, device=self.device) < 0.25).float()
        self.p_gate_proj = p_raw * p_mask / math.sqrt(max(1.0, 0.25 * self.cfg.n_ctx))

        phi_raw = torch.randn((self.wm_state_dim, self.cfg.n_ctx), generator=self.torch_gen, device=self.device)
        phi_mask = (torch.rand((self.wm_state_dim, self.cfg.n_ctx), generator=self.torch_gen, device=self.device) < 0.12).float()
        self.p_phi = phi_raw * phi_mask * (4.0 / math.sqrt(max(1.0, 0.12 * self.cfg.n_ctx)))

        v_sz = self.vocab_size
        bs_raw = torch.randn((self.wm_state_dim, v_sz), generator=self.torch_gen, device=self.device)
        bs_mask = (torch.rand((self.wm_state_dim, v_sz), generator=self.torch_gen, device=self.device) < self.cfg.b_wm_density).float()
        self.b_wm_soft = (bs_raw * bs_mask * (self.cfg.b_wm_scale / math.sqrt(max(1.0, self.cfg.b_wm_density * v_sz)))).clone()

        self.w_g_soft = torch.randn((self.wm_state_dim, gd), generator=self.torch_gen, device=self.device) * 0.08
        self.b_g_soft = torch.full((self.wm_state_dim,), float(self.cfg.gate_init_bias), device=self.device, dtype=torch.float32)
        self.e_g_soft = torch.zeros((self.wm_state_dim, gd), device=self.device, dtype=torch.float32)
        self.e_bg_soft = torch.zeros(self.wm_state_dim, device=self.device, dtype=torch.float32)

        self.w_gate_4 = torch.randn((4, gd), generator=self.torch_gen, device=self.device) * 0.05
        self.b_gate_4 = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.e_gate_4 = torch.zeros((4, gd), device=self.device, dtype=torch.float32)
        self.e_bg_4 = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.w_critic = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.b_critic = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.e_critic = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.e_bc = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.last_gate_val = 0.0

        self.delta_hist_len = 32
        self.delta_hist = torch.zeros((self.delta_hist_len, v_sz), device=self.device, dtype=torch.float32)
        self.delta_hist_ptr = 0
        self.delta_hist_count = 0

        self.wm_gate_calls = 0
        self.wm_effective_writes = 0
        self.wm_slot_delta_sum = np.zeros(self.wm_n_state_slots, dtype=np.float64)
        self.wm_slot_write_mass = np.zeros(self.wm_n_state_slots, dtype=np.float64)
        self.wm_write_ent_sum = 0.0
        self.wm_write_ent_cnt = 0
        self.wm_top1_sel_sum = 0.0

        # P_ep baseline & cues
        self.ep_bar = torch.zeros(self.cfg.n_ep_pop, device=self.device, dtype=torch.float32)
        self.ep_cues: list[EpCueRecord047] = []
        self.ep_silent_rejects = 0
        self.ep_valid_records = 0
        self.sleep_consolidations = 0

        self._init_synapses()
        self._init_dfa_matrix()
        self._rebuild_masks()
        self._init_fast_hebbian_state()

        self.syn_z_pre = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_z_pre_bar = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_elig = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_m_plastic = torch.ones(self.n_syn, device=self.device, dtype=torch.float32)

        self.current_provenance = Provenance.REAL_ENV
        self.eval_mode = False

    def _init_region_bg(self) -> None:
        m = self.cfg.region_bg_mode
        if m == "global_zero":
            self.region_b.zero_()
        elif m == "global_low":
            self.region_b.fill_(float(self.cfg.global_low_bg))
        elif m == "region_fixed":
            self.region_b.copy_(torch.tensor(self.cfg.region_fixed_bg_values(), device=self.device, dtype=torch.float32))
        elif m == "region_adaptive":
            self.region_b.fill_(float(self.cfg.bg_drive))
        else:
            self.region_b.fill_(float(self.cfg.bg_drive))

    def _rebuild_masks(self) -> None:
        self.mask_dst_out = (self.syn_dst >= self.sl_char_out.start) & (self.syn_dst < self.sl_char_out.stop)
        self.mask_src_ctx = (self.syn_src >= self.sl_ctx.start) & (self.syn_src < self.sl_ctx.stop)
        self.mask_dst_ctx = (self.syn_dst >= self.sl_ctx.start) & (self.syn_dst < self.sl_ctx.stop)
        self.mask_ctx_rec = self.mask_src_ctx & self.mask_dst_ctx
        self.mask_c2o = self.mask_src_ctx & self.mask_dst_out
        self.mask_src_wm = (self.syn_src >= self.sl_wm.start) & (self.syn_src < self.sl_wm.stop)
        self.mask_dst_wm = (self.syn_dst >= self.sl_wm.start) & (self.syn_dst < self.sl_wm.stop)
        self.mask_src_ep = (self.syn_src >= self.sl_ep.start) & (self.syn_src < self.sl_ep.stop)

        if self.cfg.fast_hebbian_scope == "ctx_rec_plus_c2o":
            self.mask_fast = self.mask_ctx_rec | self.mask_c2o
        else:
            self.mask_fast = self.mask_c2o
        self.fast_idx = torch.nonzero(self.mask_fast, as_tuple=False).squeeze(-1)
        self.fast_src = self.syn_src[self.fast_idx]
        self.fast_dst = self.syn_dst[self.fast_idx]

    def _init_fast_hebbian_state(self) -> None:
        n_fast = int(self.fast_idx.numel())
        self.fast_h = torch.zeros(n_fast, device=self.device, dtype=torch.float32)
        self.z_fast_pre = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.r_bar_fast = torch.full((self.n_total,), self.cfg.r_target, device=self.device, dtype=torch.float32)
        self.fast_write_count = 0
        if self.cfg.fast_hebbian_mode == "frozen_random":
            self.init_frozen_random_fast_matrix(rms=self.cfg.frozen_random_h_rms)

    @torch.no_grad()
    def init_frozen_random_fast_matrix(self, rms: float = 0.15) -> None:
        raw = torch.randn(int(self.fast_idx.numel()), generator=self.fast_rng, device=self.device)
        cur_rms = torch.clamp(torch.sqrt((raw * raw).mean()), min=1e-8)
        self.fast_h.copy_(torch.clamp(raw * (float(rms) / cur_rms), -self.cfg.h_max, self.cfg.h_max))

    @torch.no_grad()
    def reset_fast_memory(self, keep_frozen_random: bool = True) -> None:
        """Clear fast associative memory between test scenarios while preserving W_long."""
        self.z_fast_pre.zero_()
        if not (keep_frozen_random and self.cfg.fast_hebbian_mode == "frozen_random"):
            self.fast_h.zero_()
        self.fast_write_count = 0

    def fast_memory_budget_report(self) -> dict[str, int | float | str]:
        n_fast = int(self.fast_idx.numel())
        n_c2o = int(self.mask_c2o.sum().item())
        n_ctx_rec = int(self.mask_ctx_rec.sum().item())
        fast_h_bytes = n_fast * 4
        z_pre_bytes = self.n_total * 4
        r_bar_bytes = self.n_total * 4
        idx_bytes = int(self.fast_idx.numel() * 8 + self.fast_src.numel() * 8 + self.fast_dst.numel() * 8)
        h_rms = float(torch.sqrt((self.fast_h * self.fast_h).mean()).item()) if n_fast > 0 else 0.0
        h_max_abs = float(self.fast_h.abs().max().item()) if n_fast > 0 else 0.0
        return {
            "fast_hebbian_mode": str(self.cfg.fast_hebbian_mode),
            "fast_hebbian_scope": str(self.cfg.fast_hebbian_scope),
            "fast_write_phase": str(self.cfg.fast_write_phase),
            "n_base_synapses": int(self.n_syn),
            "n_c2o_synapses": n_c2o,
            "n_ctx_rec_synapses": n_ctx_rec,
            "n_fast_synapses": n_fast,
            "fast_h_bytes": fast_h_bytes,
            "z_fast_pre_bytes": z_pre_bytes,
            "r_bar_fast_bytes": r_bar_bytes,
            "index_bytes": idx_bytes,
            "extra_vram_bytes": fast_h_bytes + z_pre_bytes + r_bar_bytes + idx_bytes,
            "h_rms": h_rms,
            "h_max_abs": h_max_abs,
            "fast_write_count": int(self.fast_write_count),
        }

    def set_fast_hebbian_mode(self, mode: str, scope: str | None = None, write_phase: str | None = None) -> None:
        self.cfg.fast_hebbian_mode = str(mode)
        if scope is not None and scope != self.cfg.fast_hebbian_scope:
            self.cfg.fast_hebbian_scope = str(scope)
            self._rebuild_masks()
            self._init_fast_hebbian_state()
        if write_phase is not None:
            self.cfg.fast_write_phase = str(write_phase)
        if self.cfg.fast_hebbian_mode == "frozen_random":
            self.init_frozen_random_fast_matrix(rms=self.cfg.frozen_random_h_rms)
        elif self.cfg.fast_hebbian_mode == "off":
            self.reset_fast_memory(keep_frozen_random=False)

    def _effective_wm_alpha(self) -> float:
        if self.cfg.wm_gain_mode == "zero_evolving":
            return 0.0
        return float(self.wm_alpha.item())

    def parameter_budget_report(self) -> dict[str, int]:
        wm_train = int(self.w_g_soft.numel() + self.b_g_soft.numel() + self.w_gate_4.numel() + self.b_gate_4.numel() + self.w_critic.numel() + self.b_critic.numel() + 1)
        wm_fixed = int(self.p_gate_proj.numel() + self.p_phi.numel() + self.b_wm_soft.numel())
        return {
            "n_neurons": int(self.n_total),
            "n_synapses": int(self.n_syn),
            "n_c2o_synapses": int(self.mask_c2o.sum().item()),
            "n_fast_synapses": int(self.fast_idx.numel()),
            "wm_arch_slots": int(self.wm_n_state_slots),
            "wm_slot_vec_dim": int(self.wm_slot_vec_dim),
            "wm_state_floats": int(self.wm_state_dim),
            "wm_trainable_params": wm_train,
            "wm_fixed_proj_params": wm_fixed,
            "ep_direct_synapses": int(self.cfg.ep_direct_synapses),
        }

    def reset_wm_telemetry(self) -> None:
        self.wm_gate_calls = 0
        self.wm_effective_writes = 0
        self.wm_slot_delta_sum[:] = 0.0
        self.wm_slot_write_mass[:] = 0.0
        self.wm_write_ent_sum = 0.0
        self.wm_write_ent_cnt = 0
        self.wm_top1_sel_sum = 0.0

    def slot_diagnostics(self) -> dict[str, object]:
        s_mat = self.wm_state.detach().float().cpu().numpy().reshape(self.wm_n_state_slots, self.wm_slot_vec_dim)
        if self.wm_n_state_slots >= 2:
            norms = np.linalg.norm(s_mat, axis=1, keepdims=True) + 1e-8
            sn = s_mat / norms
            cm = sn @ sn.T
            off = ~np.eye(self.wm_n_state_slots, dtype=bool)
            pair_cos = float(cm[off].mean())
        else:
            pair_cos = 1.0
        wm_mass = self.wm_slot_write_mass
        tot_m = float(wm_mass.sum())
        util = (wm_mass / tot_m).tolist() if tot_m > 1e-9 else [0.0] * self.wm_n_state_slots
        mean_ent = float(self.wm_write_ent_sum / max(1, self.wm_write_ent_cnt))
        mean_top1 = float(self.wm_top1_sel_sum / max(1, self.wm_write_ent_cnt)) if self.wm_n_state_slots >= 2 else 1.0
        return {
            "wm_gate_calls": int(self.wm_gate_calls),
            "wm_effective_writes": int(self.wm_effective_writes),
            "slot_delta_sums": [float(x) for x in self.wm_slot_delta_sum],
            "slot_utilization": [float(x) for x in util],
            "mean_write_entropy": mean_ent,
            "mean_top1_write_selectivity": mean_top1,
            "pairwise_slot_cos": pair_cos,
            "wm_alpha": float(self._effective_wm_alpha()),
            "wm_alpha_first_nonzero_step": self.wm_alpha_first_nonzero_step,
            "wm_alpha_first_gt_001_step": self.wm_alpha_first_gt_001_step,
            "e_alpha_norm": float(self.e_alpha_norm_last),
            "e_g_soft_norm": float(self.e_g_soft_norm_last),
            "m_fb_norm": float(self.m_fb_norm_last),
            "i_wm_rms": float(self.i_wm_rms_last),
            "psi_wm_nonzero_frac": float(self.psi_wm_nonzero_frac_last),
        }

    def region_diagnostics(self, frame_act: torch.Tensor | None = None) -> dict[str, dict[str, float]]:
        act = frame_act if frame_act is not None else (self.frame_act_accum / float(max(1, self.cfg.t_frame)))
        out: dict[str, dict[str, float]] = {}
        for idx, (name, sl) in enumerate(zip(REGION_NAMES, self.region_slices)):
            seg = act[sl]
            out[name] = {
                "firing_rate": float(seg.mean().item()),
                "r_bar": float(self.region_r_bar[idx].item()),
                "silent_frac": float((seg <= 1e-8).float().mean().item()),
                "sat_frac": float((seg >= 0.45).float().mean().item()),
                "bg_current": float(self.region_b[idx].item()),
                "target_rate": float(self.region_targets[idx].item()),
            }
        return out

    # ------------------------------------------------------------------
    # TRUE Causal Entity-State Swap (BIO-0047 §3)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def capture_ctx_live_state(self, include_fast: bool = False) -> dict[str, object]:
        """Capture live P_ctx dynamical state that genuinely drives subsequent spiking."""
        st: dict[str, object] = {
            "v": self.v[self.sl_ctx].clone(),
            "spikes": self.spikes[self.sl_ctx].clone(),
            "ahp": self.ahp[self.sl_ctx].clone(),
            "ref_cnt": self.ref_cnt[self.sl_ctx].clone(),
            "spike_hist": self.spike_hist[:, self.sl_ctx].clone(),
            "hist_ptr": int(self.hist_ptr),
        }
        if include_fast:
            st["fast_h"] = self.fast_h.clone()
            st["z_fast_pre"] = self.z_fast_pre.clone()
        return st

    @torch.no_grad()
    def inject_ctx_live_state(self, state: dict[str, object]) -> None:
        """Overwrite live P_ctx dynamical state so subsequent frames propagate the swapped entity."""
        self.v[self.sl_ctx].copy_(state["v"])  # type: ignore[arg-type]
        self.spikes[self.sl_ctx].copy_(state["spikes"])  # type: ignore[arg-type]
        self.ahp[self.sl_ctx].copy_(state["ahp"])  # type: ignore[arg-type]
        self.ref_cnt[self.sl_ctx].copy_(state["ref_cnt"])  # type: ignore[arg-type]
        self.spike_hist[:, self.sl_ctx].copy_(state["spike_hist"])  # type: ignore[arg-type]
        if "fast_h" in state:
            self.fast_h.copy_(state["fast_h"])  # type: ignore[arg-type]
        if "z_fast_pre" in state:
            self.z_fast_pre.copy_(state["z_fast_pre"])  # type: ignore[arg-type]

    def _init_synapses(self) -> None:
        rng = np.random.default_rng(self.cfg.seed + 17)
        target_total = int(self.cfg.n_synapses_init)
        n_ep_direct = max(0, int(self.cfg.ep_direct_synapses))
        parts_src: list[np.ndarray] = []
        parts_dst: list[np.ndarray] = []

        def add_block(sa: int, sb: int, da: int, db: int, n: int) -> None:
            if n <= 0 or sb <= sa or db <= da:
                return
            parts_src.append(rng.integers(sa, sb, size=n, dtype=np.int64))
            parts_dst.append(rng.integers(da, db, size=n, dtype=np.int64))

        if self.cfg.use_ctx_fast_slow:
            add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_ctx_fast.start, self.sl_ctx_fast.stop, 6_144)
            add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_ctx_slow.start, self.sl_ctx_slow.stop, 2_048)
        else:
            add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_ctx.start, self.sl_ctx.stop, 8_192)
        add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_wm.start, self.sl_wm.stop, 2_048)
        if n_ep_direct > 0:
            add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_ep.start, self.sl_ep.stop, n_ep_direct)
        add_block(self.sl_vis.start, self.sl_vis.stop, self.sl_ctx.start, self.sl_ctx.stop, 2_048)

        out_stop = self.sl_char_out.start + self.n_out_used
        n_c2o, n_w2o, n_e2o = (12_288, 4_096, 2_048) if self.pop_k == 1 else (24_240, 4_040, 1_616)
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_char_out.start, out_stop, n_c2o)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_char_out.start, out_stop, n_w2o)
        add_block(self.sl_ep.start, self.sl_ep.stop, self.sl_char_out.start, out_stop, n_e2o)

        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_wm.start, self.sl_wm.stop, 6_144)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_wm.start, self.sl_wm.stop, 4_096)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_ctx.start, self.sl_ctx.stop, 4_096)
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_ep.start, self.sl_ep.stop, 4_096)
        add_block(self.sl_ep.start, self.sl_ep.stop, self.sl_ctx.start, self.sl_ctx.stop, 4_096)
        add_block(self.sl_char_out.start, out_stop, self.sl_ctx.start, self.sl_ctx.stop, 2_048)
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_act.start, self.sl_act.stop, 1_024)

        add_block(0, self.sl_ctx.stop, self.sl_inh.start, self.sl_inh.stop, 16_384)
        add_block(self.sl_inh.start, self.sl_inh.stop, self.sl_ctx.start, self.sl_act.stop, 24_576)
        add_block(self.sl_inh.start, self.sl_inh.stop, self.sl_inh.start, self.sl_inh.stop, 4_096)

        used = int(sum(len(a) for a in parts_src))
        rem = target_total - used
        assert rem > 0, f"Synapse budget exceeded: {used} >= {target_total}"
        if self.cfg.use_ctx_fast_slow:
            n_f2s = rem // 3
            n_s2s = rem // 3
            n_rest = rem - n_f2s - n_s2s
            add_block(self.sl_ctx_fast.start, self.sl_ctx_fast.stop, self.sl_ctx_slow.start, self.sl_ctx_slow.stop, n_f2s)
            add_block(self.sl_ctx_slow.start, self.sl_ctx_slow.stop, self.sl_ctx_slow.start, self.sl_ctx_slow.stop, n_s2s)
            add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_ctx.start, self.sl_ctx.stop, n_rest)
        else:
            add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_ctx.start, self.sl_ctx.stop, rem)

        src_np = np.concatenate(parts_src)
        dst_np = np.concatenate(parts_dst)
        delay_np = rng.integers(1, int(self.cfg.d_max) + 1, size=target_total, dtype=np.int64)

        self.syn_src = torch.from_numpy(src_np).to(self.device)
        self.syn_dst = torch.from_numpy(dst_np).to(self.device)
        self.syn_delay = torch.from_numpy(delay_np).to(self.device)
        self.n_syn = target_total
        self.syn_sign = self.neuron_sign[self.syn_src]
        self.syn_is_exc = self.syn_sign > 0

        k_e = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        k_i = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        k_e.index_add_(0, self.syn_dst, self.syn_is_exc.float())
        k_i.index_add_(0, self.syn_dst, (~self.syn_is_exc).float())

        jitter = 0.75 + 0.50 * torch.rand(self.n_syn, generator=self.torch_gen, device=self.device)
        w_e_per_dst = self.cfg.w_exc_base / torch.sqrt(torch.clamp(k_e, min=1.0))
        w_e = w_e_per_dst[self.syn_dst] * jitter
        is_char_in_src = (self.syn_src >= self.sl_char_in.start) & (self.syn_src < self.sl_char_in.stop)
        w_e = torch.where(is_char_in_src, torch.full_like(w_e, 0.36) * jitter, w_e)
        sum_e = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        sum_e.index_add_(0, self.syn_dst, torch.where(self.syn_is_exc, w_e, torch.zeros_like(w_e)))
        w_i_per_dst = self.cfg.g_inh * sum_e / torch.clamp(k_i, min=1.0)
        w_i = torch.clamp(w_i_per_dst[self.syn_dst] * jitter, max=self.cfg.w_max)
        self.syn_w = torch.where(self.syn_is_exc, w_e, w_i)
        is_out_dst = (self.syn_dst >= self.sl_char_out.start) & (self.syn_dst < self.sl_char_out.stop)
        self.syn_w = torch.clamp(torch.where(is_out_dst & self.syn_is_exc, self.syn_w * 0.65, self.syn_w), 0.0, self.cfg.w_max)

    def _init_dfa_matrix(self) -> None:
        v = self.vocab_size
        b = torch.randn((self.n_total, v), generator=self.torch_gen, device=self.device)
        mask = (torch.rand((self.n_total, v), generator=self.torch_gen, device=self.device) < 0.25).float()
        self.b_dfa = b * mask * (self.cfg.dfa_scale / math.sqrt(max(1.0, 0.25 * v)))
        self.b_dfa[self.sl_char_out, :] = 0.0
        self.b_dfa[self.sl_char_in, :] = 0.0
        self.b_dfa[self.sl_vis, :] = 0.0

    def reset_dynamics(self, reset_wm: bool = True, reset_fast: bool = False) -> None:
        self.v.zero_()
        self.spikes.zero_()
        self.ref_cnt.zero_()
        self.ahp.zero_()
        self.spike_hist.zero_()
        self.hist_ptr = 0
        self.frame_act_accum.zero_()
        self.frame_first_tick.fill_(float(self.cfg.t_frame))
        self.syn_z_pre.zero_()
        self.syn_elig.zero_()
        self.z_alpha.zero_()
        self.e_alpha.zero_()
        self.e_g_soft.zero_()
        self.e_bg_soft.zero_()
        self.e_gate_4.zero_()
        self.e_bg_4.zero_()
        self.e_critic.zero_()
        self.e_bc.zero_()
        self.last_gate_val = 0.0
        if reset_wm:
            self.wm_state.zero_()
            self.last_phi.zero_()
        if reset_fast:
            self.reset_fast_memory(keep_frozen_random=True)

    def reset_gate_traces(self) -> None:
        self.e_g_soft.zero_()
        self.e_bg_soft.zero_()
        self.e_gate_4.zero_()
        self.e_bg_4.zero_()
        self.e_critic.zero_()
        self.e_bc.zero_()
        self.e_alpha.zero_()
        self.last_gate_val = 0.0

    def snapshot_full_state(self) -> dict[str, object]:
        return {
            "v": self.v.clone(), "spikes": self.spikes.clone(), "ref_cnt": self.ref_cnt.clone(),
            "ahp": self.ahp.clone(), "theta": self.theta.clone(), "r_bar": self.r_bar.clone(),
            "b_bias": self.b_bias.clone(),
            "region_b": self.region_b.clone(), "region_r_bar": self.region_r_bar.clone(),
            "spike_hist": self.spike_hist.clone(),
            "hist_ptr": int(self.hist_ptr), "tick_count": int(self.tick_count),
            "frame_act_accum": self.frame_act_accum.clone(), "frame_first_tick": self.frame_first_tick.clone(),
            "last_i_exc": self.last_i_exc.clone(), "last_i_inh": self.last_i_inh.clone(),
            "pred_rate_self": self.pred_rate_self.clone(),
            "wm_state": self.wm_state.clone(), "last_phi": self.last_phi.clone(),
            "wm_alpha": self.wm_alpha.clone(), "z_alpha": self.z_alpha.clone(), "e_alpha": self.e_alpha.clone(),
            "wm_alpha_update_steps": int(self.wm_alpha_update_steps),
            "wm_alpha_first_nonzero_step": self.wm_alpha_first_nonzero_step,
            "wm_alpha_first_gt_001_step": self.wm_alpha_first_gt_001_step,
            "e_alpha_norm_last": float(self.e_alpha_norm_last),
            "e_g_soft_norm_last": float(self.e_g_soft_norm_last),
            "m_fb_norm_last": float(self.m_fb_norm_last),
            "i_wm_rms_last": float(self.i_wm_rms_last),
            "psi_wm_nonzero_frac_last": float(self.psi_wm_nonzero_frac_last),
            "w_g_soft": self.w_g_soft.clone(), "b_g_soft": self.b_g_soft.clone(),
            "e_g_soft": self.e_g_soft.clone(), "e_bg_soft": self.e_bg_soft.clone(),
            "w_gate_4": self.w_gate_4.clone(), "b_gate_4": self.b_gate_4.clone(),
            "e_gate_4": self.e_gate_4.clone(), "e_bg_4": self.e_bg_4.clone(),
            "w_critic": self.w_critic.clone(), "b_critic": self.b_critic.clone(),
            "e_critic": self.e_critic.clone(), "e_bc": self.e_bc.clone(),
            "delta_hist": self.delta_hist.clone(), "delta_hist_ptr": int(self.delta_hist_ptr),
            "delta_hist_count": int(self.delta_hist_count),
            "last_gate_val": float(self.last_gate_val), "wm_rec_enabled": bool(self.wm_rec_enabled),
            "ep_bar": self.ep_bar.clone(),
            "ep_silent_rejects": int(self.ep_silent_rejects),
            "ep_valid_records": int(self.ep_valid_records),
            "syn_w": self.syn_w.clone(), "syn_z_pre": self.syn_z_pre.clone(),
            "syn_z_pre_bar": self.syn_z_pre_bar.clone(), "syn_elig": self.syn_elig.clone(),
            "syn_m_plastic": self.syn_m_plastic.clone(),
            "fast_h": self.fast_h.clone(), "z_fast_pre": self.z_fast_pre.clone(),
            "r_bar_fast": self.r_bar_fast.clone(), "fast_write_count": int(self.fast_write_count),
            "wm_gate_calls": int(self.wm_gate_calls),
            "wm_effective_writes": int(self.wm_effective_writes),
            "wm_slot_delta_sum": self.wm_slot_delta_sum.copy(),
            "wm_slot_write_mass": self.wm_slot_write_mass.copy(),
            "wm_write_ent_sum": float(self.wm_write_ent_sum),
            "wm_write_ent_cnt": int(self.wm_write_ent_cnt),
            "wm_top1_sel_sum": float(self.wm_top1_sel_sum),
            "sleep_consolidations": int(self.sleep_consolidations),
            "eval_mode": bool(self.eval_mode),
        }

    def restore_full_state(self, snap: dict[str, object]) -> None:
        for k in (
            "v", "spikes", "ref_cnt", "ahp", "theta", "r_bar", "b_bias",
            "region_b", "region_r_bar", "spike_hist",
            "frame_act_accum", "frame_first_tick", "last_i_exc", "last_i_inh", "pred_rate_self",
            "wm_state", "last_phi", "wm_alpha", "z_alpha", "e_alpha",
            "w_g_soft", "b_g_soft", "e_g_soft", "e_bg_soft",
            "w_gate_4", "b_gate_4", "e_gate_4", "e_bg_4", "w_critic", "b_critic",
            "e_critic", "e_bc", "delta_hist", "ep_bar",
            "syn_w", "syn_z_pre", "syn_z_pre_bar", "syn_elig", "syn_m_plastic",
            "fast_h", "z_fast_pre", "r_bar_fast",
        ):
            getattr(self, k).copy_(snap[k])
        self.hist_ptr = int(snap["hist_ptr"])  # type: ignore[arg-type]
        self.tick_count = int(snap["tick_count"])  # type: ignore[arg-type]
        self.fast_write_count = int(snap["fast_write_count"])  # type: ignore[arg-type]
        self.wm_alpha_update_steps = int(snap["wm_alpha_update_steps"])  # type: ignore[arg-type]
        self.wm_alpha_first_nonzero_step = snap["wm_alpha_first_nonzero_step"]  # type: ignore[assignment]
        self.wm_alpha_first_gt_001_step = snap["wm_alpha_first_gt_001_step"]  # type: ignore[assignment]
        self.e_alpha_norm_last = float(snap["e_alpha_norm_last"])  # type: ignore[arg-type]
        self.e_g_soft_norm_last = float(snap["e_g_soft_norm_last"])  # type: ignore[arg-type]
        self.m_fb_norm_last = float(snap["m_fb_norm_last"])  # type: ignore[arg-type]
        self.i_wm_rms_last = float(snap["i_wm_rms_last"])  # type: ignore[arg-type]
        self.psi_wm_nonzero_frac_last = float(snap["psi_wm_nonzero_frac_last"])  # type: ignore[arg-type]
        self.delta_hist_ptr = int(snap["delta_hist_ptr"])  # type: ignore[arg-type]
        self.delta_hist_count = int(snap["delta_hist_count"])  # type: ignore[arg-type]
        self.last_gate_val = float(snap["last_gate_val"])  # type: ignore[arg-type]
        self.wm_rec_enabled = bool(snap["wm_rec_enabled"])
        self.ep_silent_rejects = int(snap["ep_silent_rejects"])  # type: ignore[arg-type]
        self.ep_valid_records = int(snap["ep_valid_records"])  # type: ignore[arg-type]
        self.wm_gate_calls = int(snap["wm_gate_calls"])  # type: ignore[arg-type]
        self.wm_effective_writes = int(snap["wm_effective_writes"])  # type: ignore[arg-type]
        self.wm_slot_delta_sum[:] = snap["wm_slot_delta_sum"]  # type: ignore[index]
        self.wm_slot_write_mass[:] = snap["wm_slot_write_mass"]  # type: ignore[index]
        self.wm_write_ent_sum = float(snap["wm_write_ent_sum"])  # type: ignore[arg-type]
        self.wm_write_ent_cnt = int(snap["wm_write_ent_cnt"])  # type: ignore[arg-type]
        self.wm_top1_sel_sum = float(snap["wm_top1_sel_sum"])  # type: ignore[arg-type]
        self.sleep_consolidations = int(snap["sleep_consolidations"])  # type: ignore[arg-type]
        self.eval_mode = bool(snap["eval_mode"])

    @contextlib.contextmanager
    def eval_context(self):
        snap = self.snapshot_full_state()
        prev_prov = self.current_provenance
        self.eval_mode = True
        self.current_provenance = Provenance.EVAL
        try:
            yield
        finally:
            self.restore_full_state(snap)
            self.current_provenance = prev_prov

    def _compute_effective_weights(self) -> torch.Tensor:
        """Compute W_eff = clip(W_long + gamma_h * H_fast, 0, w_max) preserving Dale sign & W_long immutability."""
        if self.cfg.fast_hebbian_mode == "off" or self.fast_idx.numel() == 0:
            return self.syn_w
        w_eff = self.syn_w.clone()
        w_eff[self.fast_idx] = torch.clamp(
            self.syn_w[self.fast_idx] + float(self.cfg.gamma_h) * self.fast_h,
            min=0.0,
            max=float(self.cfg.w_max),
        )
        return w_eff

    @torch.no_grad()
    def _update_fast_hebbian(self, frame_act: torch.Tensor, allow_update: bool, is_gen_step: bool, freeze_r_bar: bool) -> None:
        """Pure spiking-activity Fast Hebbian update AFTER sealing frame predictions (ZERO target injection!)."""
        mode = self.cfg.fast_hebbian_mode
        if mode in ("off", "frozen_random") or self.fast_idx.numel() == 0:
            return
        wp = self.cfg.fast_write_phase
        if is_gen_step and wp in ("input_only", "frozen_gen"):
            return
        if not allow_update:
            return

        a_c = frame_act - self.r_bar_fast
        rho_h = float(self.cfg.rho_h)
        eta_h = float(self.cfg.eta_h)
        h_max = float(self.cfg.h_max)
        lam_z = float(self.cfg.lam_z_fast)

        if mode == "synchronous":
            h_delta = a_c[self.fast_src] * a_c[self.fast_dst]
            self.fast_h = torch.clamp(rho_h * self.fast_h + eta_h * h_delta, -h_max, h_max)
            self.fast_write_count += 1
        elif mode == "delayed":
            h_delta = self.z_fast_pre[self.fast_src] * a_c[self.fast_dst]
            self.fast_h = torch.clamp(rho_h * self.fast_h + eta_h * h_delta, -h_max, h_max)
            self.z_fast_pre = lam_z * self.z_fast_pre + a_c
            self.fast_write_count += 1
        elif mode == "shuffled_pretrace":
            perm = torch.randperm(self.cfg.n_ctx, generator=self.fast_rng, device=self.device)
            z_shuf = self.z_fast_pre.clone()
            z_shuf[self.sl_ctx] = self.z_fast_pre[self.sl_ctx][perm]
            h_delta = z_shuf[self.fast_src] * a_c[self.fast_dst]
            self.fast_h = torch.clamp(rho_h * self.fast_h + eta_h * h_delta, -h_max, h_max)
            self.z_fast_pre = lam_z * self.z_fast_pre + a_c
            self.fast_write_count += 1

        if (not self.eval_mode) and (not freeze_r_bar):
            al = float(self.cfg.alpha_r_fast)
            self.r_bar_fast = (1.0 - al) * self.r_bar_fast + al * frame_act

    def _compute_wm_drive_vec(self) -> torch.Tensor:
        if self.wm_arch == "shared_1x128":
            return self.wm_state.repeat(4)
        if self.wm_arch == "indep_4x128_comp_read":
            sm = self.wm_state.view(4, 128)
            pm = self.last_phi.view(4, 128)
            sim = (sm * pm).sum(dim=1)
            gain = torch.softmax(sim / max(0.05, self.cfg.wm_comp_temp), dim=0) * 4.0
            return (sm * gain[:, None]).reshape(-1)
        return self.wm_state

    @torch.no_grad()
    def step_one_tick(
        self,
        ext_current: torch.Tensor | None = None,
        add_noise: bool = True,
        tick_in_frame: int = 0,
        noise_std_override: float | None = None,
        w_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        read_slots = (self.hist_ptr - self.syn_delay) % self.ring_len
        pre_delayed = self.spike_hist[read_slots, self.syn_src]

        w_use = self.syn_w if w_override is None else w_override
        eff_w = w_use * pre_delayed
        i_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        i_inh = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        i_exc.index_add_(0, self.syn_dst, torch.where(self.syn_is_exc, eff_w, torch.zeros_like(eff_w)))
        i_inh.index_add_(0, self.syn_dst, torch.where(~self.syn_is_exc, eff_w, torch.zeros_like(eff_w)))

        if self.cfg.kappa_nmda > 0:
            i_exc = self.cfg.kappa_nmda * torch.tanh(i_exc / self.cfg.kappa_nmda)
        if self.cfg.kappa_inh > 0:
            i_inh = self.cfg.kappa_inh * torch.tanh(i_inh / self.cfg.kappa_inh)

        if self.cfg.use_ff_dc_cancel and self.cfg.alpha_ff_dc > 0.0:
            out_exc = i_exc[self.sl_char_out]
            i_exc[self.sl_char_out] = out_exc - self.cfg.alpha_ff_dc * out_exc.mean()

        if self.cfg.use_ctx_sparse_comp and self.cfg.w_ctx_comp > 0.0:
            prev_slot = (self.hist_ptr - 1) % self.ring_len
            prev_ctx = self.spike_hist[prev_slot, self.sl_ctx]
            ctx_pop_sum = prev_ctx.sum()
            i_inh[self.sl_ctx] = i_inh[self.sl_ctx] + (ctx_pop_sum - prev_ctx) * (self.cfg.w_ctx_comp / 10.0)

        i_ext = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        if ext_current is not None:
            i_ext = i_ext + ext_current * self.cfg.ext_gain

        d_wm = self._compute_wm_drive_vec()
        if self.wm_rec_enabled and self.cfg.wm_gain_mode != "zero_evolving":
            i_wm = d_wm * self.wm_alpha
            i_ext[self.sl_wm] = i_ext[self.sl_wm] + i_wm
            self._last_i_wm_tensor = i_wm
        else:
            self._last_i_wm_tensor = None

        if self.cfg.region_bg_mode != "global_zero":
            for idx, sl in enumerate(self.region_slices):
                i_ext[sl] = i_ext[sl] + self.region_b[idx]
        if self.cfg.ep_extra_bg != 0.0:
            i_ext[self.sl_ep] = i_ext[self.sl_ep] + float(self.cfg.ep_extra_bg)

        n_std = self.cfg.bg_noise_std if noise_std_override is None else float(noise_std_override)
        if add_noise and n_std > 0.0:
            i_ext = i_ext + torch.randn(self.n_total, generator=self.torch_gen, device=self.device) * n_std

        in_ref = self.ref_cnt > 0
        v_next = self.beta * self.v + i_exc - i_inh + i_ext + self.b_bias - self.ahp
        v_next = torch.clamp(v_next, min=self.cfg.v_min, max=self.cfg.v_max)
        v_next = torch.where(in_ref, torch.full_like(v_next, self.cfg.v_reset), v_next)

        psi = self.cfg.gamma_pd * torch.clamp(1.0 - torch.abs(v_next - self.theta) / self.cfg.v_scale_pd, min=0.0)
        new_spikes = torch.where(in_ref, torch.zeros_like(v_next), (v_next >= self.theta).float())
        self.v = torch.where(new_spikes > 0.5, torch.full_like(v_next, self.cfg.v_reset), v_next)
        self.ref_cnt = torch.where(new_spikes > 0.5, self.ref_dur, torch.clamp(self.ref_cnt - 1, min=0))
        self.ahp = self.beta_ahp * self.ahp + self.cfg.alpha_ahp * new_spikes
        self.spikes = new_spikes

        psi_wm = psi[self.sl_wm]
        self._last_psi_wm_tensor = psi_wm
        wm_in_ref = in_ref[self.sl_wm]
        wm_spiked = new_spikes[self.sl_wm] > 0.5
        z_next = self.beta[self.sl_wm] * self.z_alpha + d_wm
        z_next = torch.where(wm_in_ref, torch.zeros_like(z_next), z_next)
        self.e_alpha = self.cfg.rho_elig * self.e_alpha + z_next * psi_wm
        self.z_alpha = torch.where(wm_spiked, torch.zeros_like(z_next), z_next)

        t_val = float(tick_in_frame)
        self.frame_first_tick = torch.where(
            (new_spikes > 0.5) & (self.frame_first_tick > t_val),
            torch.full_like(self.frame_first_tick, t_val),
            self.frame_first_tick,
        )

        self.syn_z_pre = self.cfg.rho_z * self.syn_z_pre + pre_delayed
        if self.cfg.use_pre_centered_elig:
            self.syn_z_pre_bar = (1.0 - self.cfg.alpha_z_bar) * self.syn_z_pre_bar + self.cfg.alpha_z_bar * self.syn_z_pre
            z_eff = self.syn_z_pre - self.syn_z_pre_bar
        else:
            z_eff = self.syn_z_pre
        self.syn_elig = self.cfg.rho_elig * self.syn_elig + z_eff * psi[self.syn_dst]

        self.spike_hist[self.hist_ptr] = new_spikes
        self.hist_ptr = (self.hist_ptr + 1) % self.ring_len
        self.tick_count += 1
        self.frame_act_accum += new_spikes
        self.last_i_exc = i_exc
        self.last_i_inh = i_inh
        return new_spikes

    def _compute_wm_write_content(self, char_token_id: int | None, phi_t: torch.Tensor, content_mode: str) -> torch.Tensor:
        if content_mode == "char_code_diag":
            if char_token_id is None:
                return torch.zeros(self.wm_state_dim, device=self.device, dtype=torch.float32)
            c_vec = self.codec.encode_char_spike(char_token_id, self.device)
            return c_vec if self.wm_state_dim == 128 else c_vec.repeat(4)
        return phi_t

    @torch.no_grad()
    def _update_wm_gate(
        self,
        char_token_id: int | None,
        ctx_act: torch.Tensor,
        wm_policy_mode: str,
        wm_content_mode: str,
        explore: bool = True,
        oracle_action: int | None = None,
    ) -> dict[str, float | int]:
        self.wm_gate_calls += 1
        m_prev = self.wm_state.clone()
        feat = torch.mv(self.p_gate_proj, ctx_act)
        phi_t = torch.tanh(torch.mv(self.p_phi, ctx_act))
        self.last_phi = phi_t.clone()

        if wm_policy_mode == "no_wm":
            self.wm_state.zero_()
            return {"mode": 0, "mean_g": 0.0, "delta_norm": 0.0}

        content_vec = self._compute_wm_write_content(char_token_id, phi_t, wm_content_mode)

        if wm_policy_mode == "ideal_gate":
            a = int(oracle_action if oracle_action is not None else 0)
            if a == 1:
                self.wm_state = (1.0 - self.cfg.alpha_wm_write) * self.wm_state + self.cfg.alpha_wm_write * content_vec
                self.wm_effective_writes += 1
            else:
                self.wm_state = self.cfg.rho_hold * self.wm_state
            dn = float(torch.linalg.vector_norm(self.wm_state - m_prev).item())
            return {"mode": 1, "action": a, "mean_g": float(a == 1), "delta_norm": dn}

        if wm_policy_mode in ("discrete_4act_pbwm", "discrete_4act_random"):
            logits = torch.mv(self.w_gate_4, feat) + self.b_gate_4
            probs = torch.softmax(logits / max(0.2, self.cfg.gate_temp), dim=0)
            val = float((torch.dot(self.w_critic, feat) + self.b_critic[0]).item())
            if wm_policy_mode == "discrete_4act_random":
                a = int(torch.randint(0, 4, (1,), generator=self.torch_gen, device=self.device).item())
            else:
                a = int(torch.multinomial(probs, 1, generator=self.torch_gen).item()) if explore else int(torch.argmax(probs).item())
            if a == 0:
                self.wm_state = self.cfg.rho_hold * self.wm_state
            elif a == 1:
                self.wm_state = (1.0 - self.cfg.alpha_wm_write) * self.wm_state + self.cfg.alpha_wm_write * content_vec
                self.wm_effective_writes += 1
            elif a == 2:
                self.wm_state = self.cfg.rho_clear * self.wm_state
            else:
                self.wm_state = self.cfg.rho_neutral * self.wm_state
            one_hot = torch.zeros(4, device=self.device, dtype=torch.float32)
            one_hot[a] = 1.0
            grad_l = one_hot - probs
            self.e_gate_4 = self.cfg.rho_gate_elig * self.e_gate_4 + torch.outer(grad_l, feat)
            self.e_bg_4 = self.cfg.rho_gate_elig * self.e_bg_4 + grad_l
            self.e_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_critic + feat
            self.e_bc = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_bc + 1.0
            self.last_gate_val = val
            dn = float(torch.linalg.vector_norm(self.wm_state - m_prev).item())
            return {"mode": 2, "action": a, "mean_g": float(a == 1), "delta_norm": dn}

        g_raw = torch.sigmoid(torch.mv(self.w_g_soft, feat) + self.b_g_soft)
        if self.wm_arch == "indep_4x128_comp_write":
            sal = torch.abs(content_vec - m_prev).view(4, 128).mean(dim=1)
            w_comp = torch.softmax(sal / max(0.05, self.cfg.wm_comp_temp), dim=0) * 4.0
            g_t = torch.clamp(g_raw * w_comp.repeat_interleave(128), 0.0, 1.0)
        else:
            g_t = g_raw

        self.wm_state = (1.0 - g_t) * m_prev + g_t * content_vec
        local_drv = g_t * (1.0 - g_t) * (content_vec - m_prev)

        if wm_policy_mode == "soft_gated_decay":
            decay = self.cfg.rho_gate_elig * (1.0 - g_t)
            self.e_g_soft = decay[:, None] * self.e_g_soft + local_drv[:, None] * feat[None, :]
            self.e_bg_soft = decay * self.e_bg_soft + local_drv
        elif wm_policy_mode in ("soft_fixed_decay", "soft_scalar_rpe", "soft_time_shuffled_fb", "soft_zero_fb"):
            self.e_g_soft = self.cfg.rho_gate_elig * self.e_g_soft + local_drv[:, None] * feat[None, :]
            self.e_bg_soft = self.cfg.rho_gate_elig * self.e_bg_soft + local_drv

        if wm_policy_mode == "soft_scalar_rpe":
            self.last_gate_val = float((torch.dot(self.w_critic, feat) + self.b_critic[0]).item())
            self.e_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_critic + feat
            self.e_bc = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_bc + 1.0

        self.e_g_soft_norm_last = float(torch.linalg.vector_norm(self.e_g_soft).item())

        delta_s = torch.abs(self.wm_state - m_prev).view(self.wm_n_state_slots, self.wm_slot_vec_dim).mean(dim=1).cpu().numpy()
        g_s = g_t.view(self.wm_n_state_slots, self.wm_slot_vec_dim).mean(dim=1).cpu().numpy()
        self.wm_slot_delta_sum += delta_s
        self.wm_slot_write_mass += g_s
        if self.wm_n_state_slots >= 2 and float(g_s.sum()) > 1e-8:
            p_s = g_s / float(g_s.sum())
            self.wm_top1_sel_sum += float(p_s.max())
            p_s = np.clip(p_s, 1e-8, 1.0)
            self.wm_write_ent_sum += float(-np.sum(p_s * np.log(p_s)))
            self.wm_write_ent_cnt += 1
        mean_g = float(g_t.mean().item())
        if mean_g > 0.01:
            self.wm_effective_writes += 1
        return {"mode": 3, "mean_g": mean_g, "delta_norm": float(np.sum(delta_s))}

    @torch.no_grad()
    def step_frame_with_wm(
        self,
        token_id: int | None,
        wm_policy_mode: str | None = None,
        wm_content_mode: str | None = None,
        t_frame: int | None = None,
        add_noise: bool = True,
        explore: bool = True,
        oracle_action: int | None = None,
        sample_idx: int = 0,
        step_idx: int = 0,
        ep_drive: torch.Tensor | None = None,
        noise_std_override: float | None = None,
        settle_frames: int | None = None,
        allow_fast_write: bool = True,
        is_gen_step: bool = False,
        freeze_r_bar_fast: bool = False,
    ) -> FrameSeal047:
        """Execute one sensory frame: (A) run ticks with W_eff, (B) seal prediction, (C) update H_fast from real spikes."""
        use_pol = wm_policy_mode if wm_policy_mode is not None else self.cfg.wm_policy_mode
        use_cnt = wm_content_mode if wm_content_mode is not None else self.cfg.wm_content_mode
        tf = int(t_frame or self.cfg.t_frame)
        n_settle = int(self.cfg.ep_settle_frames if settle_frames is None else settle_frames)
        self.frame_act_accum.zero_()
        self.frame_first_tick.fill_(float(tf + n_settle * tf))
        ext = None
        if token_id is not None or ep_drive is not None:
            ext = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
            if token_id is not None:
                ext[self.sl_char_in] = self.codec.encode_char_spike(token_id, self.device) * self.cfg.char_drive_gain
            if ep_drive is not None:
                ext[self.sl_ep] = ext[self.sl_ep] + ep_drive

        # Step A: compute W_eff once per frame (H only changes at frame boundary)
        w_eff = self._compute_effective_weights()
        for t_i in range(tf):
            self.step_one_tick(ext_current=ext, add_noise=add_noise, tick_in_frame=t_i, noise_std_override=noise_std_override, w_override=w_eff)
        for sf in range(n_settle):
            base_t = (sf + 1) * tf
            for t_i in range(tf):
                self.step_one_tick(ext_current=None, add_noise=add_noise, tick_in_frame=base_t + t_i, noise_std_override=noise_std_override, w_override=w_eff)

        if self._last_i_wm_tensor is not None:
            self.i_wm_rms_last = float(torch.sqrt((self._last_i_wm_tensor * self._last_i_wm_tensor).mean()).item())
        else:
            self.i_wm_rms_last = 0.0
        if self._last_psi_wm_tensor is not None:
            self.psi_wm_nonzero_frac_last = float((self._last_psi_wm_tensor > 0.0).float().mean().item())
        self.e_alpha_norm_last = float(torch.linalg.vector_norm(self.e_alpha).item())

        # Step B: seal prediction & traces BEFORE updating H_fast or W_long
        total_ticks = tf * (1 + n_settle)
        out_counts = self.frame_act_accum[self.sl_char_out].clone()
        first_ticks = self.frame_first_tick[self.sl_char_out].clone()
        tok_counts = out_counts[: self.n_out_used].view(self.vocab_size, self.pop_k).sum(dim=1).clone()
        frame_act = self.frame_act_accum / float(total_ticks)
        ctx_act = frame_act[self.sl_ctx].clone()
        ep_act = frame_act[self.sl_ep].clone()
        wm_act = frame_act[self.sl_wm].clone()

        ep_ft_vals = self.frame_first_tick[self.sl_ep]
        ep_spiked = ep_ft_vals < float(total_ticks)
        ep_first_t = float(ep_ft_vals[ep_spiked].min().item()) if bool(ep_spiked.any().item()) else float("inf")
        cin_ft_vals = self.frame_first_tick[self.sl_char_in]
        cin_spiked = cin_ft_vals < float(total_ticks)
        cin_first_t = float(cin_ft_vals[cin_spiked].min().item()) if bool(cin_spiked.any().item()) else float("inf")
        path_lat = (ep_first_t - cin_first_t) if (math.isfinite(ep_first_t) and math.isfinite(cin_first_t)) else float("inf")
        ep_active_cnt = int((ep_act > 1e-8).sum().item())

        pos_rng = make_pos_tie_rng(self.cfg.seed, sample_idx, step_idx)
        dec = self.codec.decode_from_output_spikes(out_counts, pop_k=self.pop_k, first_ticks=first_ticks, tie_rng=pos_rng)
        e_g_snap = self.e_g_soft.clone()
        e_bg_snap = self.e_bg_soft.clone()
        elig_snap = self.syn_elig.clone()
        e_alpha_snap = self.e_alpha.clone()

        wm_info = self._update_wm_gate(token_id, ctx_act, wm_policy_mode=use_pol, wm_content_mode=use_cnt, explore=explore, oracle_action=oracle_action)

        # Step C: Fast Hebbian update purely from real spiking activity (ZERO target injection)
        self._update_fast_hebbian(frame_act, allow_update=allow_fast_write, is_gen_step=is_gen_step, freeze_r_bar=freeze_r_bar_fast)

        if not self.eval_mode:
            self.ep_bar = (1.0 - self.cfg.alpha_ep_bar) * self.ep_bar + self.cfg.alpha_ep_bar * ep_act

        return FrameSeal047(
            out_counts=out_counts, tok_counts=tok_counts, first_ticks=first_ticks,
            pred_rate=out_counts / float(total_ticks), frame_act=frame_act,
            elig_snapshot=elig_snap, e_alpha_snap=e_alpha_snap,
            ctx_act=ctx_act, ep_act=ep_act, wm_act=wm_act,
            e_g_soft_snap=e_g_snap, e_bg_soft_snap=e_bg_snap,
            decode=dec, wm_action_info=wm_info,
            ep_first_spike_tick=ep_first_t, char_in_first_spike_tick=cin_first_t,
            ep_active_count=ep_active_cnt, ep_path_latency=path_lat,
        )

    @torch.no_grad()
    def apply_synapgenesis_update(
        self,
        seal: FrameSeal047,
        target_token_id: int,
        mode: str = "hybrid",
        provenance: Provenance = Provenance.REAL_ENV,
        wm_policy_mode: str | None = None,
        update_wm_gate: bool = True,
        reset_wm_traces: bool = False,
        lr_scale: float = 1.0,
    ) -> dict[str, object]:
        pol = PROVENANCE_MATRIX[provenance]
        use_pol = wm_policy_mode if wm_policy_mode is not None else self.cfg.wm_policy_mode
        if self.eval_mode or pol.g_cand == 0 or mode == "frozen_random":
            return {"loss_ce": 0.0, "bpc": 0.0, "delta_out_v": torch.zeros(self.vocab_size, device=self.device, dtype=torch.float32)}

        v = self.vocab_size
        logits = seal.tok_counts * (self.cfg.temp_sm / math.sqrt(float(self.pop_k)))
        probs = torch.softmax(logits, dim=0)
        tgt = torch.zeros(v, device=self.device, dtype=torch.float32)
        tgt[int(target_token_id)] = 1.0
        p_t = torch.clamp(probs[int(target_token_id)], min=1e-6)
        loss_ce = float(-torch.log(p_t).item())
        bpc = loss_ce / math.log(2.0)

        l_out_v = tgt - probs
        l_out_exp = l_out_v.repeat_interleave(self.pop_k)
        l_full = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        l_full[self.sl_char_out.start : self.sl_char_out.start + self.n_out_used] = l_out_exp

        l_self = torch.clamp(seal.frame_act - self.pred_rate_self, -self.cfg.delta_clip, self.cfg.delta_clip)
        l_self[self.sl_char_out] = 0.0
        l_self[self.sl_char_in] = 0.0
        l_self[self.sl_vis] = 0.0
        self.pred_rate_self = 0.90 * self.pred_rate_self + 0.10 * seal.frame_act

        if mode == "self_only":
            l_hid = l_self
        elif mode == "dfa_only":
            l_hid = torch.clamp(torch.mv(self.b_dfa, l_out_v), -self.cfg.delta_clip, self.cfg.delta_clip)
        elif mode == "hybrid":
            l_dfa = torch.clamp(torch.mv(self.b_dfa, l_out_v), -self.cfg.delta_clip, self.cfg.delta_clip)
            l_hid = self.cfg.lambda_self * l_self + self.cfg.lambda_dfa * l_dfa
        else:
            l_hid = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)

        eta_ro = self.cfg.eta_readout * float(lr_scale)
        eta_hd = self.cfg.eta_hidden * float(lr_scale)
        eta_ih = self.cfg.eta_inh * float(lr_scale)
        if mode == "readout_only":
            l_total = l_full
            eta_syn = torch.where(self.mask_dst_out, eta_ro, 0.0)
        else:
            l_total = l_full + l_hid
            eta_syn = torch.where(self.mask_dst_out, eta_ro, eta_hd)

        l_dst = l_total[self.syn_dst]
        dw_exc = eta_syn * l_dst * seal.elig_snapshot
        dw_inh = -eta_ih * l_dst * seal.elig_snapshot
        dw = torch.where(self.syn_is_exc, dw_exc, dw_inh) * self.syn_m_plastic

        if self.cfg.use_ctx_decorr and self.cfg.eta_decorr > 0.0 and mode != "readout_only":
            a_pre = seal.frame_act[self.syn_src] - self.r_bar[self.syn_src]
            a_post = seal.frame_act[self.syn_dst] - self.r_bar[self.syn_dst]
            decorr_term = -(self.cfg.eta_decorr * float(lr_scale)) * torch.clamp(a_pre * a_post, min=0.0, max=0.5)
            dw = dw + torch.where(self.mask_ctx_rec & self.syn_is_exc, decorr_term, torch.zeros_like(dw)) * self.syn_m_plastic

        self.syn_w = torch.clamp(self.syn_w + dw, min=0.0, max=self.cfg.w_max)

        if self.cfg.wm_gain_mode == "learnable" and mode != "readout_only" and use_pol != "no_wm":
            self.wm_alpha_update_steps += 1
            delta_a = float((self.cfg.eta_wm_alpha * float(lr_scale) * (l_total[self.sl_wm] * seal.e_alpha_snap).mean()).item())
            if abs(delta_a) > 1e-9 and self.wm_alpha_first_nonzero_step is None:
                self.wm_alpha_first_nonzero_step = int(self.wm_alpha_update_steps)
            self.wm_alpha = torch.clamp(self.wm_alpha + delta_a, min=0.0, max=self.cfg.wm_alpha_max)
            if float(self.wm_alpha.item()) > 0.01 and self.wm_alpha_first_gt_001_step is None:
                self.wm_alpha_first_gt_001_step = int(self.wm_alpha_update_steps)
            if self.wm_alpha_update_steps % 20 == 0 or self.wm_alpha_update_steps <= 5:
                self.wm_alpha_history.append(float(self.wm_alpha.item()))

        if self.cfg.use_out_bias:
            sl_o = slice(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used)
            out_b = self.b_bias[sl_o] + (eta_ro * 0.12) * l_out_exp
            if self.cfg.center_out_bias:
                out_b = out_b - out_b.mean()
            self.b_bias[sl_o] = torch.clamp(out_b, min=-self.cfg.out_bias_clip, max=self.cfg.out_bias_clip)

        if pol.g_homeo == 1:
            self.r_bar = (1.0 - self.cfg.alpha_r_bar) * self.r_bar + self.cfg.alpha_r_bar * seal.frame_act
            for idx, sl in enumerate(self.region_slices):
                r_mean = seal.frame_act[sl].mean()
                self.region_r_bar[idx] = (1.0 - self.cfg.alpha_r_region) * self.region_r_bar[idx] + self.cfg.alpha_r_region * r_mean
                if self.cfg.region_bg_mode == "region_adaptive":
                    if idx == 4 and not self.cfg.adapt_char_out_bg:
                        continue
                    err = self.region_targets[idx] - self.region_r_bar[idx]
                    self.region_b[idx] = torch.clamp(self.region_b[idx] + self.cfg.eta_b * err, min=0.0, max=self.cfg.b_max)

            if self.cfg.use_theta_homeo:
                if self.cfg.theta_align_region_targets:
                    tgt_vec = torch.full((self.n_total,), self.cfg.r_target, device=self.device, dtype=torch.float32)
                    for idx, sl in enumerate(self.region_slices):
                        tgt_vec[sl] = self.region_targets[idx]
                    self.theta = torch.clamp(self.theta + self.cfg.eta_theta * (self.r_bar - tgt_vec), self.cfg.theta_min, self.cfg.theta_max)
                else:
                    self.theta = torch.clamp(self.theta + self.cfg.eta_theta * (self.r_bar - self.cfg.r_target), self.cfg.theta_min, self.cfg.theta_max)
                if self.cfg.use_out_homeo:
                    sl_o = slice(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used)
                    self.theta[sl_o] = torch.clamp(
                        self.theta[sl_o] + self.cfg.eta_out_homeo * (self.r_bar[sl_o] - self.cfg.r_out_target),
                        self.cfg.theta_min,
                        self.cfg.theta_max,
                    )

        if update_wm_gate:
            ok = (not seal.decode.is_zero) and seal.decode.token_id == int(target_token_id)
            self.apply_wm_gate_feedback(
                l_out_v.detach(),
                seal.e_g_soft_snap,
                seal.e_bg_soft_snap,
                reward=(1.0 if ok else -1.0),
                wm_policy_mode=use_pol,
                reset_traces=reset_wm_traces,
            )

        return {"loss_ce": loss_ce, "bpc": bpc, "delta_out_v": l_out_v.detach()}

    @torch.no_grad()
    def apply_wm_gate_feedback(
        self,
        delta_out_v: torch.Tensor,
        e_g_sealed: torch.Tensor,
        e_bg_sealed: torch.Tensor,
        reward: float = 0.0,
        wm_policy_mode: str | None = None,
        reset_traces: bool = False,
    ) -> None:
        use_pol = wm_policy_mode if wm_policy_mode is not None else self.cfg.wm_policy_mode
        if self.eval_mode or use_pol in ("soft_frozen_gate", "soft_zero_fb", "discrete_4act_random", "ideal_gate", "no_wm"):
            if reset_traces:
                self.reset_gate_traces()
            return

        if use_pol == "discrete_4act_pbwm":
            adv = float(reward) - self.last_gate_val
            self.w_gate_4 = torch.clamp(self.w_gate_4 + self.cfg.eta_gate * adv * self.e_gate_4, -2.5, 2.5)
            self.b_gate_4 = torch.clamp(self.b_gate_4 + self.cfg.eta_gate * adv * self.e_bg_4, -2.5, 2.5)
            self.w_critic = torch.clamp(self.w_critic + self.cfg.eta_critic * adv * self.e_critic, -2.5, 2.5)
            self.b_critic = torch.clamp(self.b_critic + self.cfg.eta_critic * adv * self.e_bc, -2.5, 2.5)
            if reset_traces:
                self.reset_gate_traces()
            return

        if use_pol == "soft_scalar_rpe":
            adv = float(reward) - self.last_gate_val
            self.m_fb_norm_last = abs(adv)
            eta = self.cfg.eta_wm_soft
            self.w_g_soft = torch.clamp(self.w_g_soft + eta * adv * e_g_sealed, -2.5, 2.5)
            self.b_g_soft = torch.clamp(self.b_g_soft + eta * adv * e_bg_sealed, -2.5, 2.5)
            self.w_critic = torch.clamp(self.w_critic + self.cfg.eta_critic * adv * self.e_critic, -2.5, 2.5)
            self.b_critic = torch.clamp(self.b_critic + self.cfg.eta_critic * adv * self.e_bc, -2.5, 2.5)
            if reset_traces:
                self.reset_gate_traces()
            return

        self.delta_hist[self.delta_hist_ptr] = delta_out_v.detach()
        self.delta_hist_ptr = (self.delta_hist_ptr + 1) % self.delta_hist_len
        self.delta_hist_count = min(self.delta_hist_len, self.delta_hist_count + 1)

        if use_pol == "soft_time_shuffled_fb":
            if self.delta_hist_count < 4:
                if reset_traces:
                    self.reset_gate_traces()
                return
            slot = int(torch.randint(0, self.delta_hist_count, (1,), generator=self.fb_rng, device=self.device).item())
            d_use = self.delta_hist[slot]
        else:
            d_use = delta_out_v

        m_fb = torch.mv(self.b_wm_soft, d_use)
        self.m_fb_norm_last = float(torch.linalg.vector_norm(m_fb).item())
        eta = self.cfg.eta_wm_soft
        self.w_g_soft = torch.clamp(self.w_g_soft + eta * m_fb[:, None] * e_g_sealed, -2.5, 2.5)
        self.b_g_soft = torch.clamp(self.b_g_soft + eta * m_fb * e_bg_sealed, -2.5, 2.5)
        if reset_traces:
            self.reset_gate_traces()

    # ------------------------------------------------------------------
    # Stage 1/4: Hard P_ep validity guard & multi-step attractor-chain sleep
    # ------------------------------------------------------------------
    def clear_ep_cues(self) -> None:
        self.ep_cues.clear()

    @torch.no_grad()
    def record_ep_cue(
        self,
        ep_act: torch.Tensor,
        encode_mode: str | None = None,
        span_frames: int = 1,
    ) -> tuple[EpCueRecord047 | None, bool]:
        if float(ep_act.abs().sum().item()) <= 1e-8:
            self.ep_silent_rejects += 1
            return None, False

        em = encode_mode if encode_mode is not None else self.cfg.ep_encode_mode
        if em == "raw_topk":
            score = torch.clamp(ep_act, 0.0, 1.0)
        elif em == "centered_topk":
            score = torch.relu(ep_act - self.ep_bar)
        else:
            diff = torch.relu(ep_act - self.ep_bar)
            pos_mean = diff.mean()
            score = torch.relu(diff - self.cfg.ep_comp_beta * pos_mean)

        pos_mask = score > 1e-8
        n_pos = int(pos_mask.sum().item())
        if n_pos == 0:
            self.ep_silent_rejects += 1
            return None, False

        k = min(int(self.cfg.ep_cue_k), n_pos)
        vals, idxs = torch.topk(score, k=k)
        v_max = torch.clamp(vals.max(), min=1e-6)
        q_vals = torch.clamp(torch.round((vals / v_max) * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
        u_idxs = idxs.to(torch.int32).cpu().numpy().astype(np.uint16)
        rec = EpCueRecord047(indices=u_idxs, values=q_vals, span_frames=int(span_frames))
        if len(self.ep_cues) >= int(self.cfg.ep_cue_max):
            self.ep_cues.pop(0)
        self.ep_cues.append(rec)
        self.ep_valid_records += 1
        return rec, True

    def ep_cue_stats(self) -> dict[str, float | int]:
        n = len(self.ep_cues)
        mean_k = float(np.mean([len(c.indices) for c in self.ep_cues])) if n > 0 else 0.0
        total_b = sum(c.byte_size() for c in self.ep_cues)
        return {
            "n_cues": n,
            "total_bytes": int(total_b),
            "bytes_per_cue": float(total_b / n) if n > 0 else 0.0,
            "sparsity": float(mean_k / self.cfg.n_ep_pop),
            "ep_silent_rejects": int(self.ep_silent_rejects),
            "ep_valid_records": int(self.ep_valid_records),
        }

    def cue_to_ep_drive(self, rec: EpCueRecord047, shuffle_cue: bool = False) -> torch.Tensor:
        ep_vec = torch.zeros(self.cfg.n_ep_pop, device=self.device, dtype=torch.float32)
        idxs = rec.indices.astype(np.int64).copy()
        vals = rec.values.astype(np.float32) / 255.0
        if shuffle_cue:
            idxs = self.sleep_rng.integers(0, self.cfg.n_ep_pop, size=len(idxs), dtype=np.int64)
        ep_vec[torch.from_numpy(idxs).to(self.device)] = torch.from_numpy(vals).to(self.device) * self.cfg.ep_cue_drive_gain
        return ep_vec

    @torch.no_grad()
    def run_multistep_sleep_episode(
        self,
        mode: str,
        k_steps: int = 1,
        cue_idx: int | None = None,
        shuffle_cue: bool = False,
        consolidate: bool = True,
        sample_idx: int = 0,
        diagnostic_allowed_chars: set[str] | None = None,
    ) -> dict[str, object]:
        """Multi-step attractor-chain sleep episode (k ∈ {1,3,6}) with ZERO cached target sequences.

        `diagnostic_allowed_chars` is strictly read-only post-hoc telemetry for measuring false_traj_rate;
        it NEVER gates consolidation or synaptic updates.
        """
        k_max = max(1, int(k_steps))
        ep_drive = None
        noise_override = None
        if mode == "endogenous_cued" and len(self.ep_cues) > 0:
            ci = int(cue_idx % len(self.ep_cues)) if cue_idx is not None else int(self.sleep_rng.integers(0, len(self.ep_cues)))
            ep_drive = self.cue_to_ep_drive(self.ep_cues[ci], shuffle_cue=shuffle_cue)
        elif mode == "random_noise":
            ref_vals = self.ep_cues[0].values.astype(np.float32) / 255.0 if len(self.ep_cues) > 0 else np.full(int(self.cfg.ep_cue_k), 0.3, dtype=np.float32)
            rand_idx = self.sleep_rng.choice(self.cfg.n_ep_pop, size=len(ref_vals), replace=False)
            ep_vec = torch.zeros(self.cfg.n_ep_pop, device=self.device, dtype=torch.float32)
            ep_vec[torch.from_numpy(rand_idx.astype(np.int64)).to(self.device)] = torch.from_numpy(ref_vals).to(self.device) * self.cfg.ep_cue_drive_gain
            ep_drive = ep_vec
        elif mode == "spontaneous":
            noise_override = max(0.04, self.cfg.bg_noise_std * self.cfg.sleep_noise_mult)
        else:
            return {"actual_steps": 0, "consolidations": 0, "false_traj": False, "win_ids": [], "margins": []}

        self.reset_dynamics(reset_wm=True, reset_fast=False)
        cur_tok: int | None = None
        win_ids: list[int] = []
        margins: list[float] = []
        cons_cnt = 0
        steps_exec = 0

        for step_i in range(k_max):
            # Cue drives step 0; subsequent steps self-propagate via decoded spike output token (attractor chain)
            use_ep = ep_drive if step_i == 0 else None
            seal = self.step_frame_with_wm(
                cur_tok, wm_policy_mode="no_wm", add_noise=True,
                ep_drive=use_ep, noise_std_override=noise_override,
                sample_idx=sample_idx, step_idx=step_i,
                allow_fast_write=False, is_gen_step=(step_i > 0),
            )
            steps_exec += 1
            dec = seal.decode
            margins.append(float(dec.margin))
            win_ids.append(int(dec.token_id))

            if consolidate and (not self.eval_mode) and (not dec.is_zero) and dec.margin >= self.cfg.sleep_min_margin:
                probs = torch.softmax(seal.tok_counts * (self.cfg.temp_sm / math.sqrt(float(self.pop_k))), dim=0)
                self_tgt = torch.zeros(self.vocab_size, device=self.device, dtype=torch.float32)
                self_tgt[dec.token_id] = 1.0
                l_out_v = self_tgt - probs
                l_full = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
                l_full[self.sl_char_out.start : self.sl_char_out.start + self.n_out_used] = l_out_v.repeat_interleave(self.pop_k)
                dw = self.cfg.eta_sleep_consolidate * l_full[self.syn_dst] * seal.elig_snapshot
                dw = torch.where(self.mask_dst_out & self.syn_is_exc, dw, torch.zeros_like(dw)) * self.syn_m_plastic
                self.syn_w = torch.clamp(self.syn_w + dw, min=0.0, max=self.cfg.w_max)
                self.sleep_consolidations += 1
                cons_cnt += 1

            if dec.is_zero or dec.token_id == self.codec.eos_id:
                break
            cur_tok = int(dec.token_id)

        false_traj = False
        if diagnostic_allowed_chars is not None and len(win_ids) > 0:
            gen_txt = self.codec.decode_ids([w for w in win_ids if w >= 0], stop_at_eos=True)
            if len(gen_txt) == 0 or any(ch not in diagnostic_allowed_chars for ch in gen_txt):
                false_traj = True

        return {
            "actual_steps": steps_exec,
            "consolidations": cons_cnt,
            "false_traj": false_traj,
            "win_ids": win_ids,
            "margins": margins,
        }

    # Backward-compatible single-step wrapper
    @torch.no_grad()
    def run_sleep_step(self, mode: str, cue_idx: int | None = None, shuffle_cue: bool = False, consolidate: bool = True, sample_idx: int = 0) -> dict[str, float | int | bool]:
        ep = self.run_multistep_sleep_episode(mode=mode, k_steps=1, cue_idx=cue_idx, shuffle_cue=shuffle_cue, consolidate=consolidate, sample_idx=sample_idx)
        return {
            "consolidated": bool(int(ep["consolidations"]) > 0),  # type: ignore[arg-type]
            "margin": float(ep["margins"][0]) if ep["margins"] else 0.0,  # type: ignore[index]
            "win_id": int(ep["win_ids"][0]) if ep["win_ids"] else -1,  # type: ignore[index]
        }

    # ------------------------------------------------------------------
    # Natural text scoring & full-chapter evaluation (BIO-0047 §5)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score_next_char_bpc(self, seal: FrameSeal047, target_token_id: int) -> tuple[float, int]:
        logits = seal.tok_counts * (self.cfg.temp_sm / math.sqrt(float(self.pop_k)))
        probs = torch.softmax(logits, dim=0)
        p_t = float(torch.clamp(probs[int(target_token_id)], min=1e-6).item())
        bpc = -math.log2(p_t)
        hit = int((not seal.decode.is_zero) and seal.decode.token_id == int(target_token_id))
        return bpc, hit

    @torch.no_grad()
    def eval_stream_bpc_full(
        self,
        text: str,
        t_frame: int = 8,
        reset_before: bool = True,
        allow_fast_update: bool = False,
        window_size: int = 1000,
    ) -> dict[str, object]:
        """Evaluate full chapter with frozen W_long (optionally allowing online Fast Hebbian updates).

        NOTE: Caller must manage eval_context() or snapshot/restore if keeping W_long/state isolated.
        """
        ids = self.codec.encode_ids(text)
        if len(ids) < 2:
            return {"n_chars": 0, "bpc": 0.0, "acc": 0.0, "window_min_bpc": 0.0}
        if reset_before:
            self.reset_dynamics(reset_wm=True, reset_fast=True)
        prev_eval = self.eval_mode
        self.eval_mode = True
        bpc_sum = 0.0
        hits = 0
        n = len(ids) - 1
        win_bpcs: list[float] = []
        w_sum = 0.0
        w_cnt = 0
        try:
            for pos in range(n):
                seal = self.step_frame_with_wm(
                    ids[pos], wm_policy_mode="no_wm", t_frame=t_frame,
                    add_noise=False, explore=False, sample_idx=pos // 1000, step_idx=pos % 1000,
                    allow_fast_write=allow_fast_update, is_gen_step=False, freeze_r_bar_fast=True,
                )
                b, h = self.score_next_char_bpc(seal, ids[pos + 1])
                bpc_sum += b
                hits += h
                w_sum += b
                w_cnt += 1
                if w_cnt >= window_size:
                    win_bpcs.append(float(w_sum / w_cnt))
                    w_sum = 0.0
                    w_cnt = 0
            if w_cnt > 0 and len(win_bpcs) == 0:
                win_bpcs.append(float(w_sum / w_cnt))
        finally:
            self.eval_mode = prev_eval
        return {
            "n_chars": int(n),
            "bpc": float(bpc_sum / n),
            "acc": float(hits / n),
            "window_min_bpc": float(min(win_bpcs)) if win_bpcs else float(bpc_sum / n),
            "window_bpcs": win_bpcs,
            "fast_write_count": int(self.fast_write_count),
        }

    def save_checkpoint(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "syn_w": self.syn_w.detach().cpu().to(torch.float16),
            "theta": self.theta.detach().cpu(),
            "r_bar": self.r_bar.detach().cpu(),
            "r_bar_fast": self.r_bar_fast.detach().cpu(),
            "b_bias": self.b_bias.detach().cpu(),
            "region_b": self.region_b.detach().cpu(),
            "region_r_bar": self.region_r_bar.detach().cpu(),
            "pred_rate_self": self.pred_rate_self.detach().cpu(),
            "wm_alpha": self.wm_alpha.detach().cpu(),
            "w_g_soft": self.w_g_soft.detach().cpu(),
            "b_g_soft": self.b_g_soft.detach().cpu(),
            "ep_bar": self.ep_bar.detach().cpu(),
            "syn_z_pre_bar": self.syn_z_pre_bar.detach().cpu(),
        }
        torch.save(payload, p)

    def load_checkpoint(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.syn_w.copy_(payload["syn_w"].to(torch.float32))
        for k in ("theta", "r_bar", "r_bar_fast", "b_bias", "region_b", "region_r_bar", "pred_rate_self", "wm_alpha", "w_g_soft", "b_g_soft", "ep_bar", "syn_z_pre_bar"):
            if k in payload:
                getattr(self, k).copy_(payload[k])

    # ------------------------------------------------------------------
    # Pure-spike autoregressive generation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_from_spikes(
        self,
        prompt: str,
        max_len: int | None = None,
        add_noise: bool = False,
        wm_policy_mode: str | None = None,
        wm_content_mode: str | None = None,
        sample_idx: int = 0,
        reset_fast: bool = False,
        allow_fast_write: bool = True,
    ) -> dict[str, object]:
        limit = int(max_len or self.cfg.max_gen_len)
        use_pol = wm_policy_mode if wm_policy_mode is not None else self.cfg.wm_policy_mode
        use_cnt = wm_content_mode if wm_content_mode is not None else self.cfg.wm_content_mode
        prompt_ids = self.codec.encode_ids(prompt)
        gen_ids: list[int] = []
        stop_reason = "hard_cutoff"
        tie_steps = 0
        total_steps = 0

        with self.eval_context():
            self.reset_dynamics(reset_wm=True, reset_fast=reset_fast)
            seal: FrameSeal047 | None = None
            step_i = 0
            for tid in prompt_ids:
                seal = self.step_frame_with_wm(
                    tid, wm_policy_mode=use_pol, wm_content_mode=use_cnt,
                    add_noise=add_noise, explore=False, sample_idx=sample_idx, step_idx=step_i,
                    allow_fast_write=allow_fast_write, is_gen_step=False, freeze_r_bar_fast=True,
                )
                step_i += 1
            for _ in range(limit):
                if seal is None:
                    stop_reason = "silent"
                    break
                total_steps += 1
                dec = seal.decode
                if dec.is_zero:
                    stop_reason = "silent"
                    break
                tie_steps += int(dec.is_tie)
                if dec.token_id == self.codec.eos_id:
                    stop_reason = "eos"
                    break
                gen_ids.append(dec.token_id)
                seal = self.step_frame_with_wm(
                    dec.token_id, wm_policy_mode=use_pol, wm_content_mode=use_cnt,
                    add_noise=add_noise, explore=False, sample_idx=sample_idx, step_idx=step_i,
                    allow_fast_write=allow_fast_write, is_gen_step=True, freeze_r_bar_fast=True,
                )
                step_i += 1
            slot_info = self.slot_diagnostics()
        return {
            "prompt": prompt,
            "text": self.codec.decode_ids(gen_ids, stop_at_eos=True),
            "stop_reason": stop_reason,
            "len": len(gen_ids),
            "tie_steps": tie_steps,
            "total_gen_steps": total_steps,
            "wm_gate_calls": slot_info["wm_gate_calls"],
            "wm_effective_writes": slot_info["wm_effective_writes"],
        }
