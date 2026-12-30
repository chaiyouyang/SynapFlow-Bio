"""SynapGenesis045Substrate (Bio 0.4.5): unified WM pipeline, continuous soft-leak gating, 4 independent slots, distinctive episodic cues."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from .char_codec import EnglishCharCodec045, SpikeDecodeResult045, make_pos_tie_rng
from .config import PROVENANCE_MATRIX, Provenance, SynapGenesis045Config


@dataclass
class FrameSeal045:
    out_counts: torch.Tensor
    tok_counts: torch.Tensor
    first_ticks: torch.Tensor
    pred_rate: torch.Tensor
    frame_act: torch.Tensor
    elig_snapshot: torch.Tensor
    ctx_act: torch.Tensor
    ep_act: torch.Tensor
    wm_act: torch.Tensor
    e_g_soft_snap: torch.Tensor
    e_bg_soft_snap: torch.Tensor
    decode: SpikeDecodeResult045
    wm_action_info: dict[str, float | int]


@dataclass
class EpCueRecord045:
    """Compact sparse P_ep internal cue (NO ASCII text, NO target tokens, NO full trajectory)."""

    indices: np.ndarray     # uint16[k]
    values: np.ndarray      # uint8[k]
    span_frames: int = 1

    def byte_size(self) -> int:
        return int(self.indices.nbytes + self.values.nbytes + 2)


class SynapGenesis045Substrate:
    """Unified 4,096-neuron Scale-S recurrent SNN for Bio 0.4.5 (SynapGenesis)."""

    def __init__(self, cfg: SynapGenesis045Config | None = None, codec: EnglishCharCodec045 | None = None) -> None:
        self.cfg = cfg or SynapGenesis045Config()
        self.device = torch.device(self.cfg.device)
        self.codec = codec or EnglishCharCodec045(n_in_dim=self.cfg.n_char_in)
        self.vocab_size = self.codec.vocab_size
        self.pop_k = int(self.cfg.pop_k)

        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)
        self.fb_rng = torch.Generator(device=self.device)
        self.fb_rng.manual_seed(self.cfg.seed + 909)
        self.sleep_rng = np.random.default_rng(self.cfg.seed + 1909)

        self.n_total = int(self.cfg.n_total)
        self.n_exc = int(self.cfg.n_exc)
        self.n_inh = int(self.cfg.n_inh)
        assert self.n_total == 4096, f"Bio 0.4.5 requires exact 4,096 neurons, got {self.n_total}"

        off = 0
        self.sl_vis = slice(off, off + self.cfg.n_vis); off += self.cfg.n_vis
        self.sl_char_in = slice(off, off + self.cfg.n_char_in); off += self.cfg.n_char_in
        self.sl_ctx = slice(off, off + self.cfg.n_ctx); off += self.cfg.n_ctx
        self.sl_wm = slice(off, off + self.cfg.n_wm); off += self.cfg.n_wm
        self.sl_ep = slice(off, off + self.cfg.n_ep_pop); off += self.cfg.n_ep_pop
        self.sl_char_out = slice(off, off + self.cfg.n_char_out); off += self.cfg.n_char_out
        self.sl_act = slice(off, off + self.cfg.n_act); off += self.cfg.n_act
        assert off == self.n_exc
        self.sl_inh = slice(off, off + self.n_inh); off += self.cfg.n_inh
        assert off == self.n_total
        self.n_out_used = self.vocab_size * self.pop_k
        self.n_ctx_fast = self.cfg.n_ctx // 2
        self.sl_ctx_fast = slice(self.sl_ctx.start, self.sl_ctx.start + self.n_ctx_fast)
        self.sl_ctx_slow = slice(self.sl_ctx.start + self.n_ctx_fast, self.sl_ctx.stop)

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

        self.ring_len = int(self.cfg.d_max) + 1
        self.spike_hist = torch.zeros((self.ring_len, self.n_total), device=self.device, dtype=torch.float32)
        self.hist_ptr = 0
        self.tick_count = 0

        self.frame_act_accum = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.frame_first_tick = torch.full((self.n_total,), float(self.cfg.t_frame), device=self.device, dtype=torch.float32)
        self.last_i_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.last_i_inh = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.pred_rate_self = torch.full((self.n_total,), self.cfg.r_target, device=self.device, dtype=torch.float32)

        # Stage 3: WM Slot Architecture (capacity-transparent, zero manual entity-slot binding)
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

        gd = int(self.cfg.gate_lowdim)
        p_raw = torch.randn((gd, self.cfg.n_ctx), generator=self.torch_gen, device=self.device)
        p_mask = (torch.rand((gd, self.cfg.n_ctx), generator=self.torch_gen, device=self.device) < 0.25).float()
        self.p_gate_proj = p_raw * p_mask / math.sqrt(max(1.0, 0.25 * self.cfg.n_ctx))

        # Fixed internal content projection phi(a_t) = tanh(p_phi @ ctx_act) (NO raw char input code!)
        phi_raw = torch.randn((self.wm_state_dim, self.cfg.n_ctx), generator=self.torch_gen, device=self.device)
        phi_mask = (torch.rand((self.wm_state_dim, self.cfg.n_ctx), generator=self.torch_gen, device=self.device) < 0.12).float()
        self.p_phi = phi_raw * phi_mask * (4.0 / math.sqrt(max(1.0, 0.12 * self.cfg.n_ctx)))

        # Permanently fixed sparse B_wm matrix for continuous soft-leak gating (zero transpose, zero BPTT)
        v_sz = self.vocab_size
        bs_raw = torch.randn((self.wm_state_dim, v_sz), generator=self.torch_gen, device=self.device)
        bs_mask = (torch.rand((self.wm_state_dim, v_sz), generator=self.torch_gen, device=self.device) < self.cfg.b_wm_density).float()
        self.b_wm_soft = (bs_raw * bs_mask * (self.cfg.b_wm_scale / math.sqrt(max(1.0, self.cfg.b_wm_density * v_sz)))).clone()

        # Continuous soft-leak gate parameters & eligibility traces (BIO-0039 §1)
        self.w_g_soft = torch.randn((self.wm_state_dim, gd), generator=self.torch_gen, device=self.device) * 0.08
        self.b_g_soft = torch.full((self.wm_state_dim,), float(self.cfg.gate_init_bias), device=self.device, dtype=torch.float32)
        self.e_g_soft = torch.zeros((self.wm_state_dim, gd), device=self.device, dtype=torch.float32)
        self.e_bg_soft = torch.zeros(self.wm_state_dim, device=self.device, dtype=torch.float32)

        # Scalar critic for soft_scalar_rpe & discrete_4act_pbwm baselines
        self.w_gate_4 = torch.randn((4, gd), generator=self.torch_gen, device=self.device) * 0.05
        self.b_gate_4 = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.e_gate_4 = torch.zeros((4, gd), device=self.device, dtype=torch.float32)
        self.e_bg_4 = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.w_critic = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.b_critic = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.e_critic = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.e_bc = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.last_gate_val = 0.0

        # Ring buffer for soft_time_shuffled_fb control
        self.delta_hist_len = 32
        self.delta_hist = torch.zeros((self.delta_hist_len, v_sz), device=self.device, dtype=torch.float32)
        self.delta_hist_ptr = 0
        self.delta_hist_count = 0

        # P0-B mandatory telemetry counters
        self.wm_gate_calls = 0
        self.wm_effective_writes = 0
        self.wm_slot_delta_sum = np.zeros(self.wm_n_state_slots, dtype=np.float64)
        self.wm_slot_write_mass = np.zeros(self.wm_n_state_slots, dtype=np.float64)
        self.wm_write_ent_sum = 0.0
        self.wm_write_ent_cnt = 0

        # Stage 4: Running P_ep baseline for centered episodic coding
        self.ep_bar = torch.zeros(self.cfg.n_ep_pop, device=self.device, dtype=torch.float32)
        self.ep_cues: list[EpCueRecord045] = []
        self.sleep_consolidations = 0

        self._init_synapses()
        self._init_dfa_matrix()
        self._rebuild_masks()

        self.syn_z_pre = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_z_pre_bar = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_elig = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_m_plastic = torch.ones(self.n_syn, device=self.device, dtype=torch.float32)

        self.current_provenance = Provenance.REAL_ENV
        self.eval_mode = False

    def parameter_budget_report(self) -> dict[str, int]:
        wm_train = int(self.w_g_soft.numel() + self.b_g_soft.numel() + self.w_gate_4.numel() + self.b_gate_4.numel() + self.w_critic.numel() + self.b_critic.numel())
        wm_fixed = int(self.p_gate_proj.numel() + self.p_phi.numel() + self.b_wm_soft.numel())
        return {
            "n_neurons": int(self.n_total),
            "n_synapses": int(self.n_syn),
            "wm_arch_slots": int(self.wm_n_state_slots),
            "wm_slot_vec_dim": int(self.wm_slot_vec_dim),
            "wm_state_floats": int(self.wm_state_dim),
            "wm_trainable_params": wm_train,
            "wm_fixed_proj_params": wm_fixed,
        }

    def reset_wm_telemetry(self) -> None:
        self.wm_gate_calls = 0
        self.wm_effective_writes = 0
        self.wm_slot_delta_sum[:] = 0.0
        self.wm_slot_write_mass[:] = 0.0
        self.wm_write_ent_sum = 0.0
        self.wm_write_ent_cnt = 0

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
        return {
            "wm_gate_calls": int(self.wm_gate_calls),
            "wm_effective_writes": int(self.wm_effective_writes),
            "slot_delta_sums": [float(x) for x in self.wm_slot_delta_sum],
            "slot_utilization": [float(x) for x in util],
            "mean_write_entropy": mean_ent,
            "pairwise_slot_cos": pair_cos,
        }

    @torch.no_grad()
    def clear_wm_slot(self, slot_idx: int) -> None:
        if 0 <= slot_idx < self.wm_n_state_slots:
            a = slot_idx * self.wm_slot_vec_dim
            self.wm_state[a : a + self.wm_slot_vec_dim].zero_()

    @torch.no_grad()
    def swap_wm_slots(self, s1: int, s2: int) -> None:
        if s1 != s2 and 0 <= s1 < self.wm_n_state_slots and 0 <= s2 < self.wm_n_state_slots:
            d = self.wm_slot_vec_dim
            tmp = self.wm_state[s1 * d : (s1 + 1) * d].clone()
            self.wm_state[s1 * d : (s1 + 1) * d].copy_(self.wm_state[s2 * d : (s2 + 1) * d])
            self.wm_state[s2 * d : (s2 + 1) * d].copy_(tmp)

    def _rebuild_masks(self) -> None:
        self.mask_dst_out = (self.syn_dst >= self.sl_char_out.start) & (self.syn_dst < self.sl_char_out.stop)
        self.mask_src_ctx = (self.syn_src >= self.sl_ctx.start) & (self.syn_src < self.sl_ctx.stop)
        self.mask_dst_ctx = (self.syn_dst >= self.sl_ctx.start) & (self.syn_dst < self.sl_ctx.stop)
        self.mask_ctx_rec = self.mask_src_ctx & self.mask_dst_ctx
        self.mask_src_wm = (self.syn_src >= self.sl_wm.start) & (self.syn_src < self.sl_wm.stop)
        self.mask_dst_wm = (self.syn_dst >= self.sl_wm.start) & (self.syn_dst < self.sl_wm.stop)
        self.mask_src_ep = (self.syn_src >= self.sl_ep.start) & (self.syn_src < self.sl_ep.stop)

    def _init_synapses(self) -> None:
        rng = np.random.default_rng(self.cfg.seed + 17)
        target_total = int(self.cfg.n_synapses_init)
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

    def reset_dynamics(self, reset_wm: bool = True) -> None:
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

    def reset_gate_traces(self) -> None:
        self.e_g_soft.zero_()
        self.e_bg_soft.zero_()
        self.e_gate_4.zero_()
        self.e_bg_4.zero_()
        self.e_critic.zero_()
        self.e_bc.zero_()
        self.last_gate_val = 0.0

    def snapshot_full_state(self) -> dict[str, object]:
        return {
            "v": self.v.clone(), "spikes": self.spikes.clone(), "ref_cnt": self.ref_cnt.clone(),
            "ahp": self.ahp.clone(), "theta": self.theta.clone(), "r_bar": self.r_bar.clone(),
            "b_bias": self.b_bias.clone(), "spike_hist": self.spike_hist.clone(),
            "hist_ptr": int(self.hist_ptr), "tick_count": int(self.tick_count),
            "frame_act_accum": self.frame_act_accum.clone(), "frame_first_tick": self.frame_first_tick.clone(),
            "last_i_exc": self.last_i_exc.clone(), "last_i_inh": self.last_i_inh.clone(),
            "pred_rate_self": self.pred_rate_self.clone(),
            "wm_state": self.wm_state.clone(), "last_phi": self.last_phi.clone(),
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
            "syn_w": self.syn_w.clone(), "syn_z_pre": self.syn_z_pre.clone(),
            "syn_z_pre_bar": self.syn_z_pre_bar.clone(), "syn_elig": self.syn_elig.clone(),
            "syn_m_plastic": self.syn_m_plastic.clone(),
            "wm_gate_calls": int(self.wm_gate_calls),
            "wm_effective_writes": int(self.wm_effective_writes),
            "wm_slot_delta_sum": self.wm_slot_delta_sum.copy(),
            "wm_slot_write_mass": self.wm_slot_write_mass.copy(),
            "wm_write_ent_sum": float(self.wm_write_ent_sum),
            "wm_write_ent_cnt": int(self.wm_write_ent_cnt),
            "sleep_consolidations": int(self.sleep_consolidations),
            "eval_mode": bool(self.eval_mode),
        }

    def restore_full_state(self, snap: dict[str, object]) -> None:
        for k in (
            "v", "spikes", "ref_cnt", "ahp", "theta", "r_bar", "b_bias", "spike_hist",
            "frame_act_accum", "frame_first_tick", "last_i_exc", "last_i_inh", "pred_rate_self",
            "wm_state", "last_phi", "w_g_soft", "b_g_soft", "e_g_soft", "e_bg_soft",
            "w_gate_4", "b_gate_4", "e_gate_4", "e_bg_4", "w_critic", "b_critic",
            "e_critic", "e_bc", "delta_hist", "ep_bar",
            "syn_w", "syn_z_pre", "syn_z_pre_bar", "syn_elig", "syn_m_plastic",
        ):
            getattr(self, k).copy_(snap[k])
        self.hist_ptr = int(snap["hist_ptr"])  # type: ignore[arg-type]
        self.tick_count = int(snap["tick_count"])  # type: ignore[arg-type]
        self.delta_hist_ptr = int(snap["delta_hist_ptr"])  # type: ignore[arg-type]
        self.delta_hist_count = int(snap["delta_hist_count"])  # type: ignore[arg-type]
        self.last_gate_val = float(snap["last_gate_val"])  # type: ignore[arg-type]
        self.wm_rec_enabled = bool(snap["wm_rec_enabled"])
        self.wm_gate_calls = int(snap["wm_gate_calls"])  # type: ignore[arg-type]
        self.wm_effective_writes = int(snap["wm_effective_writes"])  # type: ignore[arg-type]
        self.wm_slot_delta_sum[:] = snap["wm_slot_delta_sum"]  # type: ignore[index]
        self.wm_slot_write_mass[:] = snap["wm_slot_write_mass"]  # type: ignore[index]
        self.wm_write_ent_sum = float(snap["wm_write_ent_sum"])  # type: ignore[arg-type]
        self.wm_write_ent_cnt = int(snap["wm_write_ent_cnt"])  # type: ignore[arg-type]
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
    ) -> torch.Tensor:
        read_slots = (self.hist_ptr - self.syn_delay) % self.ring_len
        pre_delayed = self.spike_hist[read_slots, self.syn_src]

        eff_w = self.syn_w * pre_delayed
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
        if self.wm_rec_enabled and self.cfg.wm_drive_gain > 0.0:
            i_ext[self.sl_wm] = i_ext[self.sl_wm] + self._compute_wm_drive_vec() * self.cfg.wm_drive_gain
        if self.cfg.bg_drive != 0.0:
            i_ext = i_ext + self.cfg.bg_drive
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

    @torch.no_grad()
    def _update_wm_gate(
        self,
        char_token_id: int | None,
        ctx_act: torch.Tensor,
        wm_mode: str,
        explore: bool = True,
        oracle_action: int | None = None,
    ) -> dict[str, float | int]:
        """Single unified WM gate update called by step_frame_with_wm() on every frame."""
        self.wm_gate_calls += 1
        m_prev = self.wm_state.clone()
        feat = torch.mv(self.p_gate_proj, ctx_act)
        phi_t = torch.tanh(torch.mv(self.p_phi, ctx_act))
        self.last_phi = phi_t.clone()

        if wm_mode == "no_wm":
            self.wm_state.zero_()
            return {"mode": 0, "mean_g": 0.0, "delta_norm": 0.0}

        if wm_mode == "ideal_gate_diag":
            a = int(oracle_action if oracle_action is not None else 0)
            if a == 1 and char_token_id is not None:
                c_vec = self.codec.encode_char_spike(char_token_id, self.device)
                if self.wm_state_dim == 128:
                    self.wm_state = (1.0 - self.cfg.alpha_wm_write) * self.wm_state + self.cfg.alpha_wm_write * c_vec
                else:
                    self.wm_state = (1.0 - self.cfg.alpha_wm_write) * self.wm_state + self.cfg.alpha_wm_write * c_vec.repeat(4)
                self.wm_effective_writes += 1
            else:
                self.wm_state = self.cfg.rho_hold * self.wm_state
            dn = float(torch.linalg.vector_norm(self.wm_state - m_prev).item())
            return {"mode": 1, "action": a, "mean_g": float(a == 1), "delta_norm": dn}

        if wm_mode in ("discrete_4act_pbwm", "discrete_4act_random"):
            logits = torch.mv(self.w_gate_4, feat) + self.b_gate_4
            probs = torch.softmax(logits / max(0.2, self.cfg.gate_temp), dim=0)
            val = float((torch.dot(self.w_critic, feat) + self.b_critic[0]).item())
            if wm_mode == "discrete_4act_random":
                a = int(torch.randint(0, 4, (1,), generator=self.torch_gen, device=self.device).item())
            else:
                a = int(torch.multinomial(probs, 1, generator=self.torch_gen).item()) if explore else int(torch.argmax(probs).item())
            if a == 0:
                self.wm_state = self.cfg.rho_hold * self.wm_state
            elif a == 1:
                self.wm_state = (1.0 - self.cfg.alpha_wm_write) * self.wm_state + self.cfg.alpha_wm_write * phi_t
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

        # Continuous soft-leak gating (BIO-0039 §1)
        g_raw = torch.sigmoid(torch.mv(self.w_g_soft, feat) + self.b_g_soft)
        if self.wm_arch == "indep_4x128_comp_write":
            sal = torch.abs(phi_t - m_prev).view(4, 128).mean(dim=1)
            w_comp = torch.softmax(sal / max(0.05, self.cfg.wm_comp_temp), dim=0) * 4.0
            g_t = torch.clamp(g_raw * w_comp.repeat_interleave(128), 0.0, 1.0)
        else:
            g_t = g_raw

        self.wm_state = (1.0 - g_t) * m_prev + g_t * phi_t
        local_drv = g_t * (1.0 - g_t) * (phi_t - m_prev)

        if wm_mode == "soft_gated_decay":
            decay = self.cfg.rho_gate_elig * (1.0 - g_t)
            self.e_g_soft = decay[:, None] * self.e_g_soft + local_drv[:, None] * feat[None, :]
            self.e_bg_soft = decay * self.e_bg_soft + local_drv
        elif wm_mode in ("soft_fixed_decay", "soft_scalar_rpe", "soft_time_shuffled_fb", "soft_zero_fb"):
            self.e_g_soft = self.cfg.rho_gate_elig * self.e_g_soft + local_drv[:, None] * feat[None, :]
            self.e_bg_soft = self.cfg.rho_gate_elig * self.e_bg_soft + local_drv

        if wm_mode == "soft_scalar_rpe":
            self.last_gate_val = float((torch.dot(self.w_critic, feat) + self.b_critic[0]).item())
            self.e_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_critic + feat
            self.e_bc = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_bc + 1.0

        # Telemetry per slot
        delta_s = torch.abs(self.wm_state - m_prev).view(self.wm_n_state_slots, self.wm_slot_vec_dim).mean(dim=1).cpu().numpy()
        g_s = g_t.view(self.wm_n_state_slots, self.wm_slot_vec_dim).mean(dim=1).cpu().numpy()
        self.wm_slot_delta_sum += delta_s
        self.wm_slot_write_mass += g_s
        if self.wm_n_state_slots >= 2 and float(g_s.sum()) > 1e-8:
            p_s = g_s / float(g_s.sum())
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
        wm_mode: str | None = None,
        t_frame: int | None = None,
        add_noise: bool = True,
        explore: bool = True,
        oracle_action: int | None = None,
        sample_idx: int = 0,
        step_idx: int = 0,
        ep_drive: torch.Tensor | None = None,
        noise_std_override: float | None = None,
    ) -> FrameSeal045:
        """Unified Bio 0.4.5 frame pipeline: spiking dynamics + WM gate + sealed eligibility + position-indexed RNG."""
        use_wm = wm_mode if wm_mode is not None else self.cfg.wm_mode
        tf = int(t_frame or self.cfg.t_frame)
        self.frame_act_accum.zero_()
        self.frame_first_tick.fill_(float(tf))
        ext = None
        if token_id is not None or ep_drive is not None:
            ext = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
            if token_id is not None:
                ext[self.sl_char_in] = self.codec.encode_char_spike(token_id, self.device) * self.cfg.char_drive_gain
            if ep_drive is not None:
                ext[self.sl_ep] = ext[self.sl_ep] + ep_drive
        for t_i in range(tf):
            self.step_one_tick(ext_current=ext, add_noise=add_noise, tick_in_frame=t_i, noise_std_override=noise_std_override)

        out_counts = self.frame_act_accum[self.sl_char_out].clone()
        first_ticks = self.frame_first_tick[self.sl_char_out].clone()
        tok_counts = out_counts[: self.n_out_used].view(self.vocab_size, self.pop_k).sum(dim=1).clone()
        frame_act = self.frame_act_accum / float(tf)
        ctx_act = frame_act[self.sl_ctx].clone()
        ep_act = frame_act[self.sl_ep].clone()
        wm_act = frame_act[self.sl_wm].clone()

        # Seal prediction & eligibility BEFORE advancing WM state for subsequent frames
        pos_rng = make_pos_tie_rng(self.cfg.seed, sample_idx, step_idx)
        dec = self.codec.decode_from_output_spikes(out_counts, pop_k=self.pop_k, first_ticks=first_ticks, tie_rng=pos_rng)
        e_g_snap = self.e_g_soft.clone()
        e_bg_snap = self.e_bg_soft.clone()
        elig_snap = self.syn_elig.clone()

        # Advance WM state causally (used by subsequent frames)
        wm_info = self._update_wm_gate(token_id, ctx_act, wm_mode=use_wm, explore=explore, oracle_action=oracle_action)

        # Update running P_ep mean baseline during non-eval frames (for centered episodic coding)
        if not self.eval_mode:
            self.ep_bar = (1.0 - self.cfg.alpha_ep_bar) * self.ep_bar + self.cfg.alpha_ep_bar * ep_act

        return FrameSeal045(
            out_counts=out_counts, tok_counts=tok_counts, first_ticks=first_ticks,
            pred_rate=out_counts / float(tf), frame_act=frame_act,
            elig_snapshot=elig_snap, ctx_act=ctx_act, ep_act=ep_act, wm_act=wm_act,
            e_g_soft_snap=e_g_snap, e_bg_soft_snap=e_bg_snap,
            decode=dec, wm_action_info=wm_info,
        )

    @torch.no_grad()
    def apply_synapgenesis_update(
        self,
        seal: FrameSeal045,
        target_token_id: int,
        mode: str = "hybrid",
        provenance: Provenance = Provenance.REAL_ENV,
        wm_mode: str | None = None,
        update_wm_gate: bool = True,
        reset_wm_traces: bool = False,
    ) -> dict[str, object]:
        pol = PROVENANCE_MATRIX[provenance]
        use_wm = wm_mode if wm_mode is not None else self.cfg.wm_mode
        if self.eval_mode or pol.g_cand == 0 or mode == "frozen_random":
            return {"loss_ce": 0.0, "delta_out_v": torch.zeros(self.vocab_size, device=self.device, dtype=torch.float32)}

        v = self.vocab_size
        logits = seal.tok_counts * (self.cfg.temp_sm / math.sqrt(float(self.pop_k)))
        probs = torch.softmax(logits, dim=0)
        tgt = torch.zeros(v, device=self.device, dtype=torch.float32)
        tgt[int(target_token_id)] = 1.0
        loss_ce = float(-torch.log(torch.clamp(probs[int(target_token_id)], min=1e-6)).item())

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

        if mode == "readout_only":
            l_total = l_full
            eta_syn = torch.where(self.mask_dst_out, self.cfg.eta_readout, 0.0)
        else:
            l_total = l_full + l_hid
            eta_syn = torch.where(self.mask_dst_out, self.cfg.eta_readout, self.cfg.eta_hidden)

        l_dst = l_total[self.syn_dst]
        dw_exc = eta_syn * l_dst * seal.elig_snapshot
        dw_inh = -self.cfg.eta_inh * l_dst * seal.elig_snapshot
        dw = torch.where(self.syn_is_exc, dw_exc, dw_inh) * self.syn_m_plastic

        if self.cfg.use_ctx_decorr and self.cfg.eta_decorr > 0.0 and mode != "readout_only":
            a_pre = seal.frame_act[self.syn_src] - self.r_bar[self.syn_src]
            a_post = seal.frame_act[self.syn_dst] - self.r_bar[self.syn_dst]
            decorr_term = -self.cfg.eta_decorr * torch.clamp(a_pre * a_post, min=0.0, max=0.5)
            dw = dw + torch.where(self.mask_ctx_rec & self.syn_is_exc, decorr_term, torch.zeros_like(dw)) * self.syn_m_plastic

        self.syn_w = torch.clamp(self.syn_w + dw, min=0.0, max=self.cfg.w_max)

        if self.cfg.use_out_bias:
            sl_o = slice(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used)
            out_b = self.b_bias[sl_o] + (self.cfg.eta_readout * 0.12) * l_out_exp
            if self.cfg.center_out_bias:
                out_b = out_b - out_b.mean()
            self.b_bias[sl_o] = torch.clamp(out_b, min=-self.cfg.out_bias_clip, max=self.cfg.out_bias_clip)

        if pol.g_homeo == 1:
            self.r_bar = (1.0 - self.cfg.alpha_r_bar) * self.r_bar + self.cfg.alpha_r_bar * seal.frame_act
            self.theta = torch.clamp(self.theta + self.cfg.eta_theta * (self.r_bar - self.cfg.r_target), self.cfg.theta_min, self.cfg.theta_max)
            if self.cfg.use_out_homeo:
                sl_o = slice(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used)
                self.theta[sl_o] = torch.clamp(
                    self.theta[sl_o] + self.cfg.eta_out_homeo * (self.r_bar[sl_o] - self.cfg.r_out_target),
                    self.cfg.theta_min,
                    self.cfg.theta_max,
                )

        # Apply causal WM gate update using sealed eligibility trace (BIO-0039 §1)
        if update_wm_gate:
            ok = (not seal.decode.is_zero) and seal.decode.token_id == int(target_token_id)
            self.apply_wm_gate_feedback(
                l_out_v.detach(),
                seal.e_g_soft_snap,
                seal.e_bg_soft_snap,
                reward=(1.0 if ok else -1.0),
                wm_mode=use_wm,
                reset_traces=reset_wm_traces,
            )

        return {"loss_ce": loss_ce, "delta_out_v": l_out_v.detach()}

    @torch.no_grad()
    def apply_wm_gate_feedback(
        self,
        delta_out_v: torch.Tensor,
        e_g_sealed: torch.Tensor,
        e_bg_sealed: torch.Tensor,
        reward: float = 0.0,
        wm_mode: str | None = None,
        reset_traces: bool = False,
    ) -> None:
        use_wm = wm_mode if wm_mode is not None else self.cfg.wm_mode
        if self.eval_mode or use_wm in ("soft_frozen_gate", "soft_zero_fb", "discrete_4act_random", "ideal_gate_diag", "no_wm"):
            if reset_traces:
                self.reset_gate_traces()
            return

        if use_wm == "discrete_4act_pbwm":
            adv = float(reward) - self.last_gate_val
            self.w_gate_4 = torch.clamp(self.w_gate_4 + self.cfg.eta_gate * adv * self.e_gate_4, -2.5, 2.5)
            self.b_gate_4 = torch.clamp(self.b_gate_4 + self.cfg.eta_gate * adv * self.e_bg_4, -2.5, 2.5)
            self.w_critic = torch.clamp(self.w_critic + self.cfg.eta_critic * adv * self.e_critic, -2.5, 2.5)
            self.b_critic = torch.clamp(self.b_critic + self.cfg.eta_critic * adv * self.e_bc, -2.5, 2.5)
            if reset_traces:
                self.reset_gate_traces()
            return

        if use_wm == "soft_scalar_rpe":
            adv = float(reward) - self.last_gate_val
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

        if use_wm == "soft_time_shuffled_fb":
            if self.delta_hist_count < 4:
                if reset_traces:
                    self.reset_gate_traces()
                return
            slot = int(torch.randint(0, self.delta_hist_count, (1,), generator=self.fb_rng, device=self.device).item())
            d_use = self.delta_hist[slot]
        else:
            d_use = delta_out_v

        m_fb = torch.mv(self.b_wm_soft, d_use)
        eta = self.cfg.eta_wm_soft
        self.w_g_soft = torch.clamp(self.w_g_soft + eta * m_fb[:, None] * e_g_sealed, -2.5, 2.5)
        self.b_g_soft = torch.clamp(self.b_g_soft + eta * m_fb * e_bg_sealed, -2.5, 2.5)
        if reset_traces:
            self.reset_gate_traces()

    # ------------------------------------------------------------------
    # Stage 4: Distinctive episodic coding & interleaved micro-sleep
    # ------------------------------------------------------------------
    def clear_ep_cues(self) -> None:
        self.ep_cues.clear()

    @torch.no_grad()
    def record_ep_cue(
        self,
        ep_act: torch.Tensor,
        encode_mode: str | None = None,
        span_frames: int = 1,
    ) -> EpCueRecord045:
        em = encode_mode if encode_mode is not None else self.cfg.ep_encode_mode
        if em == "raw_topk":
            score = torch.clamp(ep_act, 0.0, 1.0)
        elif em == "centered_topk":
            score = torch.relu(ep_act - self.ep_bar)
        else:
            # local_comp_sparse: centered deviation + local lateral inhibition
            diff = torch.relu(ep_act - self.ep_bar)
            pos_mean = diff.mean()
            score = torch.relu(diff - self.cfg.ep_comp_beta * pos_mean)

        k = min(int(self.cfg.ep_cue_k), int(self.cfg.n_ep_pop))
        vals, idxs = torch.topk(score, k=k)
        v_max = torch.clamp(vals.max(), min=1e-6)
        q_vals = torch.clamp(torch.round((vals / v_max) * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
        u_idxs = idxs.to(torch.int32).cpu().numpy().astype(np.uint16)
        rec = EpCueRecord045(indices=u_idxs, values=q_vals, span_frames=int(span_frames))
        if len(self.ep_cues) >= int(self.cfg.ep_cue_max):
            self.ep_cues.pop(0)
        self.ep_cues.append(rec)
        return rec

    def ep_cue_stats(self) -> dict[str, float | int]:
        n = len(self.ep_cues)
        if n == 0:
            return {"n_cues": 0, "total_bytes": 0, "bytes_per_cue": 0.0, "sparsity": 0.0}
        total_b = sum(c.byte_size() for c in self.ep_cues)
        mean_k = float(np.mean([len(c.indices) for c in self.ep_cues]))
        return {"n_cues": n, "total_bytes": int(total_b), "bytes_per_cue": float(total_b / n), "sparsity": float(mean_k / self.cfg.n_ep_pop)}

    def cue_to_ep_drive(self, rec: EpCueRecord045, shuffle_cue: bool = False) -> torch.Tensor:
        ep_vec = torch.zeros(self.cfg.n_ep_pop, device=self.device, dtype=torch.float32)
        idxs = rec.indices.astype(np.int64).copy()
        vals = rec.values.astype(np.float32) / 255.0
        if shuffle_cue:
            idxs = self.sleep_rng.integers(0, self.cfg.n_ep_pop, size=len(idxs), dtype=np.int64)
        ep_vec[torch.from_numpy(idxs).to(self.device)] = torch.from_numpy(vals).to(self.device) * self.cfg.ep_cue_drive_gain
        return ep_vec

    @torch.no_grad()
    def run_sleep_step(
        self,
        mode: str,
        cue_idx: int | None = None,
        shuffle_cue: bool = False,
        consolidate: bool = True,
        sample_idx: int = 0,
    ) -> dict[str, float | int | bool]:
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
            return {"consolidated": False, "margin": 0.0, "win_id": -1}

        self.reset_dynamics(reset_wm=True)
        seal = self.step_frame_with_wm(None, wm_mode="no_wm", add_noise=True, ep_drive=ep_drive, noise_std_override=noise_override, sample_idx=sample_idx, step_idx=0)
        dec = seal.decode
        did_cons = False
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
            did_cons = True
        return {"consolidated": did_cons, "margin": float(dec.margin), "win_id": int(dec.token_id)}

    # ------------------------------------------------------------------
    # Unified pure-spike autoregressive generation (ALWAYS calls step_frame_with_wm!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_from_spikes(
        self,
        prompt: str,
        max_len: int | None = None,
        add_noise: bool = False,
        wm_mode: str | None = None,
        sample_idx: int = 0,
    ) -> dict[str, object]:
        limit = int(max_len or self.cfg.max_gen_len)
        use_wm = wm_mode if wm_mode is not None else self.cfg.wm_mode
        prompt_ids = self.codec.encode_ids(prompt)
        gen_ids: list[int] = []
        stop_reason = "hard_cutoff"
        tie_steps = 0
        total_steps = 0
        ctx_trace: list[np.ndarray] = []
        tok_margin_trace: list[np.ndarray] = []

        with self.eval_context():
            self.reset_dynamics(reset_wm=True)
            seal: FrameSeal045 | None = None
            step_i = 0
            for tid in prompt_ids:
                seal = self.step_frame_with_wm(tid, wm_mode=use_wm, add_noise=add_noise, explore=False, sample_idx=sample_idx, step_idx=step_i)
                step_i += 1
            if seal is not None:
                ctx_trace.append(seal.ctx_act.detach().cpu().numpy())
            for _ in range(limit):
                if seal is None:
                    stop_reason = "silent"
                    break
                total_steps += 1
                dec = seal.decode
                tok_margin_trace.append(seal.tok_counts.detach().cpu().numpy())
                if dec.is_zero:
                    stop_reason = "silent"
                    break
                tie_steps += int(dec.is_tie)
                if dec.token_id == self.codec.eos_id:
                    stop_reason = "eos"
                    break
                gen_ids.append(dec.token_id)
                seal = self.step_frame_with_wm(dec.token_id, wm_mode=use_wm, add_noise=add_noise, explore=False, sample_idx=sample_idx, step_idx=step_i)
                ctx_trace.append(seal.ctx_act.detach().cpu().numpy())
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
            "ctx_trace": ctx_trace,
            "tok_counts_trace": tok_margin_trace,
        }
