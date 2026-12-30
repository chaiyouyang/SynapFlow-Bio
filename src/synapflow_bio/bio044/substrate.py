"""SynapGenesis044Substrate (Bio 0.4.4): B_wm 3-factor WM gating, P_ep sparse cue replay, fixed-budget rewiring, DC-cancel readout."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from .char_codec import EnglishCharCodec044, SpikeDecodeResult044
from .config import PROVENANCE_MATRIX, Provenance, SynapGenesis044Config


@dataclass
class FrameSeal044:
    out_counts: torch.Tensor
    tok_counts: torch.Tensor
    first_ticks: torch.Tensor
    pred_rate: torch.Tensor
    frame_act: torch.Tensor
    elig_snapshot: torch.Tensor
    ctx_act: torch.Tensor
    ep_act: torch.Tensor
    wm_act: torch.Tensor
    decode: SpikeDecodeResult044


@dataclass
class EpCueRecord:
    """Compact sparse P_ep internal cue (NO ASCII text, NO target tokens, NO full trajectory)."""

    indices: np.ndarray     # uint16[k] neuron indices inside P_ep (0..n_ep_pop-1)
    values: np.ndarray      # uint8[k] quantized amplitudes in [0, 255]
    span_frames: int = 1

    def byte_size(self) -> int:
        return int(self.indices.nbytes + self.values.nbytes + 2)


class SynapGenesis044Substrate:
    """Unified 4,096-neuron Scale-S recurrent SNN for Bio 0.4.4 (SynapGenesis)."""

    def __init__(self, cfg: SynapGenesis044Config | None = None, codec: EnglishCharCodec044 | None = None) -> None:
        self.cfg = cfg or SynapGenesis044Config()
        self.device = torch.device(self.cfg.device)
        self.codec = codec or EnglishCharCodec044(n_in_dim=self.cfg.n_char_in)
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
        assert self.n_total == 4096, f"Bio 0.4.4 requires exact 4,096 neurons, got {self.n_total}"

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

        # P0-2: Fixed sparse B_wm feedback + 1-hidden-layer gate + PBWM actor-critic fallback
        self.wm_latch = torch.zeros(self.cfg.n_char_in, device=self.device, dtype=torch.float32)
        self.wm_rec_enabled = True
        gd = int(self.cfg.gate_lowdim)
        p_raw = torch.randn((gd, self.cfg.n_ctx), generator=self.torch_gen, device=self.device)
        p_mask = (torch.rand((gd, self.cfg.n_ctx), generator=self.torch_gen, device=self.device) < 0.25).float()
        self.p_gate_proj = p_raw * p_mask / math.sqrt(max(1.0, 0.25 * self.cfg.n_ctx))

        # Permanently fixed sparse B_wm matrices (zero transpose of forward weights, zero BPTT)
        v_sz = self.vocab_size
        ba_raw = torch.randn((4, v_sz), generator=self.torch_gen, device=self.device)
        ba_mask = (torch.rand((4, v_sz), generator=self.torch_gen, device=self.device) < self.cfg.b_wm_density).float()
        self.b_wm_act = (ba_raw * ba_mask * (self.cfg.b_wm_scale / math.sqrt(max(1.0, self.cfg.b_wm_density * v_sz)))).clone()
        bh_raw = torch.randn((gd, v_sz), generator=self.torch_gen, device=self.device)
        bh_mask = (torch.rand((gd, v_sz), generator=self.torch_gen, device=self.device) < self.cfg.b_wm_density).float()
        self.b_wm_hid = (bh_raw * bh_mask * (self.cfg.b_wm_scale / math.sqrt(max(1.0, self.cfg.b_wm_density * v_sz)))).clone()

        # 1-hidden-layer B_wm 3-factor gate parameters
        self.w_g1 = torch.randn((gd, gd), generator=self.torch_gen, device=self.device) * 0.12
        self.b_g1 = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.w_g2 = torch.randn((4, gd), generator=self.torch_gen, device=self.device) * 0.08
        self.b_g2 = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.e_g1 = torch.zeros((gd, gd), device=self.device, dtype=torch.float32)
        self.e_bg1 = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.e_g2 = torch.zeros((4, gd), device=self.device, dtype=torch.float32)
        self.e_bg2 = torch.zeros(4, device=self.device, dtype=torch.float32)

        # Ring buffer for time_shuffled_feedback control (independent from B_wm)
        self.delta_hist_len = 32
        self.delta_hist = torch.zeros((self.delta_hist_len, v_sz), device=self.device, dtype=torch.float32)
        self.delta_hist_ptr = 0
        self.delta_hist_count = 0

        # Original Bio 0.4.3 PBWM parameters (for strict paired baseline comparison)
        self.w_gate = torch.randn((4, gd), generator=self.torch_gen, device=self.device) * 0.05
        self.b_gate = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.e_gate = torch.zeros((4, gd), device=self.device, dtype=torch.float32)
        self.e_b_gate = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.w_critic = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.b_critic = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.e_critic = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.e_b_critic = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.last_gate_val = 0.0

        # P0-4 sparse P_ep internal cue buffer
        self.ep_cues: list[EpCueRecord] = []
        self.sleep_consolidations = 0

        # P0-3 structural bookkeeping
        self.growth_events = 0
        self.sprouted_count = 0
        self.total_pruned = 0
        self.total_rewired = 0
        self.pruned_lifetime_sum = 0.0
        self.g_pressure_ctx = torch.zeros(self.cfg.n_ctx, device=self.device, dtype=torch.float32)

        self._init_synapses()
        self._init_dfa_matrix()
        self._rebuild_masks()

        self.syn_z_pre = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_z_pre_bar = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_elig = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_elig_ema = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_rare_hit = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_birth_step = torch.zeros(self.n_syn, device=self.device, dtype=torch.int64)
        self.syn_m_plastic = torch.ones(self.n_syn, device=self.device, dtype=torch.float32)

        self.current_provenance = Provenance.REAL_ENV
        self.eval_mode = False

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
        self.e_g1.zero_()
        self.e_bg1.zero_()
        self.e_g2.zero_()
        self.e_bg2.zero_()
        self.e_gate.zero_()
        self.e_b_gate.zero_()
        self.e_critic.zero_()
        self.e_b_critic.zero_()
        self.last_gate_val = 0.0
        if reset_wm:
            self.wm_latch.zero_()

    def reset_gate_traces(self) -> None:
        self.e_g1.zero_()
        self.e_bg1.zero_()
        self.e_g2.zero_()
        self.e_bg2.zero_()
        self.e_gate.zero_()
        self.e_b_gate.zero_()
        self.e_critic.zero_()
        self.e_b_critic.zero_()
        self.last_gate_val = 0.0

    def snapshot_full_state(self) -> dict[str, object]:
        return {
            "v": self.v.clone(), "spikes": self.spikes.clone(), "ref_cnt": self.ref_cnt.clone(),
            "ahp": self.ahp.clone(), "theta": self.theta.clone(), "r_bar": self.r_bar.clone(),
            "b_bias": self.b_bias.clone(), "spike_hist": self.spike_hist.clone(),
            "hist_ptr": int(self.hist_ptr), "tick_count": int(self.tick_count),
            "frame_act_accum": self.frame_act_accum.clone(), "frame_first_tick": self.frame_first_tick.clone(),
            "last_i_exc": self.last_i_exc.clone(), "last_i_inh": self.last_i_inh.clone(),
            "pred_rate_self": self.pred_rate_self.clone(), "wm_latch": self.wm_latch.clone(),
            "w_g1": self.w_g1.clone(), "b_g1": self.b_g1.clone(),
            "w_g2": self.w_g2.clone(), "b_g2": self.b_g2.clone(),
            "e_g1": self.e_g1.clone(), "e_bg1": self.e_bg1.clone(),
            "e_g2": self.e_g2.clone(), "e_bg2": self.e_bg2.clone(),
            "w_gate": self.w_gate.clone(), "b_gate": self.b_gate.clone(),
            "e_gate": self.e_gate.clone(), "e_b_gate": self.e_b_gate.clone(),
            "w_critic": self.w_critic.clone(), "b_critic": self.b_critic.clone(),
            "e_critic": self.e_critic.clone(), "e_b_critic": self.e_b_critic.clone(),
            "delta_hist": self.delta_hist.clone(),
            "delta_hist_ptr": int(self.delta_hist_ptr),
            "delta_hist_count": int(self.delta_hist_count),
            "last_gate_val": float(self.last_gate_val), "wm_rec_enabled": bool(self.wm_rec_enabled),
            "g_pressure_ctx": self.g_pressure_ctx.clone(),
            "syn_src": self.syn_src.clone(), "syn_dst": self.syn_dst.clone(),
            "syn_delay": self.syn_delay.clone(), "syn_sign": self.syn_sign.clone(),
            "syn_is_exc": self.syn_is_exc.clone(), "syn_w": self.syn_w.clone(),
            "syn_z_pre": self.syn_z_pre.clone(), "syn_z_pre_bar": self.syn_z_pre_bar.clone(),
            "syn_elig": self.syn_elig.clone(), "syn_elig_ema": self.syn_elig_ema.clone(),
            "syn_rare_hit": self.syn_rare_hit.clone(), "syn_birth_step": self.syn_birth_step.clone(),
            "syn_m_plastic": self.syn_m_plastic.clone(), "n_syn": int(self.n_syn),
            "growth_events": int(self.growth_events), "sprouted_count": int(self.sprouted_count),
            "total_pruned": int(self.total_pruned), "total_rewired": int(self.total_rewired),
            "pruned_lifetime_sum": float(self.pruned_lifetime_sum),
            "sleep_consolidations": int(self.sleep_consolidations),
            "eval_mode": bool(self.eval_mode),
        }

    def restore_full_state(self, snap: dict[str, object]) -> None:
        for k in (
            "v", "spikes", "ref_cnt", "ahp", "theta", "r_bar", "b_bias", "spike_hist",
            "frame_act_accum", "frame_first_tick", "last_i_exc", "last_i_inh", "pred_rate_self",
            "wm_latch", "w_g1", "b_g1", "w_g2", "b_g2", "e_g1", "e_bg1", "e_g2", "e_bg2",
            "w_gate", "b_gate", "e_gate", "e_b_gate", "w_critic", "b_critic",
            "e_critic", "e_b_critic", "delta_hist", "g_pressure_ctx",
        ):
            getattr(self, k).copy_(snap[k])
        self.hist_ptr = int(snap["hist_ptr"])  # type: ignore[arg-type]
        self.tick_count = int(snap["tick_count"])  # type: ignore[arg-type]
        self.delta_hist_ptr = int(snap["delta_hist_ptr"])  # type: ignore[arg-type]
        self.delta_hist_count = int(snap["delta_hist_count"])  # type: ignore[arg-type]
        self.last_gate_val = float(snap["last_gate_val"])  # type: ignore[arg-type]
        self.wm_rec_enabled = bool(snap["wm_rec_enabled"])
        self.sleep_consolidations = int(snap["sleep_consolidations"])  # type: ignore[arg-type]
        n_s = int(snap["n_syn"])  # type: ignore[arg-type]
        syn_keys = (
            "syn_src", "syn_dst", "syn_delay", "syn_sign", "syn_is_exc", "syn_w",
            "syn_z_pre", "syn_z_pre_bar", "syn_elig", "syn_elig_ema",
            "syn_rare_hit", "syn_birth_step", "syn_m_plastic",
        )
        if n_s != self.n_syn:
            for k in syn_keys:
                setattr(self, k, snap[k].clone())  # type: ignore[attr-defined]
            self.n_syn = n_s
            self._rebuild_masks()
        else:
            for k in syn_keys:
                getattr(self, k).copy_(snap[k])
        self.growth_events = int(snap["growth_events"])  # type: ignore[arg-type]
        self.sprouted_count = int(snap["sprouted_count"])  # type: ignore[arg-type]
        self.total_pruned = int(snap["total_pruned"])  # type: ignore[arg-type]
        self.total_rewired = int(snap["total_rewired"])  # type: ignore[arg-type]
        self.pruned_lifetime_sum = float(snap["pruned_lifetime_sum"])  # type: ignore[arg-type]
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

        # P0-1 shared feedforward inhibitory DC cancellation on P_char_out (label-free)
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
            i_ext[self.sl_wm] = i_ext[self.sl_wm] + self.wm_latch.repeat(self.cfg.n_wm_slots) * self.cfg.wm_drive_gain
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
    def run_frame_char(
        self,
        token_id: int | None,
        t_frame: int | None = None,
        add_noise: bool = True,
        tie_rng: np.random.Generator | None = None,
        ep_drive: torch.Tensor | None = None,
        noise_std_override: float | None = None,
    ) -> FrameSeal044:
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
        dec = self.codec.decode_from_output_spikes(out_counts, pop_k=self.pop_k, first_ticks=first_ticks, tie_rng=tie_rng)
        return FrameSeal044(
            out_counts=out_counts, tok_counts=tok_counts, first_ticks=first_ticks,
            pred_rate=out_counts / float(tf), frame_act=frame_act,
            elig_snapshot=self.syn_elig.clone(), ctx_act=frame_act[self.sl_ctx].clone(),
            ep_act=frame_act[self.sl_ep].clone(), wm_act=frame_act[self.sl_wm].clone(),
            decode=dec,
        )

    @torch.no_grad()
    def apply_synapgenesis_update(
        self,
        seal: FrameSeal044,
        target_token_id: int,
        mode: str = "hybrid",
        provenance: Provenance = Provenance.REAL_ENV,
        is_rare_event: bool = False,
    ) -> dict[str, object]:
        pol = PROVENANCE_MATRIX[provenance]
        if self.eval_mode or pol.g_cand == 0 or mode == "frozen_random":
            v = self.vocab_size
            return {"loss_ce": 0.0, "delta_out_v": torch.zeros(v, device=self.device, dtype=torch.float32)}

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
        self.g_pressure_ctx = 0.90 * self.g_pressure_ctx + 0.10 * torch.abs(l_self[self.sl_ctx])
        self.pred_rate_self = 0.90 * self.pred_rate_self + 0.10 * seal.frame_act

        l_hid = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        if mode == "self_only":
            l_hid = l_self
        elif mode == "dfa_only":
            l_hid = torch.clamp(torch.mv(self.b_dfa, l_out_v), -self.cfg.delta_clip, self.cfg.delta_clip)
        elif mode == "hybrid":
            l_dfa = torch.clamp(torch.mv(self.b_dfa, l_out_v), -self.cfg.delta_clip, self.cfg.delta_clip)
            l_hid = self.cfg.lambda_self * l_self + self.cfg.lambda_dfa * l_dfa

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

        # Label-free importance tracking for P0-3 fixed-budget rewiring
        abs_dw = torch.abs(dw)
        self.syn_elig_ema = (1.0 - self.cfg.alpha_elig_ema) * self.syn_elig_ema + self.cfg.alpha_elig_ema * abs_dw
        local_err_mag = float(torch.abs(l_self[self.sl_ctx]).mean().item())
        self.syn_rare_hit = self.cfg.rho_rare_hit * self.syn_rare_hit
        if is_rare_event or local_err_mag > 0.05:
            # Protect synapses actively contributing during high local surprise events (label-free!)
            self.syn_rare_hit = torch.clamp(self.syn_rare_hit + abs_dw * 10.0, max=5.0)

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
        return {"loss_ce": loss_ce, "delta_out_v": l_out_v.detach()}

    # ------------------------------------------------------------------
    # P0-2: Fixed sparse B_wm 3-factor WM gating & controls (BIO-0035 §2)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def wm_latch_cos_to_char(self, token_id: int) -> float:
        ref = self.codec.encode_char_spike(token_id, self.device)
        n1 = float(torch.linalg.vector_norm(self.wm_latch).item())
        n2 = float(torch.linalg.vector_norm(ref).item())
        if n1 < 1e-8 or n2 < 1e-8:
            return 0.0
        return float(torch.dot(self.wm_latch, ref).item() / (n1 * n2))

    @torch.no_grad()
    def wm_gate_step(
        self,
        char_token_id: int,
        ctx_act: torch.Tensor,
        mode: str = "b_wm_3factor",
        explore: bool = True,
        oracle_action: int | None = None,
    ) -> dict[str, float | int]:
        """Execute one causal WM gate step and record eligibility matching the exact executed action."""
        if mode == "no_wm":
            self.wm_latch.zero_()
            return {"action": 2, "salience": 0.0, "surp": 0.0}

        feat = torch.mv(self.p_gate_proj, ctx_act)
        dev = float(torch.linalg.vector_norm(ctx_act - self.r_bar[self.sl_ctx]).item())
        sal = max(0.2, min(3.0, dev))

        if mode == "ideal_gate_diag":
            action = int(oracle_action if oracle_action is not None else 0)
            self._apply_wm_action(action, char_token_id)
            return {"action": action, "salience": sal, "surp": dev}

        if mode == "surprise_only":
            action = 1 if dev > self.cfg.surprise_thresh else 0
            self._apply_wm_action(action, char_token_id)
            return {"action": action, "salience": sal, "surp": dev}

        if mode == "pbwm_current":
            logits = torch.mv(self.w_gate, feat) + self.b_gate
            probs = torch.softmax(logits / max(0.2, self.cfg.gate_temp), dim=0)
            val = float((torch.dot(self.w_critic, feat) + self.b_critic[0]).item())
            action = int(torch.multinomial(probs, 1, generator=self.torch_gen).item()) if explore else int(torch.argmax(probs).item())
            self._apply_wm_action(action, char_token_id)
            one_hot = torch.zeros(4, device=self.device, dtype=torch.float32)
            one_hot[action] = 1.0
            grad_logit = (one_hot - probs) * (sal if self.cfg.use_salience_elig else 1.0)
            self.e_gate = self.cfg.rho_gate_elig * self.e_gate + torch.outer(grad_logit, feat)
            self.e_b_gate = self.cfg.rho_gate_elig * self.e_b_gate + grad_logit
            self.e_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_critic + feat
            self.e_b_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_b_critic + 1.0
            self.last_gate_val = val
            return {"action": action, "salience": sal, "surp": dev, "value": val}

        # 1-hidden-layer gate used by b_wm_3factor and its paired feedback controls
        h_pre = torch.mv(self.w_g1, feat) + self.b_g1
        h_gate = torch.relu(h_pre)
        logits = torch.mv(self.w_g2, h_gate) + self.b_g2
        probs = torch.softmax(logits / max(0.2, self.cfg.gate_temp), dim=0)
        if mode == "frozen_gate":
            action = int(torch.argmax(probs).item())
            self._apply_wm_action(action, char_token_id)
            return {"action": action, "salience": sal, "surp": dev}

        action = int(torch.multinomial(probs, 1, generator=self.torch_gen).item()) if explore else int(torch.argmax(probs).item())
        self._apply_wm_action(action, char_token_id)

        mod = sal if mode == "surprise_plus_learned" else 1.0
        one_hot = torch.zeros(4, device=self.device, dtype=torch.float32)
        one_hot[action] = 1.0
        grad_out = (one_hot - probs) * mod
        h_mask = (h_pre > 0.0).float() * mod

        self.e_g2 = self.cfg.rho_gate_elig * self.e_g2 + torch.outer(grad_out, h_gate)
        self.e_bg2 = self.cfg.rho_gate_elig * self.e_bg2 + grad_out
        self.e_g1 = self.cfg.rho_gate_elig * self.e_g1 + torch.outer(h_mask, feat)
        self.e_bg1 = self.cfg.rho_gate_elig * self.e_bg1 + h_mask
        return {"action": action, "salience": sal, "surp": dev}

    def _apply_wm_action(self, action: int, char_token_id: int) -> None:
        if action == 0:
            self.wm_latch = self.cfg.rho_hold * self.wm_latch
        elif action == 1:
            self.wm_latch = (1.0 - self.cfg.alpha_wm_write) * self.wm_latch + self.cfg.alpha_wm_write * self.codec.encode_char_spike(char_token_id, self.device)
        elif action == 2:
            self.wm_latch = self.cfg.rho_clear * self.wm_latch
        else:
            self.wm_latch = self.cfg.rho_neutral * self.wm_latch

    @torch.no_grad()
    def apply_wm_3factor_feedback(
        self,
        delta_out_v: torch.Tensor,
        mode: str = "b_wm_3factor",
        reset_traces: bool = False,
    ) -> dict[str, float]:
        """Apply strictly causal 3-factor update: dw = eta * [B_wm @ delta_out] * elig."""
        if self.eval_mode or mode in ("zero_feedback", "frozen_gate", "surprise_only", "ideal_gate_diag", "no_wm", "pbwm_current"):
            if reset_traces:
                self.reset_gate_traces()
            return {"m_act_norm": 0.0, "m_hid_norm": 0.0}

        # Push current delta into ring buffer for time_shuffled_feedback control
        self.delta_hist[self.delta_hist_ptr] = delta_out_v.detach()
        self.delta_hist_ptr = (self.delta_hist_ptr + 1) % self.delta_hist_len
        self.delta_hist_count = min(self.delta_hist_len, self.delta_hist_count + 1)

        if mode == "time_shuffled_feedback":
            if self.delta_hist_count < 4:
                if reset_traces:
                    self.reset_gate_traces()
                return {"m_act_norm": 0.0, "m_hid_norm": 0.0}
            rand_slot = int(torch.randint(0, self.delta_hist_count, (1,), generator=self.fb_rng, device=self.device).item())
            d_use = self.delta_hist[rand_slot]
            m_act = torch.mv(self.b_wm_act, d_use)
            m_hid = torch.mv(self.b_wm_hid, d_use)
        else:
            m_act = torch.mv(self.b_wm_act, delta_out_v)
            m_hid = torch.mv(self.b_wm_hid, delta_out_v)
            if mode == "mag_matched_random_feedback":
                na = float(torch.linalg.vector_norm(m_act).item())
                nh = float(torch.linalg.vector_norm(m_hid).item())
                ra = torch.randn(m_act.shape, generator=self.fb_rng, device=self.device)
                rh = torch.randn(m_hid.shape, generator=self.fb_rng, device=self.device)
                m_act = ra * (na / max(1e-8, float(torch.linalg.vector_norm(ra).item())))
                m_hid = rh * (nh / max(1e-8, float(torch.linalg.vector_norm(rh).item())))

        eta = self.cfg.eta_wm_b
        self.w_g2 = torch.clamp(self.w_g2 + eta * m_act[:, None] * self.e_g2, -2.0, 2.0)
        self.b_g2 = torch.clamp(self.b_g2 + eta * m_act * self.e_bg2, -2.0, 2.0)
        self.w_g1 = torch.clamp(self.w_g1 + eta * 0.5 * m_hid[:, None] * self.e_g1, -2.0, 2.0)
        self.b_g1 = torch.clamp(self.b_g1 + eta * 0.5 * m_hid * self.e_bg1, -2.0, 2.0)

        m_a_n = float(torch.linalg.vector_norm(m_act).item())
        m_h_n = float(torch.linalg.vector_norm(m_hid).item())
        if reset_traces:
            self.reset_gate_traces()
        return {"m_act_norm": m_a_n, "m_hid_norm": m_h_n}

    @torch.no_grad()
    def apply_gate_reward(self, reward_m: float) -> None:
        """Apply scalar reward update for the original PBWM baseline only."""
        if self.eval_mode:
            return
        adv = float(reward_m) - self.last_gate_val
        self.w_gate = torch.clamp(self.w_gate + self.cfg.eta_gate * adv * self.e_gate, -2.0, 2.0)
        self.b_gate = torch.clamp(self.b_gate + self.cfg.eta_gate * adv * self.e_b_gate, -2.0, 2.0)
        self.w_critic = torch.clamp(self.w_critic + self.cfg.eta_critic * adv * self.e_critic, -2.0, 2.0)
        self.b_critic = torch.clamp(self.b_critic + self.cfg.eta_critic * adv * self.e_b_critic, -2.0, 2.0)
        self.reset_gate_traces()

    # ------------------------------------------------------------------
    # P0-4: Sparse P_ep internal cue buffer & 5-way bionic sleep (BIO-0035 §1)
    # ------------------------------------------------------------------
    def clear_ep_cues(self) -> None:
        self.ep_cues.clear()

    @torch.no_grad()
    def record_ep_cue(self, ep_act: torch.Tensor, span_frames: int = 1) -> EpCueRecord:
        """Store compact sparse top-k P_ep pulse indices + uint8 amplitudes (zero text/labels)."""
        k = min(int(self.cfg.ep_cue_k), int(self.cfg.n_ep_pop))
        vals, idxs = torch.topk(torch.clamp(ep_act, 0.0, 1.0), k=k)
        q_vals = torch.clamp(torch.round(vals * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
        u_idxs = idxs.to(torch.int32).cpu().numpy().astype(np.uint16)
        rec = EpCueRecord(indices=u_idxs, values=q_vals, span_frames=int(span_frames))
        if len(self.ep_cues) >= int(self.cfg.ep_cue_max):
            self.ep_cues.pop(0)
        self.ep_cues.append(rec)
        return rec

    def ep_cue_stats(self) -> dict[str, float | int]:
        n = len(self.ep_cues)
        if n == 0:
            return {"n_cues": 0, "total_bytes": 0, "bytes_per_cue": 0.0, "sparsity": 0.0, "mean_span_frames": 0.0}
        total_b = sum(c.byte_size() for c in self.ep_cues)
        mean_k = float(np.mean([len(c.indices) for c in self.ep_cues]))
        return {
            "n_cues": n,
            "total_bytes": int(total_b),
            "bytes_per_cue": float(total_b / n),
            "sparsity": float(mean_k / self.cfg.n_ep_pop),
            "mean_span_frames": float(np.mean([c.span_frames for c in self.ep_cues])),
        }

    def cue_to_ep_drive(self, rec: EpCueRecord, shuffle_cue: bool = False, delete_frac: float = 0.0) -> torch.Tensor:
        ep_vec = torch.zeros(self.cfg.n_ep_pop, device=self.device, dtype=torch.float32)
        idxs = rec.indices.astype(np.int64).copy()
        vals = rec.values.astype(np.float32) / 255.0
        if shuffle_cue:
            idxs = self.sleep_rng.integers(0, self.cfg.n_ep_pop, size=len(idxs), dtype=np.int64)
        if delete_frac > 0.0:
            keep = self.sleep_rng.random(len(idxs)) >= delete_frac
            idxs = idxs[keep]
            vals = vals[keep]
        if len(idxs) > 0:
            ep_vec[torch.from_numpy(idxs).to(self.device)] = torch.from_numpy(vals).to(self.device) * self.cfg.ep_cue_drive_gain
        return ep_vec

    @torch.no_grad()
    def run_sleep_step(
        self,
        mode: str,
        cue_idx: int | None = None,
        shuffle_cue: bool = False,
        delete_frac: float = 0.0,
        consolidate: bool = True,
    ) -> dict[str, float | int | bool]:
        """Run one unsupervised offline sleep reactivation step (zero ASCII / target labels)."""
        ep_drive = None
        noise_override = None
        if mode == "endogenous_cued_replay" and len(self.ep_cues) > 0:
            ci = int(cue_idx % len(self.ep_cues)) if cue_idx is not None else int(self.sleep_rng.integers(0, len(self.ep_cues)))
            ep_drive = self.cue_to_ep_drive(self.ep_cues[ci], shuffle_cue=shuffle_cue, delete_frac=delete_frac)
        elif mode == "random_noise_replay":
            # Activity-matched random 16-of-512 P_ep pattern
            if len(self.ep_cues) > 0:
                ref_vals = self.ep_cues[0].values.astype(np.float32) / 255.0
            else:
                ref_vals = np.full(int(self.cfg.ep_cue_k), 0.3, dtype=np.float32)
            rand_idx = self.sleep_rng.choice(self.cfg.n_ep_pop, size=len(ref_vals), replace=False)
            ep_vec = torch.zeros(self.cfg.n_ep_pop, device=self.device, dtype=torch.float32)
            ep_vec[torch.from_numpy(rand_idx.astype(np.int64)).to(self.device)] = (
                torch.from_numpy(ref_vals).to(self.device) * self.cfg.ep_cue_drive_gain
            )
            ep_drive = ep_vec
        elif mode == "spontaneous_replay":
            noise_override = self.cfg.bg_noise_std * self.cfg.sleep_noise_mult
        else:
            return {"consolidated": False, "margin": 0.0, "win_id": -1}

        self.reset_dynamics(reset_wm=True)
        seal = self.run_frame_char(None, add_noise=True, tie_rng=self.sleep_rng, ep_drive=ep_drive, noise_std_override=noise_override)
        dec = seal.decode
        did_cons = False
        if consolidate and (not self.eval_mode) and (not dec.is_zero) and dec.margin >= self.cfg.sleep_min_margin:
            # Strictly self-consistent Hebbian reinforcement (no external target label!)
            v_sz = self.vocab_size
            probs = torch.softmax(seal.tok_counts * (self.cfg.temp_sm / math.sqrt(float(self.pop_k))), dim=0)
            self_tgt = torch.zeros(v_sz, device=self.device, dtype=torch.float32)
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
    # P0-3: Fixed-budget (131,072) pruning + rewiring (STRICT ZERO LABEL)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def rewire_fixed_budget(
        self,
        seal: FrameSeal044,
        mode: str = "low_contrib_prune_local_err_regrow",
        n_rewire: int = 32,
        step_idx: int = 0,
        provenance: Provenance = Provenance.REAL_ENV,
    ) -> int:
        """Prune and regrow EXACTLY `n_rewire` plastic excitatory synapses in-place (zero label input)."""
        if self.eval_mode or PROVENANCE_MATRIX[provenance].g_ext_grow == 0 or n_rewire <= 0:
            return 0
        cand = torch.nonzero(self.syn_is_exc & (self.syn_m_plastic > 0.5), as_tuple=False).squeeze(-1)
        k = min(int(n_rewire), int(len(cand)))
        if k <= 0:
            return 0

        if mode == "rand_prune_rand_regrow":
            perm = torch.randperm(len(cand), generator=self.torch_gen, device=self.device)[:k]
            prune_idx = cand[perm]
        else:
            # Importance: |w| * (elig_ema + rare_hit_protection); NEVER prune solely by low firing rate
            score = torch.abs(self.syn_w[cand]) * (self.syn_elig_ema[cand] + self.cfg.rare_hit_weight * self.syn_rare_hit[cand])
            prune_idx = cand[torch.topk(score, k=k, largest=False).indices]

        lifetimes = (int(step_idx) - self.syn_birth_step[prune_idx]).clamp(min=0).float()
        self.pruned_lifetime_sum += float(lifetimes.sum().item())

        if mode == "low_contrib_prune_local_err_regrow":
            score_src = seal.ctx_act * self.g_pressure_ctx
            k_active = int((score_src > 0.0).sum().item())
            if k_active >= k:
                new_src = torch.topk(score_src, k=k).indices + self.sl_ctx.start
            else:
                new_src = torch.randint(self.sl_ctx.start, self.sl_ctx.stop, (k,), generator=self.torch_gen, device=self.device, dtype=torch.long)
            out_sl = slice(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used)
            deficit = torch.clamp(self.cfg.r_out_target - self.r_bar[out_sl], min=0.0) + 1e-4 * (
                torch.rand(self.n_out_used, generator=self.torch_gen, device=self.device)
            )
            new_dst = torch.topk(deficit, k=k).indices + self.sl_char_out.start
        else:
            new_src = torch.randint(self.sl_ctx.start, self.sl_ctx.stop, (k,), generator=self.torch_gen, device=self.device, dtype=torch.long)
            new_dst = torch.randint(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used, (k,), generator=self.torch_gen, device=self.device, dtype=torch.long)

        new_delay = torch.randint(1, int(self.cfg.d_max) + 1, (k,), generator=self.torch_gen, device=self.device, dtype=torch.long)
        self.syn_src[prune_idx] = new_src
        self.syn_dst[prune_idx] = new_dst
        self.syn_delay[prune_idx] = new_delay
        self.syn_w[prune_idx] = float(self.cfg.rewire_w_init)
        self.syn_z_pre[prune_idx] = 0.0
        self.syn_z_pre_bar[prune_idx] = 0.0
        self.syn_elig[prune_idx] = 0.0
        self.syn_elig_ema[prune_idx] = 0.0
        self.syn_rare_hit[prune_idx] = 0.0
        self.syn_birth_step[prune_idx] = int(step_idx)
        self.syn_m_plastic[prune_idx] = 1.0

        self.total_pruned += k
        self.total_rewired += k
        self.growth_events += 1
        self._rebuild_masks()
        return k

    @torch.no_grad()
    def autonomous_sprout_synapses(
        self,
        seal: FrameSeal044,
        provenance: Provenance = Provenance.REAL_ENV,
    ) -> int:
        """Capacity-change diagnostic ONLY (grow_only -> 133,760). Strictly zero target-label input."""
        if self.eval_mode or PROVENANCE_MATRIX[provenance].g_ext_grow == 0:
            return 0
        if float(self.g_pressure_ctx.mean().item()) < self.cfg.theta_sprout:
            return 0
        n_add = min(int(self.cfg.sprout_max_per_cycle), int(self.cfg.sprout_cap_syn) - int(self.n_syn))
        if n_add <= 0:
            return 0
        score_src = seal.ctx_act * self.g_pressure_ctx
        k_src = min(n_add, int((score_src > 0.0).sum().item()))
        if k_src <= 0:
            return 0
        top_ctx = torch.topk(score_src, k=k_src).indices + self.sl_ctx.start
        out_sl = slice(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used)
        deficit = torch.clamp(self.cfg.r_out_target - self.r_bar[out_sl], min=0.0) + 1e-4 * (
            torch.rand(self.n_out_used, generator=self.torch_gen, device=self.device)
        )
        top_dst = torch.topk(deficit, k=k_src).indices + self.sl_char_out.start
        delays = torch.randint(1, int(self.cfg.d_max) + 1, (k_src,), generator=self.torch_gen, device=self.device, dtype=torch.long)
        self.syn_src = torch.cat([self.syn_src, top_ctx])
        self.syn_dst = torch.cat([self.syn_dst, top_dst])
        self.syn_delay = torch.cat([self.syn_delay, delays])
        self.syn_sign = torch.cat([self.syn_sign, torch.ones(k_src, device=self.device, dtype=torch.float32)])
        self.syn_is_exc = torch.cat([self.syn_is_exc, torch.ones(k_src, device=self.device, dtype=torch.bool)])
        self.syn_w = torch.cat([self.syn_w, torch.full((k_src,), self.cfg.sprout_w_init, device=self.device, dtype=torch.float32)])
        self.syn_z_pre = torch.cat([self.syn_z_pre, torch.zeros(k_src, device=self.device, dtype=torch.float32)])
        self.syn_z_pre_bar = torch.cat([self.syn_z_pre_bar, torch.zeros(k_src, device=self.device, dtype=torch.float32)])
        self.syn_elig = torch.cat([self.syn_elig, torch.zeros(k_src, device=self.device, dtype=torch.float32)])
        self.syn_elig_ema = torch.cat([self.syn_elig_ema, torch.zeros(k_src, device=self.device, dtype=torch.float32)])
        self.syn_rare_hit = torch.cat([self.syn_rare_hit, torch.zeros(k_src, device=self.device, dtype=torch.float32)])
        self.syn_birth_step = torch.cat([self.syn_birth_step, torch.zeros(k_src, device=self.device, dtype=torch.int64)])
        self.syn_m_plastic = torch.cat([self.syn_m_plastic, torch.ones(k_src, device=self.device, dtype=torch.float32)])
        self.n_syn += k_src
        self.growth_events += 1
        self.sprouted_count += k_src
        self._rebuild_masks()
        return k_src

    @torch.no_grad()
    def freeze_top_plastic_synapses(self, frac: float = 0.50) -> int:
        f = max(0.0, min(1.0, float(frac)))
        if f <= 0.0:
            return 0
        frozen_now = 0
        for is_e in (True, False):
            cand = torch.nonzero((self.syn_is_exc == is_e) & (self.syn_m_plastic > 0.5), as_tuple=False).squeeze(-1)
            k = int(len(cand) * f)
            if k > 0:
                top_idx = cand[torch.topk(self.syn_w[cand], k=k).indices]
                self.syn_m_plastic[top_idx] = 0.0
                frozen_now += k
        return frozen_now

    @torch.no_grad()
    def generate_from_spikes(
        self,
        prompt: str,
        max_len: int | None = None,
        add_noise: bool = False,
        tie_rng: np.random.Generator | None = None,
    ) -> dict[str, object]:
        limit = int(max_len or self.cfg.max_gen_len)
        prompt_ids = self.codec.encode_ids(prompt)
        gen_ids: list[int] = []
        stop_reason = "hard_cutoff"
        tie_steps = 0
        total_steps = 0
        with self.eval_context():
            self.reset_dynamics(reset_wm=True)
            seal: FrameSeal044 | None = None
            for tid in prompt_ids:
                seal = self.run_frame_char(tid, add_noise=add_noise, tie_rng=tie_rng)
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
                seal = self.run_frame_char(dec.token_id, add_noise=add_noise, tie_rng=tie_rng)
        return {
            "prompt": prompt,
            "text": self.codec.decode_ids(gen_ids, stop_at_eos=True),
            "stop_reason": stop_reason,
            "len": len(gen_ids),
            "tie_steps": tie_steps,
            "total_gen_steps": total_steps,
        }
