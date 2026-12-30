"""SynapGenesisSubstrate (Bio 0.4.2): pure spiking network with population coding, WTA, homeostasis, and on-policy 4-action PBWM."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from .char_codec import EnglishCharCodec042, SpikeDecodeResult042
from .config import PROVENANCE_MATRIX, Provenance, SynapGenesisConfig


@dataclass
class FrameSeal042:
    """Sealed prediction state captured strictly BEFORE target reveal."""

    out_counts: torch.Tensor
    tok_counts: torch.Tensor
    first_ticks: torch.Tensor
    pred_rate: torch.Tensor
    frame_act: torch.Tensor
    elig_snapshot: torch.Tensor
    ctx_act: torch.Tensor
    decode: SpikeDecodeResult042


class SynapGenesisSubstrate:
    """Unified Scale-S recurrent spiking neural network implementing SynapGenesis (Bio 0.4.2)."""

    def __init__(self, cfg: SynapGenesisConfig | None = None, codec: EnglishCharCodec042 | None = None) -> None:
        self.cfg = cfg or SynapGenesisConfig()
        self.device = torch.device(self.cfg.device)
        self.codec = codec or EnglishCharCodec042(
            n_in_dim=self.cfg.n_char_in,
            id_perm_seed=self.cfg.id_perm_seed,
        )
        self.vocab_size = self.codec.vocab_size
        self.pop_k = int(self.cfg.pop_k)

        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)

        # Exact contiguous population layout
        self.n_total = int(self.cfg.n_total)
        self.n_exc = int(self.cfg.n_exc)
        self.n_inh = int(self.cfg.n_inh)
        off = 0
        self.sl_vis = slice(off, off + self.cfg.n_vis); off += self.cfg.n_vis
        self.sl_char_in = slice(off, off + self.cfg.n_char_in); off += self.cfg.n_char_in
        self.sl_ctx = slice(off, off + self.cfg.n_ctx); off += self.cfg.n_ctx
        self.sl_wm = slice(off, off + self.cfg.n_wm); off += self.cfg.n_wm
        self.sl_ep = slice(off, off + self.cfg.n_ep_pop); off += self.cfg.n_ep_pop
        self.sl_char_out = slice(off, off + self.cfg.n_char_out); off += self.cfg.n_char_out
        self.sl_act = slice(off, off + self.cfg.n_act); off += self.cfg.n_act
        assert off == self.n_exc
        self.sl_inh = slice(off, off + self.n_inh); off += self.n_inh
        assert off == self.n_total
        self.n_out_used = self.vocab_size * self.pop_k

        self.neuron_is_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.bool)
        self.neuron_is_exc[: self.n_exc] = True
        self.neuron_sign = torch.where(self.neuron_is_exc, 1.0, -1.0)

        # Heterogeneous membrane time constants (log-uniform in [tau_min, tau_max])
        u_tau = torch.rand(self.n_total, generator=self.torch_gen, device=self.device)
        tau = self.cfg.tau_min * (self.cfg.tau_max / self.cfg.tau_min) ** u_tau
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

        # Single-path causal axonal delay ring buffer
        self.ring_len = int(self.cfg.d_max) + 1
        self.spike_hist = torch.zeros((self.ring_len, self.n_total), device=self.device, dtype=torch.float32)
        self.hist_ptr = 0
        self.tick_count = 0

        # Frame accumulators + first-spike tick tracker (pure TTFS tie-breaking)
        self.frame_act_accum = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.frame_first_tick = torch.full((self.n_total,), float(self.cfg.t_frame), device=self.device, dtype=torch.float32)
        self.frame_i_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.frame_i_inh = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.last_i_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.last_i_inh = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.pred_rate_self = torch.full((self.n_total,), self.cfg.r_target, device=self.device, dtype=torch.float32)

        # Token-agnostic lateral inhibition index mapping for P_char_out
        self.out_tok_of_neuron = torch.arange(self.n_out_used, device=self.device, dtype=torch.long) // self.pop_k

        # On-policy 4-action PBWM (0=MAINTAIN, 1=WRITE, 2=CLEAR, 3=NEUTRAL)
        self.wm_latch = torch.zeros(self.cfg.n_char_in, device=self.device, dtype=torch.float32)
        self.gate_dim = self.cfg.n_ctx if self.cfg.gate_mode == "onpolicy_4act_full" else int(self.cfg.gate_lowdim)
        p_raw = torch.randn((int(self.cfg.gate_lowdim), self.cfg.n_ctx), generator=self.torch_gen, device=self.device)
        p_mask = (torch.rand((int(self.cfg.gate_lowdim), self.cfg.n_ctx), generator=self.torch_gen, device=self.device) < 0.25).float()
        self.p_gate_proj = p_raw * p_mask / math.sqrt(max(1.0, 0.25 * self.cfg.n_ctx))
        self.w_gate = torch.randn((4, self.gate_dim), generator=self.torch_gen, device=self.device) * 0.05
        self.b_gate = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.e_gate = torch.zeros((4, self.gate_dim), device=self.device, dtype=torch.float32)
        self.e_b_gate = torch.zeros(4, device=self.device, dtype=torch.float32)
        # State-dependent value critic (used for advantage baseline & optional TD RPE)
        self.w_critic = torch.zeros(self.gate_dim, device=self.device, dtype=torch.float32)
        self.b_critic = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.e_critic = torch.zeros(self.gate_dim, device=self.device, dtype=torch.float32)
        self.e_b_critic = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.last_gate_feat = torch.zeros(self.gate_dim, device=self.device, dtype=torch.float32)
        self.last_gate_val = 0.0

        self.wm_rec_enabled = True
        self.growth_enabled = bool(self.cfg.growth_enabled)
        self.growth_events = 0
        self.sprouted_count = 0

        # Build exact sparse Dale-compliant graph (131,072 synapses)
        self._init_synapses()
        self._init_dfa_matrix()
        self._rebuild_masks()

        # Per-synapse traces (updated exclusively from pre_delayed)
        self.syn_z_pre = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_elig = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_m_plastic = torch.ones(self.n_syn, device=self.device, dtype=torch.float32)

        self.current_provenance = Provenance.REAL_ENV
        self.eval_mode = False
        self.last_out_grad_norm = 0.0
        self.last_hid_grad_norm = 0.0

    # ------------------------------------------------------------------
    # Graph construction (exact 131,072 synapses for pop_k in {1, 4, 8})
    # ------------------------------------------------------------------
    def _rebuild_masks(self) -> None:
        self.mask_dst_out = (self.syn_dst >= self.sl_char_out.start) & (self.syn_dst < self.sl_char_out.stop)
        self.mask_src_ctx = (self.syn_src >= self.sl_ctx.start) & (self.syn_src < self.sl_ctx.stop)
        self.mask_dst_ctx = (self.syn_dst >= self.sl_ctx.start) & (self.syn_dst < self.sl_ctx.stop)
        self.mask_src_wm = (self.syn_src >= self.sl_wm.start) & (self.syn_src < self.sl_wm.stop)
        self.mask_dst_wm = (self.syn_dst >= self.sl_wm.start) & (self.syn_dst < self.sl_wm.stop)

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

        # Sensory & core recurrent blocks
        add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_ctx.start, self.sl_ctx.stop, 8_192)
        add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_wm.start, self.sl_wm.stop, 2_048)
        add_block(self.sl_vis.start, self.sl_vis.stop, self.sl_ctx.start, self.sl_ctx.stop, 2_048)

        # Readout blocks scaled fairly with pop_k inside the 131k budget
        out_used_stop = self.sl_char_out.start + self.n_out_used
        if self.pop_k == 1:
            n_c2o, n_w2o, n_e2o = 12_288, 4_096, 2_048
        elif self.pop_k == 4:
            n_c2o, n_w2o, n_e2o = 20_200, 4_040, 2_020
        else:
            n_c2o, n_w2o, n_e2o = 24_240, 4_040, 1_616
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_char_out.start, out_used_stop, n_c2o)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_char_out.start, out_used_stop, n_w2o)
        add_block(self.sl_ep.start, self.sl_ep.stop, self.sl_char_out.start, out_used_stop, n_e2o)

        # Recurrent context, WM, EP, output feedback
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_wm.start, self.sl_wm.stop, 6_144)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_wm.start, self.sl_wm.stop, 4_096)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_ctx.start, self.sl_ctx.stop, 4_096)
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_ep.start, self.sl_ep.stop, 4_096)
        add_block(self.sl_ep.start, self.sl_ep.stop, self.sl_ctx.start, self.sl_ctx.stop, 4_096)
        add_block(self.sl_char_out.start, out_used_stop, self.sl_ctx.start, self.sl_ctx.stop, 2_048)
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_act.start, self.sl_act.stop, 1_024)

        # E <-> I
        n_e_to_i = 16_384 if self.cfg.ei_profile == "balanced_80_20" else 8_192
        n_i_to_e = 24_576 if self.cfg.ei_profile == "balanced_80_20" else 12_288
        n_i_to_i = 4_096 if self.cfg.ei_profile == "balanced_80_20" else 2_048
        add_block(0, self.sl_ctx.stop, self.sl_inh.start, self.sl_inh.stop, n_e_to_i)
        add_block(self.sl_inh.start, self.sl_inh.stop, self.sl_ctx.start, self.sl_act.stop, n_i_to_e)
        add_block(self.sl_inh.start, self.sl_inh.stop, self.sl_inh.start, self.sl_inh.stop, n_i_to_i)

        used = int(sum(len(a) for a in parts_src))
        rem = target_total - used
        assert rem > 0, f"Budget exceeded: used={used} > target={target_total}"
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
        if self.cfg.brunel_calibrated:
            w_e_per_dst = self.cfg.w_exc_base / torch.sqrt(torch.clamp(k_e, min=1.0))
            w_e = w_e_per_dst[self.syn_dst] * jitter
            is_char_in_src = (self.syn_src >= self.sl_char_in.start) & (self.syn_src < self.sl_char_in.stop)
            w_e = torch.where(is_char_in_src, torch.full_like(w_e, 0.36) * jitter, w_e)
            sum_e = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
            sum_e.index_add_(0, self.syn_dst, torch.where(self.syn_is_exc, w_e, torch.zeros_like(w_e)))
            w_i_per_dst = self.cfg.g_inh * sum_e / torch.clamp(k_i, min=1.0)
            w_i = torch.clamp(w_i_per_dst[self.syn_dst] * jitter, max=self.cfg.w_max)
            self.syn_w = torch.where(self.syn_is_exc, w_e, w_i)
        else:
            w_raw = torch.where(
                self.syn_is_exc,
                torch.full((self.n_syn,), self.cfg.w_exc_base, device=self.device) * jitter,
                torch.full((self.n_syn,), self.cfg.w_inh_raw, device=self.device) * jitter,
            )
            self.syn_w = torch.clamp(w_raw, min=0.0, max=self.cfg.w_max)

        is_out_dst = (self.syn_dst >= self.sl_char_out.start) & (self.syn_dst < self.sl_char_out.stop)
        self.syn_w = torch.where(is_out_dst & self.syn_is_exc, self.syn_w * 0.65, self.syn_w)
        self.syn_w = torch.clamp(self.syn_w, min=0.0, max=self.cfg.w_max)

    def _init_dfa_matrix(self) -> None:
        v = self.vocab_size
        b = torch.randn((self.n_total, v), generator=self.torch_gen, device=self.device)
        mask = (torch.rand((self.n_total, v), generator=self.torch_gen, device=self.device) < 0.25).float()
        scale = self.cfg.dfa_scale / math.sqrt(max(1.0, 0.25 * v))
        self.b_dfa = b * mask * scale
        self.b_dfa[self.sl_char_out, :] = 0.0
        self.b_dfa[self.sl_char_in, :] = 0.0
        self.b_dfa[self.sl_vis, :] = 0.0

    # ------------------------------------------------------------------
    # State management & strict EVAL isolation
    # ------------------------------------------------------------------
    def reset_dynamics(self, reset_wm: bool = True) -> None:
        self.v.zero_()
        self.spikes.zero_()
        self.ref_cnt.zero_()
        self.ahp.zero_()
        self.spike_hist.zero_()
        self.hist_ptr = 0
        self.frame_act_accum.zero_()
        self.frame_first_tick.fill_(float(self.cfg.t_frame))
        self.frame_i_exc.zero_()
        self.frame_i_inh.zero_()
        self.syn_z_pre.zero_()
        self.syn_elig.zero_()
        self.e_gate.zero_()
        self.e_b_gate.zero_()
        self.e_critic.zero_()
        self.e_b_critic.zero_()
        self.last_gate_feat.zero_()
        self.last_gate_val = 0.0
        if reset_wm:
            self.wm_latch.zero_()

    def snapshot_full_state(self) -> dict[str, object]:
        return {
            "v": self.v.clone(),
            "spikes": self.spikes.clone(),
            "ref_cnt": self.ref_cnt.clone(),
            "ahp": self.ahp.clone(),
            "theta": self.theta.clone(),
            "r_bar": self.r_bar.clone(),
            "b_bias": self.b_bias.clone(),
            "spike_hist": self.spike_hist.clone(),
            "hist_ptr": int(self.hist_ptr),
            "tick_count": int(self.tick_count),
            "frame_act_accum": self.frame_act_accum.clone(),
            "frame_first_tick": self.frame_first_tick.clone(),
            "frame_i_exc": self.frame_i_exc.clone(),
            "frame_i_inh": self.frame_i_inh.clone(),
            "last_i_exc": self.last_i_exc.clone(),
            "last_i_inh": self.last_i_inh.clone(),
            "pred_rate_self": self.pred_rate_self.clone(),
            "wm_latch": self.wm_latch.clone(),
            "w_gate": self.w_gate.clone(),
            "b_gate": self.b_gate.clone(),
            "e_gate": self.e_gate.clone(),
            "e_b_gate": self.e_b_gate.clone(),
            "w_critic": self.w_critic.clone(),
            "b_critic": self.b_critic.clone(),
            "e_critic": self.e_critic.clone(),
            "e_b_critic": self.e_b_critic.clone(),
            "last_gate_feat": self.last_gate_feat.clone(),
            "last_gate_val": float(self.last_gate_val),
            "syn_src": self.syn_src.clone(),
            "syn_dst": self.syn_dst.clone(),
            "syn_delay": self.syn_delay.clone(),
            "syn_sign": self.syn_sign.clone(),
            "syn_is_exc": self.syn_is_exc.clone(),
            "syn_w": self.syn_w.clone(),
            "syn_z_pre": self.syn_z_pre.clone(),
            "syn_elig": self.syn_elig.clone(),
            "syn_m_plastic": self.syn_m_plastic.clone(),
            "n_syn": int(self.n_syn),
            "wm_rec_enabled": bool(self.wm_rec_enabled),
            "growth_enabled": bool(self.growth_enabled),
            "growth_events": int(self.growth_events),
            "sprouted_count": int(self.sprouted_count),
            "eval_mode": bool(self.eval_mode),
        }

    def restore_full_state(self, snap: dict[str, object]) -> None:
        self.v.copy_(snap["v"])  # type: ignore[arg-type]
        self.spikes.copy_(snap["spikes"])  # type: ignore[arg-type]
        self.ref_cnt.copy_(snap["ref_cnt"])  # type: ignore[arg-type]
        self.ahp.copy_(snap["ahp"])  # type: ignore[arg-type]
        self.theta.copy_(snap["theta"])  # type: ignore[arg-type]
        self.r_bar.copy_(snap["r_bar"])  # type: ignore[arg-type]
        self.b_bias.copy_(snap["b_bias"])  # type: ignore[arg-type]
        self.spike_hist.copy_(snap["spike_hist"])  # type: ignore[arg-type]
        self.hist_ptr = int(snap["hist_ptr"])  # type: ignore[arg-type]
        self.tick_count = int(snap["tick_count"])  # type: ignore[arg-type]
        self.frame_act_accum.copy_(snap["frame_act_accum"])  # type: ignore[arg-type]
        self.frame_first_tick.copy_(snap["frame_first_tick"])  # type: ignore[arg-type]
        self.frame_i_exc.copy_(snap["frame_i_exc"])  # type: ignore[arg-type]
        self.frame_i_inh.copy_(snap["frame_i_inh"])  # type: ignore[arg-type]
        self.last_i_exc.copy_(snap["last_i_exc"])  # type: ignore[arg-type]
        self.last_i_inh.copy_(snap["last_i_inh"])  # type: ignore[arg-type]
        self.pred_rate_self.copy_(snap["pred_rate_self"])  # type: ignore[arg-type]
        self.wm_latch.copy_(snap["wm_latch"])  # type: ignore[arg-type]
        self.w_gate.copy_(snap["w_gate"])  # type: ignore[arg-type]
        self.b_gate.copy_(snap["b_gate"])  # type: ignore[arg-type]
        self.e_gate.copy_(snap["e_gate"])  # type: ignore[arg-type]
        self.e_b_gate.copy_(snap["e_b_gate"])  # type: ignore[arg-type]
        self.w_critic.copy_(snap["w_critic"])  # type: ignore[arg-type]
        self.b_critic.copy_(snap["b_critic"])  # type: ignore[arg-type]
        self.e_critic.copy_(snap["e_critic"])  # type: ignore[arg-type]
        self.e_b_critic.copy_(snap["e_b_critic"])  # type: ignore[arg-type]
        self.last_gate_feat.copy_(snap["last_gate_feat"])  # type: ignore[arg-type]
        self.last_gate_val = float(snap["last_gate_val"])  # type: ignore[arg-type]
        n_s = int(snap["n_syn"])  # type: ignore[arg-type]
        if n_s != self.n_syn:
            self.syn_src = snap["syn_src"].clone()  # type: ignore[attr-defined]
            self.syn_dst = snap["syn_dst"].clone()  # type: ignore[attr-defined]
            self.syn_delay = snap["syn_delay"].clone()  # type: ignore[attr-defined]
            self.syn_sign = snap["syn_sign"].clone()  # type: ignore[attr-defined]
            self.syn_is_exc = snap["syn_is_exc"].clone()  # type: ignore[attr-defined]
            self.syn_w = snap["syn_w"].clone()  # type: ignore[attr-defined]
            self.syn_z_pre = snap["syn_z_pre"].clone()  # type: ignore[attr-defined]
            self.syn_elig = snap["syn_elig"].clone()  # type: ignore[attr-defined]
            self.syn_m_plastic = snap["syn_m_plastic"].clone()  # type: ignore[attr-defined]
            self.n_syn = n_s
            self._rebuild_masks()
        else:
            self.syn_src.copy_(snap["syn_src"])  # type: ignore[arg-type]
            self.syn_dst.copy_(snap["syn_dst"])  # type: ignore[arg-type]
            self.syn_delay.copy_(snap["syn_delay"])  # type: ignore[arg-type]
            self.syn_sign.copy_(snap["syn_sign"])  # type: ignore[arg-type]
            self.syn_is_exc.copy_(snap["syn_is_exc"])  # type: ignore[arg-type]
            self.syn_w.copy_(snap["syn_w"])  # type: ignore[arg-type]
            self.syn_z_pre.copy_(snap["syn_z_pre"])  # type: ignore[arg-type]
            self.syn_elig.copy_(snap["syn_elig"])  # type: ignore[arg-type]
            self.syn_m_plastic.copy_(snap["syn_m_plastic"])  # type: ignore[arg-type]
        self.wm_rec_enabled = bool(snap["wm_rec_enabled"])
        self.growth_enabled = bool(snap["growth_enabled"])
        self.growth_events = int(snap["growth_events"])  # type: ignore[arg-type]
        self.sprouted_count = int(snap["sprouted_count"])  # type: ignore[arg-type]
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

    # ------------------------------------------------------------------
    # Single-path delayed tick engine (+ symmetric output WTA + TTFS tracking)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step_one_tick(
        self,
        ext_current: torch.Tensor | None = None,
        add_noise: bool = True,
        tick_in_frame: int = 0,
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

        # Token-agnostic delayed d=1 lateral inhibition inside P_char_out (P0-3 WTA)
        if self.cfg.use_out_wta and self.cfg.w_out_wta > 0.0:
            prev_slot = (self.hist_ptr - 1) % self.ring_len
            prev_out = self.spike_hist[prev_slot, self.sl_char_out.start : self.sl_char_out.start + self.n_out_used]
            tok_sp = prev_out.view(self.vocab_size, self.pop_k).sum(dim=1)
            tot_sp = tok_sp.sum()
            other_sp = (tot_sp - tok_sp) / float(self.pop_k)
            wta_inh = other_sp[self.out_tok_of_neuron] * self.cfg.w_out_wta
            i_inh[self.sl_char_out.start : self.sl_char_out.start + self.n_out_used] = (
                i_inh[self.sl_char_out.start : self.sl_char_out.start + self.n_out_used] + wta_inh
            )

        i_ext = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        if ext_current is not None:
            i_ext = i_ext + ext_current * self.cfg.ext_gain
        if self.wm_rec_enabled and self.cfg.wm_drive_gain > 0.0:
            wm_drive = self.wm_latch.repeat(self.cfg.n_wm_slots) * self.cfg.wm_drive_gain
            i_ext[self.sl_wm] = i_ext[self.sl_wm] + wm_drive
        if self.cfg.bg_drive != 0.0:
            i_ext = i_ext + self.cfg.bg_drive
        if add_noise and self.cfg.bg_noise_std > 0.0:
            i_ext = i_ext + torch.randn(self.n_total, generator=self.torch_gen, device=self.device) * self.cfg.bg_noise_std

        in_ref = self.ref_cnt > 0
        v_next = self.beta * self.v + i_exc - i_inh + i_ext + self.b_bias - self.ahp
        v_next = torch.clamp(v_next, min=self.cfg.v_min, max=self.cfg.v_max)
        v_next = torch.where(in_ref, torch.full_like(v_next, self.cfg.v_reset), v_next)

        psi = self.cfg.gamma_pd * torch.clamp(
            1.0 - torch.abs(v_next - self.theta) / self.cfg.v_scale_pd,
            min=0.0,
        )
        new_spikes = (v_next >= self.theta).float()
        new_spikes = torch.where(in_ref, torch.zeros_like(new_spikes), new_spikes)

        self.v = torch.where(new_spikes > 0.5, torch.full_like(v_next, self.cfg.v_reset), v_next)
        self.ref_cnt = torch.where(
            new_spikes > 0.5,
            self.ref_dur,
            torch.clamp(self.ref_cnt - 1, min=0),
        )
        self.ahp = self.beta_ahp * self.ahp + self.cfg.alpha_ahp * new_spikes
        self.spikes = new_spikes

        # Record real first-spike tick inside the current frame (no Python sync)
        t_val = float(tick_in_frame)
        self.frame_first_tick = torch.where(
            (new_spikes > 0.5) & (self.frame_first_tick > t_val),
            torch.full_like(self.frame_first_tick, t_val),
            self.frame_first_tick,
        )

        # Eligibility trace updated strictly from the SAME pre_delayed signal
        self.syn_z_pre = self.cfg.rho_z * self.syn_z_pre + pre_delayed
        self.syn_elig = self.cfg.rho_elig * self.syn_elig + self.syn_z_pre * psi[self.syn_dst]

        self.spike_hist[self.hist_ptr] = new_spikes
        self.hist_ptr = (self.hist_ptr + 1) % self.ring_len
        self.tick_count += 1

        self.frame_act_accum += new_spikes
        self.frame_i_exc += i_exc
        self.frame_i_inh += i_inh
        self.last_i_exc = i_exc
        self.last_i_inh = i_inh
        return new_spikes

    @torch.no_grad()
    def run_frame_char(
        self,
        token_id: int | None,
        t_frame: int | None = None,
        add_noise: bool = True,
        reset_elig_on_start: bool = False,
        tie_mode: str = "ttfs_tie",
        tie_rng: np.random.Generator | None = None,
    ) -> FrameSeal042:
        """Run one Sensory Frame and SEAL prediction + first-spike ticks before target reveal."""
        tf = int(t_frame or self.cfg.t_frame)
        self.frame_act_accum.zero_()
        self.frame_first_tick.fill_(float(tf))
        self.frame_i_exc.zero_()
        self.frame_i_inh.zero_()
        if reset_elig_on_start:
            self.syn_elig.zero_()
            self.syn_z_pre.zero_()

        ext = None
        if token_id is not None:
            ext = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
            ext[self.sl_char_in] = self.codec.encode_char_spike(token_id, self.device) * self.cfg.char_drive_gain

        for t_i in range(tf):
            self.step_one_tick(ext_current=ext, add_noise=add_noise, tick_in_frame=t_i)

        out_counts = self.frame_act_accum[self.sl_char_out].clone()
        first_ticks = self.frame_first_tick[self.sl_char_out].clone()
        tok_counts = out_counts[: self.n_out_used].view(self.vocab_size, self.pop_k).sum(dim=1).clone()
        frame_act = self.frame_act_accum / float(tf)
        dec = self.codec.decode_from_output_spikes(
            out_counts,
            pop_k=self.pop_k,
            first_ticks=first_ticks,
            tie_mode=tie_mode,
            tie_rng=tie_rng,
        )
        return FrameSeal042(
            out_counts=out_counts,
            tok_counts=tok_counts,
            first_ticks=first_ticks,
            pred_rate=out_counts / float(tf),
            frame_act=frame_act,
            elig_snapshot=self.syn_elig.clone(),
            ctx_act=frame_act[self.sl_ctx].clone(),
            decode=dec,
        )

    # ------------------------------------------------------------------
    # SynapGenesis local learning (population-coded, zero BPTT)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def apply_synapgenesis_update(
        self,
        seal: FrameSeal042,
        target_token_id: int,
        mode: str = "hybrid",
        provenance: Provenance = Provenance.REAL_ENV,
        apply_homeo: bool = True,
    ) -> dict[str, float]:
        pol = PROVENANCE_MATRIX[provenance]
        if self.eval_mode or pol.g_cand == 0 or mode == "frozen_random":
            return {"loss_ce": 0.0, "out_err_norm": 0.0, "hid_err_norm": 0.0}

        v = self.vocab_size
        # Scale logits cleanly by 1/sqrt(pop_k) so k=1,4,8 remain temperature-matched
        logits = seal.tok_counts * (self.cfg.temp_sm / math.sqrt(float(self.pop_k)))
        probs = torch.softmax(logits, dim=0)
        tgt = torch.zeros(v, device=self.device, dtype=torch.float32)
        tgt[int(target_token_id)] = 1.0
        loss_ce = float(-torch.log(torch.clamp(probs[int(target_token_id)], min=1e-6)).item())

        l_out_v = tgt - probs
        l_full = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        l_out_expanded = l_out_v.repeat_interleave(self.pop_k)
        l_full[self.sl_char_out.start : self.sl_char_out.start + self.n_out_used] = l_out_expanded

        l_hid = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        if mode in ("self_only", "hybrid"):
            l_self = torch.clamp(seal.frame_act - self.pred_rate_self, -self.cfg.delta_clip, self.cfg.delta_clip)
            l_self[self.sl_char_out] = 0.0
            l_self[self.sl_char_in] = 0.0
            l_self[self.sl_vis] = 0.0
            self.pred_rate_self = 0.90 * self.pred_rate_self + 0.10 * seal.frame_act
            l_hid = l_self if mode == "self_only" else l_hid + self.cfg.lambda_self * l_self
        if mode in ("dfa_only", "hybrid"):
            l_dfa = torch.clamp(torch.mv(self.b_dfa, l_out_v), -self.cfg.delta_clip, self.cfg.delta_clip)
            l_hid = l_dfa if mode == "dfa_only" else l_hid + self.cfg.lambda_dfa * l_dfa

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
        self.syn_w = torch.clamp(self.syn_w + dw, min=0.0, max=self.cfg.w_max)

        # Output bias (optional + zero-mean centered to fight unigram frequency drift)
        if self.cfg.use_out_bias:
            sl_o = slice(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used)
            out_b = self.b_bias[sl_o] + (self.cfg.eta_readout * 0.12) * l_out_expanded
            if self.cfg.center_out_bias:
                out_b = out_b - out_b.mean()
            self.b_bias[sl_o] = torch.clamp(out_b, min=-self.cfg.out_bias_clip, max=self.cfg.out_bias_clip)

        # Slow bounded homeostasis (+ stronger output homeostasis when enabled in P0-3)
        if apply_homeo and pol.g_homeo == 1:
            self.r_bar = (1.0 - self.cfg.alpha_r_bar) * self.r_bar + self.cfg.alpha_r_bar * seal.frame_act
            self.theta = torch.clamp(
                self.theta + self.cfg.eta_theta * (self.r_bar - self.cfg.r_target),
                min=self.cfg.theta_min,
                max=self.cfg.theta_max,
            )
            if self.cfg.use_out_homeo:
                sl_o = slice(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used)
                self.theta[sl_o] = torch.clamp(
                    self.theta[sl_o] + self.cfg.eta_out_homeo * (self.r_bar[sl_o] - self.cfg.r_out_target),
                    min=self.cfg.theta_min,
                    max=self.cfg.theta_max,
                )

        out_norm = float(torch.linalg.vector_norm(l_out_v).item())
        hid_norm = float(torch.linalg.vector_norm(l_hid).item())
        self.last_out_grad_norm = out_norm
        self.last_hid_grad_norm = hid_norm
        return {"loss_ce": loss_ce, "out_err_norm": out_norm, "hid_err_norm": hid_norm}

    # ------------------------------------------------------------------
    # Bounded real synaptic sprouting (for P0-4 true growth causal ablation)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def maybe_sprout_synapses(
        self,
        seal: FrameSeal042,
        target_token_id: int,
        provenance: Provenance = Provenance.REAL_ENV,
    ) -> int:
        pol = PROVENANCE_MATRIX[provenance]
        if self.eval_mode or (not self.growth_enabled) or pol.g_ext_grow == 0:
            return 0
        room = int(self.cfg.sprout_cap_syn) - int(self.n_syn)
        n_add = min(int(self.cfg.sprout_max_per_cycle), room)
        if n_add <= 0:
            return 0

        # Active presynaptic P_ctx neurons sprout excitatory edges onto under-responding target output neurons
        ctx_act = seal.ctx_act
        k_src = min(n_add, int((ctx_act > 0.0).sum().item()))
        if k_src <= 0:
            return 0
        top_ctx = torch.topk(ctx_act, k=k_src).indices + self.sl_ctx.start
        dst_start = self.sl_char_out.start + int(target_token_id) * self.pop_k
        dst_ids = dst_start + (torch.arange(k_src, device=self.device, dtype=torch.long) % self.pop_k)
        delays = torch.randint(1, int(self.cfg.d_max) + 1, (k_src,), generator=self.torch_gen, device=self.device, dtype=torch.long)

        self.syn_src = torch.cat([self.syn_src, top_ctx])
        self.syn_dst = torch.cat([self.syn_dst, dst_ids])
        self.syn_delay = torch.cat([self.syn_delay, delays])
        self.syn_sign = torch.cat([self.syn_sign, torch.ones(k_src, device=self.device, dtype=torch.float32)])
        self.syn_is_exc = torch.cat([self.syn_is_exc, torch.ones(k_src, device=self.device, dtype=torch.bool)])
        self.syn_w = torch.cat([self.syn_w, torch.full((k_src,), self.cfg.sprout_w_init, device=self.device, dtype=torch.float32)])
        self.syn_z_pre = torch.cat([self.syn_z_pre, torch.zeros(k_src, device=self.device, dtype=torch.float32)])
        self.syn_elig = torch.cat([self.syn_elig, torch.zeros(k_src, device=self.device, dtype=torch.float32)])
        self.syn_m_plastic = torch.cat([self.syn_m_plastic, torch.ones(k_src, device=self.device, dtype=torch.float32)])
        self.n_syn += k_src
        self.growth_events += 1
        self.sprouted_count += k_src
        self._rebuild_masks()
        return k_src

    # ------------------------------------------------------------------
    # P0-2: Fixed on-policy 4-action PBWM (0=MAINTAIN, 1=WRITE, 2=CLEAR, 3=NEUTRAL)
    # ------------------------------------------------------------------
    def _gate_features(self, ctx_act: torch.Tensor) -> torch.Tensor:
        if self.cfg.gate_mode == "onpolicy_4act_full":
            return ctx_act
        return torch.mv(self.p_gate_proj, ctx_act)

    @torch.no_grad()
    def autonomous_gate_step(
        self,
        char_token_id: int,
        ctx_act: torch.Tensor,
        explore: bool = True,
        td_step_update: bool = False,
    ) -> dict[str, float | int]:
        """Exact on-policy 4-action sampling matching score-function eligibility trace."""
        feat = self._gate_features(ctx_act)
        logits = (torch.mv(self.w_gate, feat) + self.b_gate) / self.cfg.gate_temp
        probs = torch.softmax(logits, dim=0)
        val = float((torch.dot(self.w_critic, feat) + self.b_critic[0]).item())

        if explore:
            # Strict on-policy Categorical sampling — NO silent mismatch!
            action = int(torch.multinomial(probs, num_samples=1, generator=self.torch_gen).item())
        else:
            action = int(torch.argmax(probs).item())

        # Optional per-step TD(lambda)/RPE update for zero intermediate reward (bootstrap V_next - V_prev)
        if td_step_update and (not self.eval_mode) and self.cfg.gate_mode == "onpolicy_4act_lowdim_td":
            delta_td = self.cfg.gamma_td * val - self.last_gate_val
            self.w_gate = torch.clamp(self.w_gate + self.cfg.eta_gate * delta_td * self.e_gate, min=-2.0, max=2.0)
            self.b_gate = torch.clamp(self.b_gate + self.cfg.eta_gate * delta_td * self.e_b_gate, min=-2.0, max=2.0)
            self.w_critic = torch.clamp(self.w_critic + self.cfg.eta_critic * delta_td * self.e_critic, min=-2.0, max=2.0)
            self.b_critic = torch.clamp(self.b_critic + self.cfg.eta_critic * delta_td * self.e_b_critic, min=-2.0, max=2.0)

        # Execute the EXACT sampled action (explicit 4th action = NEUTRAL)
        if action == 0:  # MAINTAIN
            self.wm_latch = self.cfg.rho_hold * self.wm_latch
        elif action == 1:  # WRITE raw character receptor pattern
            x_in = self.codec.encode_char_spike(char_token_id, self.device)
            self.wm_latch = (1.0 - self.cfg.alpha_wm_write) * self.wm_latch + self.cfg.alpha_wm_write * x_in
        elif action == 2:  # CLEAR
            self.wm_latch = self.cfg.rho_clear * self.wm_latch
        else:  # NEUTRAL (explicit 4th action)
            self.wm_latch = self.cfg.rho_neutral * self.wm_latch

        # Exact score-function eligibility trace of the EXECUTED action
        one_hot = torch.zeros(4, device=self.device, dtype=torch.float32)
        one_hot[action] = 1.0
        grad_logit = (one_hot - probs) / self.cfg.gate_temp
        self.e_gate = self.cfg.rho_gate_elig * self.e_gate + torch.outer(grad_logit, feat)
        self.e_b_gate = self.cfg.rho_gate_elig * self.e_b_gate + grad_logit
        self.e_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_critic + feat
        self.e_b_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_b_critic + 1.0
        self.last_gate_feat = feat
        self.last_gate_val = val
        return {"action": action, "p_action": float(probs[action].item()), "value": val}

    @torch.no_grad()
    def apply_gate_reward(self, reward_m: float) -> None:
        """Apply terminal reward M using state-dependent critic advantage / TD RPE."""
        if self.eval_mode:
            return
        adv = float(reward_m) - self.last_gate_val
        self.w_gate = torch.clamp(self.w_gate + self.cfg.eta_gate * adv * self.e_gate, min=-2.0, max=2.0)
        self.b_gate = torch.clamp(self.b_gate + self.cfg.eta_gate * adv * self.e_b_gate, min=-2.0, max=2.0)
        self.w_critic = torch.clamp(self.w_critic + self.cfg.eta_critic * adv * self.e_critic, min=-2.0, max=2.0)
        self.b_critic = torch.clamp(self.b_critic + self.cfg.eta_critic * adv * self.e_b_critic, min=-2.0, max=2.0)
        self.e_gate.zero_()
        self.e_b_gate.zero_()
        self.e_critic.zero_()
        self.e_b_critic.zero_()
        self.last_gate_val = 0.0

    # ------------------------------------------------------------------
    # Pure-spike autoregressive generation with detailed EOS / tie auditing
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_from_spikes(
        self,
        prompt: str,
        max_len: int | None = None,
        add_noise: bool = False,
        reset_before: bool = True,
        tie_mode: str = "ttfs_tie",
        tie_rng: np.random.Generator | None = None,
    ) -> dict[str, object]:
        limit = int(max_len or self.cfg.max_gen_len)
        prompt_ids = self.codec.encode_ids(prompt, add_bos=False, add_eos=False)
        gen_ids: list[int] = []
        stop_reason = "hard_cutoff"
        zero_steps = 0
        tie_steps = 0
        eos_sole_wins = 0
        eos_in_ties = 0
        eos_tie_selected = 0
        total_gen_steps = 0

        with self.eval_context():
            if reset_before:
                self.reset_dynamics(reset_wm=True)
            seal: FrameSeal042 | None = None
            for tid in prompt_ids:
                seal = self.run_frame_char(tid, add_noise=add_noise, tie_mode=tie_mode, tie_rng=tie_rng)
            for _ in range(limit):
                if seal is None:
                    stop_reason = "silent"
                    break
                total_gen_steps += 1
                dec = seal.decode
                if dec.is_zero:
                    zero_steps += 1
                    stop_reason = "silent"
                    break
                if dec.is_tie:
                    tie_steps += 1
                if dec.eos_sole_win:
                    eos_sole_wins += 1
                if dec.eos_in_tie:
                    eos_in_ties += 1
                if dec.eos_tie_selected:
                    eos_tie_selected += 1
                if dec.token_id == self.codec.eos_id:
                    stop_reason = "eos"
                    break
                gen_ids.append(dec.token_id)
                seal = self.run_frame_char(dec.token_id, add_noise=add_noise, tie_mode=tie_mode, tie_rng=tie_rng)

        return {
            "prompt": prompt,
            "token_ids": gen_ids,
            "text": self.codec.decode_ids(gen_ids, stop_at_eos=True),
            "stop_reason": stop_reason,
            "len": len(gen_ids),
            "total_gen_steps": total_gen_steps,
            "zero_steps": zero_steps,
            "tie_steps": tie_steps,
            "eos_sole_wins": eos_sole_wins,
            "eos_in_ties": eos_in_ties,
            "eos_tie_selected": eos_tie_selected,
        }
