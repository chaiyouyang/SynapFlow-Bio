"""SpikingSubstrate041: pure unified recurrent LIF substrate for Bio 0.4.1 (M0-M3).

Design invariants (BIO-0027):
1. Single-path axonal delay delivery via `spike_hist[d_max + 1, n_total]`.
   Zero second delivery of un-delayed `self.spikes[src]`.
2. Eligibility traces use the exact same delayed presynaptic spikes `pre_delayed`.
3. Strict Dale sign constraint (`syn_sign in {+1, -1}`, `w >= 0`) and mature freeze
   mask `syn_m_plastic` applied identically to excitatory and inhibitory synapses.
4. Zero external answer matrices, zero string assembly, zero semantic hardcoding.
5. Character readout decodes strictly from real `P_char_out` spike counts accumulated
   across `t_frame` ticks inside `step_one_tick()`.
6. Autonomous PBWM gate (`M2`) reads only real neural firing activity `a_ctx`.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from .char_codec import EnglishCharCodec041, SpikeDecodeResult
from .config import Bio041Config, PROVENANCE_MATRIX, Provenance


@dataclass
class FrameSeal:
    """Sealed prediction state captured strictly BEFORE revealing frame target."""

    out_counts: torch.Tensor
    pred_rate: torch.Tensor
    frame_act: torch.Tensor
    elig_snapshot: torch.Tensor
    ctx_act: torch.Tensor
    decode: SpikeDecodeResult


class SpikingSubstrate041:
    """Unified Scale-S recurrent spiking neural network with zero bypass pathways."""

    def __init__(self, cfg: Bio041Config | None = None, codec: EnglishCharCodec041 | None = None) -> None:
        self.cfg = cfg or Bio041Config()
        self.device = torch.device(self.cfg.device)
        self.codec = codec or EnglishCharCodec041(
            n_in_dim=self.cfg.n_char_in,
            n_out_dim=self.cfg.n_char_out,
        )
        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)

        # Exact contiguous population layout (sum == cfg.n_total == 4096)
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
        assert off == self.n_exc, f"Exc layout mismatch: {off} != {self.n_exc}"
        self.sl_inh = slice(off, off + self.n_inh); off += self.n_inh
        assert off == self.n_total, f"Total layout mismatch: {off} != {self.n_total}"

        self.neuron_is_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.bool)
        self.neuron_is_exc[: self.n_exc] = True
        self.neuron_sign = torch.where(self.neuron_is_exc, 1.0, -1.0)

        # Heterogeneous membrane time constants (log-uniform)
        u_tau = torch.rand(self.n_total, generator=self.torch_gen, device=self.device)
        tau = self.cfg.tau_min * (self.cfg.tau_max / self.cfg.tau_min) ** u_tau
        self.beta = torch.exp(-1.0 / tau)
        self.beta_ahp = math.exp(-1.0 / self.cfg.tau_ahp)
        self.ref_dur = torch.where(
            self.neuron_is_exc,
            torch.full((self.n_total,), self.cfg.ref_e, device=self.device, dtype=torch.int32),
            torch.full((self.n_total,), self.cfg.ref_i, device=self.device, dtype=torch.int32),
        )

        # Neuron dynamic states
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

        # Current frame accumulators
        self.frame_act_accum = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.frame_i_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.frame_i_inh = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.last_i_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        self.last_i_inh = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)

        # Hidden local self-prediction state (purely local, no backprop)
        self.pred_rate_self = torch.full((self.n_total,), self.cfg.r_target, device=self.device, dtype=torch.float32)
        self.prev_ctx_act = torch.zeros(self.cfg.n_ctx, device=self.device, dtype=torch.float32)

        # Autonomous neural PBWM gate state (M2: reads ONLY neural activity a_ctx)
        self.wm_latch = torch.zeros(self.cfg.n_char_in, device=self.device, dtype=torch.float32)
        self.w_gate = torch.randn((3, self.cfg.n_ctx), generator=self.torch_gen, device=self.device) * 0.05
        self.b_gate = torch.zeros(3, device=self.device, dtype=torch.float32)
        self.e_gate = torch.zeros((3, self.cfg.n_ctx), device=self.device, dtype=torch.float32)
        self.e_b_gate = torch.zeros(3, device=self.device, dtype=torch.float32)
        self.reward_baseline = 0.0
        self.wm_rec_enabled = True
        self.growth_enabled = False
        self.growth_events = 0

        # Build sparse Dale-compliant graph (exactly cfg.n_synapses_init == 131_072)
        self._init_synapses()
        self._init_dfa_matrix()

        # Precompute static boolean masks for ablations and readout-only training
        self.mask_dst_out = (self.syn_dst >= self.sl_char_out.start) & (self.syn_dst < self.sl_char_out.stop)
        self.mask_src_ctx = (self.syn_src >= self.sl_ctx.start) & (self.syn_src < self.sl_ctx.stop)
        self.mask_dst_ctx = (self.syn_dst >= self.sl_ctx.start) & (self.syn_dst < self.sl_ctx.stop)
        self.mask_src_wm = (self.syn_src >= self.sl_wm.start) & (self.syn_src < self.sl_wm.stop)
        self.mask_dst_wm = (self.syn_dst >= self.sl_wm.start) & (self.syn_dst < self.sl_wm.stop)

        # e-prop per-synapse traces (updated exclusively from pre_delayed)
        self.syn_z_pre = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_elig = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_m_plastic = torch.ones(self.n_syn, device=self.device, dtype=torch.float32)

        # Counters & provenance
        self.current_provenance = Provenance.REAL_ENV
        self.eval_mode = False
        self.last_pre_delayed_sum = 0.0
        self.last_hidden_grad_norm = 0.0
        self.last_out_grad_norm = 0.0

    # ------------------------------------------------------------------
    # Graph construction (exact 131,072 synapses)
    # ------------------------------------------------------------------
    def _sample_edges(
        self,
        src_start: int,
        src_stop: int,
        dst_start: int,
        dst_stop: int,
        count: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        src = rng.integers(src_start, src_stop, size=count, dtype=np.int64)
        dst = rng.integers(dst_start, dst_stop, size=count, dtype=np.int64)
        return src, dst

    def _init_synapses(self) -> None:
        rng = np.random.default_rng(self.cfg.seed + 17)
        target_total = int(self.cfg.n_synapses_init)

        parts_src: list[np.ndarray] = []
        parts_dst: list[np.ndarray] = []

        def add_block(sa: int, sb: int, da: int, db: int, n: int) -> None:
            if n <= 0 or sb <= sa or db <= da:
                return
            s, d = self._sample_edges(sa, sb, da, db, n, rng)
            parts_src.append(s)
            parts_dst.append(d)

        # Sensory & structured sparse blocks across unified graph
        add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_ctx.start, self.sl_ctx.stop, 8_192)
        add_block(self.sl_char_in.start, self.sl_char_in.stop, self.sl_wm.start, self.sl_wm.stop, 2_048)
        add_block(self.sl_vis.start, self.sl_vis.stop, self.sl_ctx.start, self.sl_ctx.stop, 2_048)

        # Rich sparse readout inside the 131k budget (strictly real spiking synapses)
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_char_out.start, self.sl_char_out.stop, 12_288)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_char_out.start, self.sl_char_out.stop, 4_096)
        add_block(self.sl_ep.start, self.sl_ep.stop, self.sl_char_out.start, self.sl_char_out.stop, 2_048)

        # Recurrent context, WM, EP, output feedback
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_wm.start, self.sl_wm.stop, 6_144)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_wm.start, self.sl_wm.stop, 4_096)
        add_block(self.sl_wm.start, self.sl_wm.stop, self.sl_ctx.start, self.sl_ctx.stop, 4_096)
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_ep.start, self.sl_ep.stop, 4_096)
        add_block(self.sl_ep.start, self.sl_ep.stop, self.sl_ctx.start, self.sl_ctx.stop, 4_096)
        add_block(self.sl_char_out.start, self.sl_char_out.stop, self.sl_ctx.start, self.sl_ctx.stop, 2_048)
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_act.start, self.sl_act.stop, 1_024)

        # E -> I and I -> E/I scaled fairly with E/I profile while keeping exact total 131,072
        n_e_to_i = 16_384 if self.cfg.ei_profile == "balanced_80_20" else 8_192
        n_i_to_e = 24_576 if self.cfg.ei_profile == "balanced_80_20" else 12_288
        n_i_to_i = 4_096 if self.cfg.ei_profile == "balanced_80_20" else 2_048
        add_block(0, self.sl_ctx.stop, self.sl_inh.start, self.sl_inh.stop, n_e_to_i)
        add_block(self.sl_inh.start, self.sl_inh.stop, self.sl_ctx.start, self.sl_act.stop, n_i_to_e)
        add_block(self.sl_inh.start, self.sl_inh.stop, self.sl_inh.start, self.sl_inh.stop, n_i_to_i)

        # Remaining budget goes to P_ctx -> P_ctx recurrent connections
        used = int(sum(len(a) for a in parts_src))
        rem = target_total - used
        assert rem > 0, f"Budget exceeded: used={used} > target={target_total}"
        add_block(self.sl_ctx.start, self.sl_ctx.stop, self.sl_ctx.start, self.sl_ctx.stop, rem)

        src_np = np.concatenate(parts_src)
        dst_np = np.concatenate(parts_dst)
        assert len(src_np) == target_total

        # Axonal delays uniform in [1, d_max]
        delay_np = rng.integers(1, int(self.cfg.d_max) + 1, size=target_total, dtype=np.int64)
        branch_np = rng.integers(0, int(self.cfg.n_branches), size=target_total, dtype=np.int64)

        self.syn_src = torch.from_numpy(src_np).to(self.device)
        self.syn_dst = torch.from_numpy(dst_np).to(self.device)
        self.syn_delay = torch.from_numpy(delay_np).to(self.device)
        self.syn_branch = torch.from_numpy(branch_np).to(self.device)
        self.n_syn = target_total

        self.syn_sign = self.neuron_sign[self.syn_src]
        self.syn_is_exc = self.syn_sign > 0

        # Fan-in calibration (BIO-0027 Brunel reference)
        k_e = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        k_i = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        k_e.index_add_(0, self.syn_dst, self.syn_is_exc.float())
        k_i.index_add_(0, self.syn_dst, (~self.syn_is_exc).float())
        self.fan_in_e = k_e
        self.fan_in_i = k_i

        jitter = 0.75 + 0.50 * torch.rand(self.n_syn, generator=self.torch_gen, device=self.device)
        if self.cfg.brunel_calibrated:
            # Excitatory weights scaled by 1/sqrt(K_E)
            w_e_per_dst = self.cfg.w_exc_base / torch.sqrt(torch.clamp(k_e, min=1.0))
            w_e = w_e_per_dst[self.syn_dst] * jitter
            # Boost direct sensory -> ctx/wm slightly so input drives clear sparse patterns
            is_char_in_src = (self.syn_src >= self.sl_char_in.start) & (self.syn_src < self.sl_char_in.stop)
            w_e = torch.where(is_char_in_src, torch.full_like(w_e, 0.36) * jitter, w_e)
            # Inhibitory weights calibrated to match total E drive per postsynaptic neuron times g_inh
            sum_e_per_dst = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
            sum_e_per_dst.index_add_(0, self.syn_dst, torch.where(self.syn_is_exc, w_e, torch.zeros_like(w_e)))
            w_i_per_dst = self.cfg.g_inh * sum_e_per_dst / torch.clamp(k_i, min=1.0)
            w_i = torch.clamp(w_i_per_dst[self.syn_dst] * jitter, max=self.cfg.w_max)
            self.syn_w = torch.where(self.syn_is_exc, w_e, w_i)
        else:
            # Legacy uncalibrated raw init (identical E & I distribution) for BIO-0027 paired ablation
            w_raw = torch.where(
                self.syn_is_exc,
                torch.full((self.n_syn,), self.cfg.w_exc_base, device=self.device) * jitter,
                torch.full((self.n_syn,), self.cfg.w_inh_raw, device=self.device) * jitter,
            )
            self.syn_w = torch.clamp(w_raw, min=0.0, max=self.cfg.w_max)

        # Ensure output population readout starts centered near zero-balanced noise
        is_out_dst = (self.syn_dst >= self.sl_char_out.start) & (self.syn_dst < self.sl_char_out.stop)
        self.syn_w = torch.where(is_out_dst & self.syn_is_exc, self.syn_w * 0.65, self.syn_w)
        self.syn_w = torch.clamp(self.syn_w, min=0.0, max=self.cfg.w_max)

    def _init_dfa_matrix(self) -> None:
        """Fixed sparse Direct Feedback Alignment matrix B_dfa: [n_total, vocab_size]."""
        v = self.codec.vocab_size
        b = torch.randn((self.n_total, v), generator=self.torch_gen, device=self.device)
        # Keep sparse (25% active) and scaled for stability
        mask = (torch.rand((self.n_total, v), generator=self.torch_gen, device=self.device) < 0.25).float()
        scale = self.cfg.dfa_scale / math.sqrt(max(1.0, 0.25 * v))
        self.b_dfa = b * mask * scale
        # Only hidden neurons use DFA; output neurons use direct output error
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
        self.frame_i_exc.zero_()
        self.frame_i_inh.zero_()
        self.syn_z_pre.zero_()
        self.syn_elig.zero_()
        self.prev_ctx_act.zero_()
        self.e_gate.zero_()
        self.e_b_gate.zero_()
        if reset_wm:
            self.wm_latch.zero_()

    def snapshot_full_state(self) -> dict[str, torch.Tensor | int | float | bool]:
        """Full tensor snapshot for EVAL isolation and causal ablation checks."""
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
            "frame_i_exc": self.frame_i_exc.clone(),
            "frame_i_inh": self.frame_i_inh.clone(),
            "last_i_exc": self.last_i_exc.clone(),
            "last_i_inh": self.last_i_inh.clone(),
            "pred_rate_self": self.pred_rate_self.clone(),
            "prev_ctx_act": self.prev_ctx_act.clone(),
            "wm_latch": self.wm_latch.clone(),
            "w_gate": self.w_gate.clone(),
            "b_gate": self.b_gate.clone(),
            "e_gate": self.e_gate.clone(),
            "e_b_gate": self.e_b_gate.clone(),
            "syn_w": self.syn_w.clone(),
            "syn_z_pre": self.syn_z_pre.clone(),
            "syn_elig": self.syn_elig.clone(),
            "syn_m_plastic": self.syn_m_plastic.clone(),
            "reward_baseline": float(self.reward_baseline),
            "wm_rec_enabled": bool(self.wm_rec_enabled),
            "growth_enabled": bool(self.growth_enabled),
            "eval_mode": bool(self.eval_mode),
        }

    def restore_full_state(self, snap: dict[str, torch.Tensor | int | float | bool]) -> None:
        self.v.copy_(snap["v"])  # type: ignore[arg-type]
        self.spikes.copy_(snap["spikes"])  # type: ignore[arg-type]
        self.ref_cnt.copy_(snap["ref_cnt"])  # type: ignore[arg-type]
        self.ahp.copy_(snap["ahp"])  # type: ignore[arg-type]
        self.theta.copy_(snap["theta"])  # type: ignore[arg-type]
        self.r_bar.copy_(snap["r_bar"])  # type: ignore[arg-type]
        self.b_bias.copy_(snap["b_bias"])  # type: ignore[arg-type]
        self.spike_hist.copy_(snap["spike_hist"])  # type: ignore[arg-type]
        self.hist_ptr = int(snap["hist_ptr"])
        self.tick_count = int(snap["tick_count"])
        self.frame_act_accum.copy_(snap["frame_act_accum"])  # type: ignore[arg-type]
        self.frame_i_exc.copy_(snap["frame_i_exc"])  # type: ignore[arg-type]
        self.frame_i_inh.copy_(snap["frame_i_inh"])  # type: ignore[arg-type]
        self.last_i_exc.copy_(snap["last_i_exc"])  # type: ignore[arg-type]
        self.last_i_inh.copy_(snap["last_i_inh"])  # type: ignore[arg-type]
        self.pred_rate_self.copy_(snap["pred_rate_self"])  # type: ignore[arg-type]
        self.prev_ctx_act.copy_(snap["prev_ctx_act"])  # type: ignore[arg-type]
        self.wm_latch.copy_(snap["wm_latch"])  # type: ignore[arg-type]
        self.w_gate.copy_(snap["w_gate"])  # type: ignore[arg-type]
        self.b_gate.copy_(snap["b_gate"])  # type: ignore[arg-type]
        self.e_gate.copy_(snap["e_gate"])  # type: ignore[arg-type]
        self.e_b_gate.copy_(snap["e_b_gate"])  # type: ignore[arg-type]
        self.syn_w.copy_(snap["syn_w"])  # type: ignore[arg-type]
        self.syn_z_pre.copy_(snap["syn_z_pre"])  # type: ignore[arg-type]
        self.syn_elig.copy_(snap["syn_elig"])  # type: ignore[arg-type]
        self.syn_m_plastic.copy_(snap["syn_m_plastic"])  # type: ignore[arg-type]
        self.reward_baseline = float(snap["reward_baseline"])
        self.wm_rec_enabled = bool(snap["wm_rec_enabled"])
        self.growth_enabled = bool(snap["growth_enabled"])
        self.eval_mode = bool(snap["eval_mode"])

    @contextlib.contextmanager
    def eval_context(self):
        """Strict EVAL isolation: zero persistent drift across ALL tensors."""
        snap = self.snapshot_full_state()
        prev_prov = self.current_provenance
        self.eval_mode = True
        self.current_provenance = Provenance.EVAL
        try:
            yield
        finally:
            self.restore_full_state(snap)
            self.current_provenance = prev_prov

    def state_digest(self) -> float:
        """Compact checksum across weights, thresholds, WM, biases, and plastic masks."""
        return float(
            (
                self.syn_w.double().sum()
                + self.theta.double().sum()
                + self.b_bias.double().sum()
                + self.w_gate.double().sum()
                + self.wm_latch.double().sum()
                + self.syn_m_plastic.double().sum()
            ).item()
        )

    # ------------------------------------------------------------------
    # Single-path delayed tick engine (ZERO double delivery)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step_one_tick(
        self,
        ext_current: torch.Tensor | None = None,
        add_noise: bool = True,
    ) -> torch.Tensor:
        """Advance network by exactly 1 Neural Tick using ONLY delayed `spike_hist`."""
        # 1. Single-path causal axonal delay lookup (d in [1, d_max])
        #    hist_ptr points to the NEXT slot to write; most recent spike is at (hist_ptr - 1).
        read_slots = (self.hist_ptr - self.syn_delay) % self.ring_len
        pre_delayed = self.spike_hist[read_slots, self.syn_src]

        # 2. Accumulate excitatory & inhibitory currents (single delivery only)
        eff_w = self.syn_w * pre_delayed
        i_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        i_inh = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        i_exc.index_add_(0, self.syn_dst, torch.where(self.syn_is_exc, eff_w, torch.zeros_like(eff_w)))
        i_inh.index_add_(0, self.syn_dst, torch.where(~self.syn_is_exc, eff_w, torch.zeros_like(eff_w)))

        if self.cfg.kappa_nmda > 0:
            i_exc = self.cfg.kappa_nmda * torch.tanh(i_exc / self.cfg.kappa_nmda)
        if self.cfg.kappa_inh > 0:
            i_inh = self.cfg.kappa_inh * torch.tanh(i_inh / self.cfg.kappa_inh)

        # 3. External sensory drive + autonomous WM drive + optional background noise
        i_ext = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        if ext_current is not None:
            i_ext = i_ext + ext_current * self.cfg.ext_gain
        if self.wm_rec_enabled and self.cfg.wm_drive_gain > 0.0:
            # Broadcast WM latch into all 4 WM slots (real spiking population P_wm)
            wm_drive = self.wm_latch.repeat(self.cfg.n_wm_slots) * self.cfg.wm_drive_gain
            i_ext[self.sl_wm] = i_ext[self.sl_wm] + wm_drive
        if self.cfg.bg_drive != 0.0:
            i_ext = i_ext + self.cfg.bg_drive
        if add_noise and self.cfg.bg_noise_std > 0.0:
            noise = torch.randn(self.n_total, generator=self.torch_gen, device=self.device) * self.cfg.bg_noise_std
            i_ext = i_ext + noise

        # 4. LIF membrane update with refractory period & AHP adaptation
        in_ref = self.ref_cnt > 0
        v_next = self.beta * self.v + i_exc - i_inh + i_ext + self.b_bias - self.ahp
        v_next = torch.clamp(v_next, min=self.cfg.v_min, max=self.cfg.v_max)
        v_next = torch.where(in_ref, torch.full_like(v_next, self.cfg.v_reset), v_next)

        # Surrogate pseudo-derivative computed BEFORE reset
        psi = self.cfg.gamma_pd * torch.clamp(
            1.0 - torch.abs(v_next - self.theta) / self.cfg.v_scale_pd,
            min=0.0,
        )

        # Threshold crossing -> discrete binary spikes {0, 1}
        new_spikes = (v_next >= self.theta).float()
        new_spikes = torch.where(in_ref, torch.zeros_like(new_spikes), new_spikes)

        # Membrane reset & refractory countdown
        self.v = torch.where(new_spikes > 0.5, torch.full_like(v_next, self.cfg.v_reset), v_next)
        self.ref_cnt = torch.where(
            new_spikes > 0.5,
            self.ref_dur,
            torch.clamp(self.ref_cnt - 1, min=0),
        )
        self.ahp = self.beta_ahp * self.ahp + self.cfg.alpha_ahp * new_spikes
        self.spikes = new_spikes

        # 5. Update e-prop local eligibility traces from the SAME `pre_delayed`
        self.syn_z_pre = self.cfg.rho_z * self.syn_z_pre + pre_delayed
        self.syn_elig = self.cfg.rho_elig * self.syn_elig + self.syn_z_pre * psi[self.syn_dst]

        # 6. Write new spikes into ring buffer slot `hist_ptr`, then advance
        self.spike_hist[self.hist_ptr] = new_spikes
        self.hist_ptr = (self.hist_ptr + 1) % self.ring_len
        self.tick_count += 1

        # Accumulate frame statistics (zero .item() calls in hot loop)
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
        char_drive_gain: float = 1.65,
        collect_spike_matrix: bool = False,
    ) -> tuple[FrameSeal, np.ndarray | None]:
        """Run one Sensory Frame of `t_frame` Neural Ticks and SEAL prediction before target reveal."""
        tf = int(t_frame or self.cfg.t_frame)
        self.frame_act_accum.zero_()
        self.frame_i_exc.zero_()
        self.frame_i_inh.zero_()
        if reset_elig_on_start:
            self.syn_elig.zero_()
            self.syn_z_pre.zero_()

        ext = None
        if token_id is not None:
            ext = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
            ext[self.sl_char_in] = self.codec.encode_char_spike(token_id, self.device) * char_drive_gain

        spike_mat: list[torch.Tensor] | None = [] if collect_spike_matrix else None
        for _ in range(tf):
            sp = self.step_one_tick(ext_current=ext, add_noise=add_noise)
            if spike_mat is not None:
                spike_mat.append(sp.detach().cpu())

        out_counts = self.frame_act_accum[self.sl_char_out].clone()
        frame_act = self.frame_act_accum / float(tf)
        ctx_act = frame_act[self.sl_ctx].clone()
        seal = FrameSeal(
            out_counts=out_counts,
            pred_rate=out_counts / float(tf),
            frame_act=frame_act,
            elig_snapshot=self.syn_elig.clone(),
            ctx_act=ctx_act,
            decode=self.codec.decode_from_output_spikes(out_counts),
        )
        mat_np = torch.stack(spike_mat, dim=0).numpy() if spike_mat is not None else None
        return seal, mat_np

    # ------------------------------------------------------------------
    # M1: e-prop local learning (5-group ablation, ZERO backprop)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def apply_eprop_update(
        self,
        seal: FrameSeal,
        target_token_id: int,
        mode: str = "hybrid",
        provenance: Provenance = Provenance.REAL_ENV,
        apply_homeo: bool = True,
    ) -> dict[str, float]:
        """Update plastic synapses from a SEALED frame prediction and target token."""
        pol = PROVENANCE_MATRIX[provenance]
        if self.eval_mode or pol.g_cand == 0 or mode == "frozen_random":
            return {"loss_ce": 0.0, "out_err_norm": 0.0, "hid_err_norm": 0.0}

        v = self.codec.vocab_size
        # Pure spike-rate softmax over P_char_out[0..v-1] counts
        logits = seal.out_counts[:v] * self.cfg.temp_sm
        probs = torch.softmax(logits, dim=0)
        tgt = torch.zeros(v, device=self.device, dtype=torch.float32)
        tgt[int(target_token_id)] = 1.0
        loss_ce = float(-torch.log(torch.clamp(probs[int(target_token_id)], min=1e-6)).item())

        # Local output teaching signal (target - predicted probability)
        l_out_v = tgt - probs
        l_full = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        l_full[self.sl_char_out.start : self.sl_char_out.start + v] = l_out_v

        # Hidden learning signal depends strictly on BIO-0027 ablation mode
        l_hid = torch.zeros(self.n_total, device=self.device, dtype=torch.float32)
        if mode in ("self_only", "hybrid"):
            # Purely local next-frame self-prediction error (no output target)
            l_self = torch.clamp(seal.frame_act - self.pred_rate_self, -self.cfg.delta_clip, self.cfg.delta_clip)
            l_self[self.sl_char_out] = 0.0
            l_self[self.sl_char_in] = 0.0
            l_self[self.sl_vis] = 0.0
            self.pred_rate_self = 0.90 * self.pred_rate_self + 0.10 * seal.frame_act
            if mode == "self_only":
                l_hid = l_self
            else:
                l_hid = l_hid + self.cfg.lambda_self * l_self
        if mode in ("dfa_only", "hybrid"):
            # Fixed sparse random Direct Feedback Alignment broadcast (zero backprop)
            l_dfa = torch.mv(self.b_dfa, l_out_v)
            l_dfa = torch.clamp(l_dfa, -self.cfg.delta_clip, self.cfg.delta_clip)
            if mode == "dfa_only":
                l_hid = l_dfa
            else:
                l_hid = l_hid + self.cfg.lambda_dfa * l_dfa

        if mode == "readout_only":
            l_total = l_full
            eta_syn = torch.where(self.mask_dst_out, self.cfg.eta_readout, 0.0)
        else:
            l_total = l_full + l_hid
            eta_syn = torch.where(self.mask_dst_out, self.cfg.eta_readout, self.cfg.eta_hidden)

        # Combine Dale-signed plasticity while honoring mature freeze mask `syn_m_plastic` on E & I
        l_dst = l_total[self.syn_dst]
        dw_exc = eta_syn * l_dst * seal.elig_snapshot
        # For inhibitory synapses (syn_sign == -1): strengthen inhibition when postsynaptic error is negative
        dw_inh = -self.cfg.eta_inh * l_dst * seal.elig_snapshot
        dw = torch.where(self.syn_is_exc, dw_exc, dw_inh) * self.syn_m_plastic
        self.syn_w = torch.clamp(self.syn_w + dw, min=0.0, max=self.cfg.w_max)

        # Output bias update (strictly per-neuron local rate bias, zero input matrix!)
        out_bias_lr = self.cfg.eta_readout * 0.15
        self.b_bias[self.sl_char_out.start : self.sl_char_out.start + v] = torch.clamp(
            self.b_bias[self.sl_char_out.start : self.sl_char_out.start + v] + out_bias_lr * l_out_v,
            min=-0.6,
            max=0.6,
        )

        # Slow bounded homeostasis on thresholds only
        if apply_homeo and pol.g_homeo == 1:
            self.r_bar = (1.0 - self.cfg.alpha_r_bar) * self.r_bar + self.cfg.alpha_r_bar * seal.frame_act
            self.theta = torch.clamp(
                self.theta + self.cfg.eta_theta * (self.r_bar - self.cfg.r_target),
                min=self.cfg.theta_min,
                max=self.cfg.theta_max,
            )

        out_norm = float(torch.linalg.vector_norm(l_out_v).item())
        hid_norm = float(torch.linalg.vector_norm(l_hid).item())
        self.last_out_grad_norm = out_norm
        self.last_hidden_grad_norm = hid_norm
        return {"loss_ce": loss_ce, "out_err_norm": out_norm, "hid_err_norm": hid_norm}

    # ------------------------------------------------------------------
    # M2: Autonomous neural PBWM gating (zero external cue-time or gate controls)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def autonomous_gate_step(
        self,
        char_token_id: int,
        ctx_act: torch.Tensor,
        explore: bool = True,
    ) -> dict[str, float | int]:
        """Compute PBWM gate strictly from neural activity `ctx_act` (NO cue time/label!)."""
        logits = torch.mv(self.w_gate, ctx_act) + self.b_gate
        probs = torch.softmax(logits, dim=0)
        explored = False
        if explore and float(self.np_rng.random()) < self.cfg.gate_eps:
            action = int(self.np_rng.integers(0, 3))
            explored = True
        else:
            action = int(torch.argmax(probs).item())

        p_max = float(probs[action].item())
        if (not explored) and p_max <= 0.50:
            # BIO-0023 #2 neutral regime when no gate dominates during exploitation
            rho = self.cfg.rho_neutral
            self.wm_latch = rho * self.wm_latch
            eff_action = -1  # neutral
        elif action == 0:  # MAINTAIN
            self.wm_latch = self.cfg.rho_hold * self.wm_latch
            eff_action = 0
        elif action == 1:  # WRITE current raw character receptor pattern
            x_in = self.codec.encode_char_spike(char_token_id, self.device)
            self.wm_latch = (1.0 - self.cfg.alpha_wm_write) * self.wm_latch + self.cfg.alpha_wm_write * x_in
            eff_action = 1
        else:  # CLEAR
            self.wm_latch = self.cfg.rho_clear * self.wm_latch
            eff_action = 2

        # Accumulate REINFORCE-style local gate eligibility trace
        one_hot = torch.zeros(3, device=self.device, dtype=torch.float32)
        one_hot[action] = 1.0
        grad_logit = one_hot - probs
        self.e_gate = self.cfg.rho_gate_elig * self.e_gate + torch.outer(grad_logit, ctx_act)
        self.e_b_gate = self.cfg.rho_gate_elig * self.e_b_gate + grad_logit
        return {"action": action, "eff_action": eff_action, "p_max": p_max}

    @torch.no_grad()
    def apply_gate_reward(self, reward_m: float) -> None:
        """Apply delayed episode reward M to PBWM gate weights using eligibility trace."""
        if self.eval_mode:
            return
        adv = float(reward_m) - self.reward_baseline
        self.reward_baseline = 0.95 * self.reward_baseline + 0.05 * float(reward_m)
        self.w_gate = torch.clamp(self.w_gate + self.cfg.eta_gate * adv * self.e_gate, min=-2.0, max=2.0)
        self.b_gate = torch.clamp(self.b_gate + self.cfg.eta_gate * adv * self.e_b_gate, min=-2.0, max=2.0)
        self.e_gate.zero_()
        self.e_b_gate.zero_()

    # ------------------------------------------------------------------
    # M3: Pure-spike autoregressive generation (zero string concat / zero matrices)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_from_spikes(
        self,
        prompt: str,
        max_len: int | None = None,
        add_noise: bool = False,
        reset_before: bool = True,
    ) -> dict[str, object]:
        """Feed prompt and autoregressively loop P_char_out spikes -> P_char_in."""
        limit = int(max_len or self.cfg.max_gen_len)
        prompt_ids = self.codec.encode_ids(prompt, add_bos=False, add_eos=False)
        gen_ids: list[int] = []
        stop_reason = "hard_cutoff"
        zero_steps = 0
        tie_steps = 0

        with self.eval_context():
            if reset_before:
                self.reset_dynamics(reset_wm=True)
            seal: FrameSeal | None = None
            for tid in prompt_ids:
                seal, _ = self.run_frame_char(tid, add_noise=add_noise, reset_elig_on_start=False)
            for _ in range(limit):
                if seal is None:
                    stop_reason = "silent"
                    break
                dec = seal.decode
                if dec.is_zero:
                    zero_steps += 1
                    stop_reason = "silent"
                    break
                if dec.is_tie:
                    tie_steps += 1
                if dec.token_id == self.codec.eos_id:
                    stop_reason = "eos"
                    break
                gen_ids.append(dec.token_id)
                # Pure autoregressive feedback: decoded spike token -> P_char_in
                seal, _ = self.run_frame_char(dec.token_id, add_noise=add_noise, reset_elig_on_start=False)

        return {
            "prompt": prompt,
            "token_ids": gen_ids,
            "text": self.codec.decode_ids(gen_ids, stop_at_eos=True),
            "stop_reason": stop_reason,  # "eos" | "silent" | "hard_cutoff"
            "len": len(gen_ids),
            "zero_steps": zero_steps,
            "tie_steps": tie_steps,
        }

    # ------------------------------------------------------------------
    # Full dynamics diagnostics (BIO-0027 M0)
    # ------------------------------------------------------------------
    @staticmethod
    def compute_dynamics_stats(
        spike_mat: np.ndarray,
        n_exc: int,
        ref_e: int = 2,
        i_exc_mean: np.ndarray | None = None,
        i_inh_mean: np.ndarray | None = None,
    ) -> dict[str, object]:
        """Compute full E/I firing rates, percentiles, silent/sat fracs, Golomb synchrony, ISI CV."""
        t_steps, n_total = spike_mat.shape
        rates = spike_mat.mean(axis=0)
        r_e = rates[:n_exc]
        r_i = rates[n_exc:]
        e_sat_thr = 0.85 / float(max(1, ref_e))  # e.g. 0.425 for ref_e=2 (ceiling 0.50)

        # Golomb synchrony chi = sqrt(Var(A_pop) / mean(Var(a_i)))
        a_pop_e = spike_mat[:, :n_exc].mean(axis=1)
        var_pop_e = float(np.var(a_pop_e))
        mean_var_i_e = float(np.mean(np.var(spike_mat[:, :n_exc], axis=0)))
        golomb_e = math.sqrt(max(0.0, var_pop_e) / mean_var_i_e) if mean_var_i_e > 1e-8 else 0.0

        # ISI CV across excitatory neurons with >= 3 spikes
        isis: list[float] = []
        for idx in range(0, n_exc, max(1, n_exc // 256)):
            times = np.flatnonzero(spike_mat[:, idx] > 0.5)
            if len(times) >= 3:
                isis.extend(np.diff(times).tolist())
        isi_cv = float(np.std(isis) / np.mean(isis)) if len(isis) >= 5 and np.mean(isis) > 1e-8 else 0.0

        out: dict[str, object] = {
            "t_steps": int(t_steps),
            "e_rate_mean": float(r_e.mean()),
            "e_rate_std": float(r_e.std()),
            "e_rate_p10_p50_p90_max": [
                float(np.percentile(r_e, 10)),
                float(np.percentile(r_e, 50)),
                float(np.percentile(r_e, 90)),
                float(np.max(r_e)),
            ],
            "i_rate_mean": float(r_i.mean()),
            "i_rate_p50_p90_max": [
                float(np.percentile(r_i, 50)),
                float(np.percentile(r_i, 90)),
                float(np.max(r_i)),
            ],
            "e_silent_frac": float(np.mean(r_e == 0.0)),
            "e_saturated_frac": float(np.mean(r_e >= e_sat_thr)),
            "i_silent_frac": float(np.mean(r_i == 0.0)),
            "golomb_sync_e": float(golomb_e),
            "isi_cv_e": float(isi_cv),
        }
        if i_exc_mean is not None and i_inh_mean is not None:
            ie_e = i_exc_mean[:n_exc]
            ii_e = i_inh_mean[:n_exc]
            out["i_exc_mean_std_max_on_e"] = [float(ie_e.mean()), float(ie_e.std()), float(ie_e.max())]
            out["i_inh_mean_std_max_on_e"] = [float(ii_e.mean()), float(ii_e.std()), float(ii_e.max())]
            out["ei_current_ratio_on_e"] = float(ie_e.mean() / max(1e-6, ii_e.mean()))
        return out
