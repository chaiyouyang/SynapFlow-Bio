"""SynapGenesis043Substrate (Bio 0.4.3): representation de-collapse, true autonomous sprouting, mature protection, and continual learning."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from .char_codec import EnglishCharCodec043, SpikeDecodeResult043
from .config import PROVENANCE_MATRIX, Provenance, SynapGenesis043Config


@dataclass
class FrameSeal043:
    out_counts: torch.Tensor
    tok_counts: torch.Tensor
    first_ticks: torch.Tensor
    pred_rate: torch.Tensor
    frame_act: torch.Tensor
    elig_snapshot: torch.Tensor
    ctx_act: torch.Tensor
    decode: SpikeDecodeResult043


def compute_repr_metrics(vecs: np.ndarray, labels: list[str] | None = None) -> dict[str, float]:
    """Compute raw & centered cosine similarity, variance, effective rank, within/between distance, and LOO entity decodability."""
    n, d = vecs.shape
    if n < 2:
        return {"raw_cos": 0.0, "centered_cos": 0.0, "act_var": 0.0, "eff_rank": 1.0, "dist_within": 0.0, "dist_between": 0.0, "entity_loo_acc": 0.0}

    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    vn = vecs / norms
    cm = vn @ vn.T
    off = ~np.eye(n, dtype=bool)
    raw_cos = float(cm[off].mean())

    centered = vecs - vecs.mean(axis=0, keepdims=True)
    c_norms = np.linalg.norm(centered, axis=1, keepdims=True) + 1e-8
    cn = centered / c_norms
    ccm = cn @ cn.T
    centered_cos = float(ccm[off].mean())
    act_var = float(np.var(vecs, axis=0).mean())

    # Effective rank (Roy & Vetterli 2007): exp(H(normalized singular values))
    s = np.linalg.svd(centered, compute_uv=False)
    s_sum = float(s.sum())
    if s_sum > 1e-10:
        p = s / s_sum
        p = p[p > 1e-12]
        eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    else:
        eff_rank = 1.0

    dist_within = 0.0
    dist_between = 0.0
    loo_acc = 0.0
    if labels is not None and len(labels) == n:
        w_d: list[float] = []
        b_d: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                dist = float(np.linalg.norm(vecs[i] - vecs[j]))
                if labels[i] == labels[j]:
                    w_d.append(dist)
                else:
                    b_d.append(dist)
        dist_within = float(np.mean(w_d)) if w_d else 0.0
        dist_between = float(np.mean(b_d)) if b_d else 0.0

        uniq = sorted(set(labels))
        if len(uniq) >= 2 and all(labels.count(u) >= 2 for u in uniq):
            hits = 0
            for i in range(n):
                best_u = None
                best_dist = 1e18
                for u in uniq:
                    members = [vecs[j] for j in range(n) if j != i and labels[j] == u]
                    cent = np.mean(members, axis=0)
                    dd = float(np.linalg.norm(vecs[i] - cent))
                    if dd < best_dist:
                        best_dist = dd
                        best_u = u
                hits += int(best_u == labels[i])
            loo_acc = hits / n

    return {
        "raw_cos": raw_cos,
        "centered_cos": centered_cos,
        "act_var": act_var,
        "eff_rank": eff_rank,
        "dist_within": dist_within,
        "dist_between": dist_between,
        "entity_loo_acc": loo_acc,
    }


class SynapGenesis043Substrate:
    """Unified 4,096-neuron Scale-S recurrent SNN for Bio 0.4.3 (SynapGenesis)."""

    def __init__(self, cfg: SynapGenesis043Config | None = None, codec: EnglishCharCodec043 | None = None) -> None:
        self.cfg = cfg or SynapGenesis043Config()
        self.device = torch.device(self.cfg.device)
        self.codec = codec or EnglishCharCodec043(n_in_dim=self.cfg.n_char_in)
        self.vocab_size = self.codec.vocab_size
        self.pop_k = int(self.cfg.pop_k)

        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)

        self.n_total = int(self.cfg.n_total)
        self.n_exc = int(self.cfg.n_exc)
        self.n_inh = int(self.cfg.n_inh)
        assert self.n_total == 4096, f"Bio 0.4.3 requires exact 4,096 neurons, got {self.n_total}"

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
        self.n_ctx_fast = self.cfg.n_ctx // 2
        self.sl_ctx_fast = slice(self.sl_ctx.start, self.sl_ctx.start + self.n_ctx_fast)
        self.sl_ctx_slow = slice(self.sl_ctx.start + self.n_ctx_fast, self.sl_ctx.stop)

        self.neuron_is_exc = torch.zeros(self.n_total, device=self.device, dtype=torch.bool)
        self.neuron_is_exc[: self.n_exc] = True
        self.neuron_sign = torch.where(self.neuron_is_exc, 1.0, -1.0)

        # Heterogeneous membrane time constants (with optional explicit fast/slow P_ctx pools)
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

        # On-policy 4-action PBWM (32-dim bottleneck, entropy reg, salience modulation)
        self.wm_latch = torch.zeros(self.cfg.n_char_in, device=self.device, dtype=torch.float32)
        gd = int(self.cfg.gate_lowdim)
        p_raw = torch.randn((gd, self.cfg.n_ctx), generator=self.torch_gen, device=self.device)
        p_mask = (torch.rand((gd, self.cfg.n_ctx), generator=self.torch_gen, device=self.device) < 0.25).float()
        self.p_gate_proj = p_raw * p_mask / math.sqrt(max(1.0, 0.25 * self.cfg.n_ctx))
        self.w_gate = torch.randn((4, gd), generator=self.torch_gen, device=self.device) * 0.05
        self.b_gate = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.e_gate = torch.zeros((4, gd), device=self.device, dtype=torch.float32)
        self.e_b_gate = torch.zeros(4, device=self.device, dtype=torch.float32)
        self.w_critic = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.b_critic = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.e_critic = torch.zeros(gd, device=self.device, dtype=torch.float32)
        self.e_b_critic = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.last_gate_val = 0.0
        self.wm_rec_enabled = True

        # Growth bookkeeping (distinct counters for audit clarity)
        self.growth_events = 0
        self.sprouted_count = 0
        self.g_pressure_ctx = torch.zeros(self.cfg.n_ctx, device=self.device, dtype=torch.float32)

        self._init_synapses()
        self._init_dfa_matrix()
        self._rebuild_masks()

        self.syn_z_pre = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
        self.syn_elig = torch.zeros(self.n_syn, device=self.device, dtype=torch.float32)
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
        self.e_gate.zero_()
        self.e_b_gate.zero_()
        self.e_critic.zero_()
        self.e_b_critic.zero_()
        self.last_gate_val = 0.0
        if reset_wm:
            self.wm_latch.zero_()

    def snapshot_full_state(self) -> dict[str, object]:
        return {
            "v": self.v.clone(), "spikes": self.spikes.clone(), "ref_cnt": self.ref_cnt.clone(),
            "ahp": self.ahp.clone(), "theta": self.theta.clone(), "r_bar": self.r_bar.clone(),
            "b_bias": self.b_bias.clone(), "spike_hist": self.spike_hist.clone(),
            "hist_ptr": int(self.hist_ptr), "tick_count": int(self.tick_count),
            "frame_act_accum": self.frame_act_accum.clone(), "frame_first_tick": self.frame_first_tick.clone(),
            "last_i_exc": self.last_i_exc.clone(), "last_i_inh": self.last_i_inh.clone(),
            "pred_rate_self": self.pred_rate_self.clone(), "wm_latch": self.wm_latch.clone(),
            "w_gate": self.w_gate.clone(), "b_gate": self.b_gate.clone(),
            "e_gate": self.e_gate.clone(), "e_b_gate": self.e_b_gate.clone(),
            "w_critic": self.w_critic.clone(), "b_critic": self.b_critic.clone(),
            "e_critic": self.e_critic.clone(), "e_b_critic": self.e_b_critic.clone(),
            "last_gate_val": float(self.last_gate_val), "wm_rec_enabled": bool(self.wm_rec_enabled),
            "g_pressure_ctx": self.g_pressure_ctx.clone(),
            "syn_src": self.syn_src.clone(), "syn_dst": self.syn_dst.clone(),
            "syn_delay": self.syn_delay.clone(), "syn_sign": self.syn_sign.clone(),
            "syn_is_exc": self.syn_is_exc.clone(), "syn_w": self.syn_w.clone(),
            "syn_z_pre": self.syn_z_pre.clone(), "syn_elig": self.syn_elig.clone(),
            "syn_m_plastic": self.syn_m_plastic.clone(), "n_syn": int(self.n_syn),
            "growth_events": int(self.growth_events), "sprouted_count": int(self.sprouted_count),
            "eval_mode": bool(self.eval_mode),
        }

    def restore_full_state(self, snap: dict[str, object]) -> None:
        for k in ("v", "spikes", "ref_cnt", "ahp", "theta", "r_bar", "b_bias", "spike_hist",
                  "frame_act_accum", "frame_first_tick", "last_i_exc", "last_i_inh", "pred_rate_self",
                  "wm_latch", "w_gate", "b_gate", "e_gate", "e_b_gate", "w_critic", "b_critic",
                  "e_critic", "e_b_critic", "g_pressure_ctx"):
            getattr(self, k).copy_(snap[k])
        self.hist_ptr = int(snap["hist_ptr"])  # type: ignore[arg-type]
        self.tick_count = int(snap["tick_count"])  # type: ignore[arg-type]
        self.last_gate_val = float(snap["last_gate_val"])  # type: ignore[arg-type]
        self.wm_rec_enabled = bool(snap["wm_rec_enabled"])
        n_s = int(snap["n_syn"])  # type: ignore[arg-type]
        if n_s != self.n_syn:
            for k in ("syn_src", "syn_dst", "syn_delay", "syn_sign", "syn_is_exc", "syn_w", "syn_z_pre", "syn_elig", "syn_m_plastic"):
                setattr(self, k, snap[k].clone())  # type: ignore[attr-defined]
            self.n_syn = n_s
            self._rebuild_masks()
        else:
            for k in ("syn_src", "syn_dst", "syn_delay", "syn_sign", "syn_is_exc", "syn_w", "syn_z_pre", "syn_elig", "syn_m_plastic"):
                getattr(self, k).copy_(snap[k])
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

        # P0-1 delayed d=1 lateral basket inhibition inside P_ctx (sparse competition)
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
        if add_noise and self.cfg.bg_noise_std > 0.0:
            i_ext = i_ext + torch.randn(self.n_total, generator=self.torch_gen, device=self.device) * self.cfg.bg_noise_std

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
        self.syn_elig = self.cfg.rho_elig * self.syn_elig + self.syn_z_pre * psi[self.syn_dst]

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
    ) -> FrameSeal043:
        tf = int(t_frame or self.cfg.t_frame)
        self.frame_act_accum.zero_()
        self.frame_first_tick.fill_(float(tf))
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
        dec = self.codec.decode_from_output_spikes(out_counts, pop_k=self.pop_k, first_ticks=first_ticks, tie_rng=tie_rng)
        return FrameSeal043(
            out_counts=out_counts, tok_counts=tok_counts, first_ticks=first_ticks,
            pred_rate=out_counts / float(tf), frame_act=frame_act,
            elig_snapshot=self.syn_elig.clone(), ctx_act=frame_act[self.sl_ctx].clone(), decode=dec,
        )

    @torch.no_grad()
    def apply_synapgenesis_update(
        self,
        seal: FrameSeal043,
        target_token_id: int,
        mode: str = "hybrid",
        provenance: Provenance = Provenance.REAL_ENV,
    ) -> dict[str, float]:
        pol = PROVENANCE_MATRIX[provenance]
        if self.eval_mode or pol.g_cand == 0 or mode == "frozen_random":
            return {"loss_ce": 0.0}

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
        # Accumulate unsupervised local prediction pressure for Group E autonomous sprouting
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

        # P0-1 local anti-Hebbian excess-coactivation decorrelation on P_ctx -> P_ctx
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
        return {"loss_ce": loss_ce}

    # ------------------------------------------------------------------
    # P0-3: Three strictly distinct sprouting methods (Group C / D / E)
    # ------------------------------------------------------------------
    def _append_exc_synapses(self, src_ids: torch.Tensor, dst_ids: torch.Tensor) -> int:
        k = int(len(src_ids))
        if k <= 0:
            return 0
        delays = torch.randint(1, int(self.cfg.d_max) + 1, (k,), generator=self.torch_gen, device=self.device, dtype=torch.long)
        self.syn_src = torch.cat([self.syn_src, src_ids])
        self.syn_dst = torch.cat([self.syn_dst, dst_ids])
        self.syn_delay = torch.cat([self.syn_delay, delays])
        self.syn_sign = torch.cat([self.syn_sign, torch.ones(k, device=self.device, dtype=torch.float32)])
        self.syn_is_exc = torch.cat([self.syn_is_exc, torch.ones(k, device=self.device, dtype=torch.bool)])
        self.syn_w = torch.cat([self.syn_w, torch.full((k,), self.cfg.sprout_w_init, device=self.device, dtype=torch.float32)])
        self.syn_z_pre = torch.cat([self.syn_z_pre, torch.zeros(k, device=self.device, dtype=torch.float32)])
        self.syn_elig = torch.cat([self.syn_elig, torch.zeros(k, device=self.device, dtype=torch.float32)])
        self.syn_m_plastic = torch.cat([self.syn_m_plastic, torch.ones(k, device=self.device, dtype=torch.float32)])
        self.n_syn += k
        self.growth_events += 1
        self.sprouted_count += k
        self._rebuild_masks()
        return k

    @torch.no_grad()
    def random_sprout_synapses(self, provenance: Provenance = Provenance.REAL_ENV) -> int:
        """Group C: random new excitatory edges from P_ctx -> P_char_out/P_ctx up to sprout_cap_syn."""
        if self.eval_mode or PROVENANCE_MATRIX[provenance].g_ext_grow == 0:
            return 0
        n_add = min(int(self.cfg.sprout_max_per_cycle), int(self.cfg.sprout_cap_syn) - int(self.n_syn))
        if n_add <= 0:
            return 0
        src = torch.randint(self.sl_ctx.start, self.sl_ctx.stop, (n_add,), generator=self.torch_gen, device=self.device, dtype=torch.long)
        dst = torch.randint(self.sl_char_out.start, self.sl_char_out.start + self.n_out_used, (n_add,), generator=self.torch_gen, device=self.device, dtype=torch.long)
        return self._append_exc_synapses(src, dst)

    @torch.no_grad()
    def supervised_sprout_synapses(
        self,
        seal: FrameSeal043,
        target_token_id: int,
        provenance: Provenance = Provenance.REAL_ENV,
    ) -> int:
        """Group D (explicitly SUPERVISED): routes top-active P_ctx neurons onto target_token_id population."""
        if self.eval_mode or PROVENANCE_MATRIX[provenance].g_ext_grow == 0:
            return 0
        n_add = min(int(self.cfg.sprout_max_per_cycle), int(self.cfg.sprout_cap_syn) - int(self.n_syn))
        k_src = min(n_add, int((seal.ctx_act > 0.0).sum().item()))
        if k_src <= 0:
            return 0
        top_ctx = torch.topk(seal.ctx_act, k=k_src).indices + self.sl_ctx.start
        dst_start = self.sl_char_out.start + int(target_token_id) * self.pop_k
        dst = dst_start + (torch.arange(k_src, device=self.device, dtype=torch.long) % self.pop_k)
        return self._append_exc_synapses(top_ctx, dst)

    @torch.no_grad()
    def autonomous_sprout_synapses(
        self,
        seal: FrameSeal043,
        provenance: Provenance = Provenance.REAL_ENV,
    ) -> int:
        """Group E (strictly UNSUPERVISED / BIO-D18 #4): zero target-label input!

        Triggers strictly when local self-prediction error pressure exceeds theta_sprout.
        Connects highest-pressure active P_ctx neurons onto most under-firing P_char_out neurons.
        """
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
        return self._append_exc_synapses(top_ctx, top_dst)

    # ------------------------------------------------------------------
    # P0-4: Mature synapse protection mask (applies to both E & I)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def freeze_top_plastic_synapses(self, frac: float = 0.50) -> int:
        """Permanently freeze top `frac` strongest plastic E and I synapses (Dale-symmetric)."""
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

    # ------------------------------------------------------------------
    # P0-2: On-policy 4-action PBWM with entropy reg & salience modulation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def autonomous_gate_step(
        self,
        char_token_id: int,
        ctx_act: torch.Tensor,
        explore: bool = True,
        td_step_update: bool = False,
    ) -> dict[str, float | int]:
        feat = torch.mv(self.p_gate_proj, ctx_act)
        logits = torch.mv(self.w_gate, feat) + self.b_gate
        probs = torch.softmax(logits, dim=0)
        val = float((torch.dot(self.w_critic, feat) + self.b_critic[0]).item())
        action = int(torch.multinomial(probs, 1, generator=self.torch_gen).item()) if explore else int(torch.argmax(probs).item())

        if td_step_update and (not self.eval_mode):
            delta_td = self.cfg.gamma_td * val - self.last_gate_val
            self.w_gate = torch.clamp(self.w_gate + self.cfg.eta_gate * delta_td * self.e_gate, -2.0, 2.0)
            self.b_gate = torch.clamp(self.b_gate + self.cfg.eta_gate * delta_td * self.e_b_gate, -2.0, 2.0)
            self.w_critic = torch.clamp(self.w_critic + self.cfg.eta_critic * delta_td * self.e_critic, -2.0, 2.0)
            self.b_critic = torch.clamp(self.b_critic + self.cfg.eta_critic * delta_td * self.e_b_critic, -2.0, 2.0)

        if action == 0:
            self.wm_latch = self.cfg.rho_hold * self.wm_latch
        elif action == 1:
            self.wm_latch = (1.0 - self.cfg.alpha_wm_write) * self.wm_latch + self.cfg.alpha_wm_write * self.codec.encode_char_spike(char_token_id, self.device)
        elif action == 2:
            self.wm_latch = self.cfg.rho_clear * self.wm_latch
        else:
            self.wm_latch = self.cfg.rho_neutral * self.wm_latch

        sal = 1.0
        if self.cfg.use_salience_elig:
            dev = float(torch.linalg.vector_norm(ctx_act - self.r_bar[self.sl_ctx]).item())
            sal = max(0.2, min(3.0, dev))

        one_hot = torch.zeros(4, device=self.device, dtype=torch.float32)
        one_hot[action] = 1.0
        grad_logit = (one_hot - probs) * sal
        if self.cfg.beta_ent > 0.0 and not self.eval_mode:
            log_p = torch.log(torch.clamp(probs, min=1e-6))
            ent = -torch.sum(probs * log_p)
            grad_ent = probs * (log_p + ent)
            self.w_gate = torch.clamp(self.w_gate + self.cfg.beta_ent * torch.outer(-grad_ent, feat), -2.0, 2.0)
            self.b_gate = torch.clamp(self.b_gate + self.cfg.beta_ent * (-grad_ent), -2.0, 2.0)

        self.e_gate = self.cfg.rho_gate_elig * self.e_gate + torch.outer(grad_logit, feat)
        self.e_b_gate = self.cfg.rho_gate_elig * self.e_b_gate + grad_logit
        self.e_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_critic + feat
        self.e_b_critic = (self.cfg.gamma_td * self.cfg.lam_td) * self.e_b_critic + 1.0
        self.last_gate_val = val
        return {"action": action, "salience": sal, "value": val}

    @torch.no_grad()
    def apply_gate_reward(self, reward_m: float) -> None:
        if self.eval_mode:
            return
        adv = float(reward_m) - self.last_gate_val
        self.w_gate = torch.clamp(self.w_gate + self.cfg.eta_gate * adv * self.e_gate, -2.0, 2.0)
        self.b_gate = torch.clamp(self.b_gate + self.cfg.eta_gate * adv * self.e_b_gate, -2.0, 2.0)
        self.w_critic = torch.clamp(self.w_critic + self.cfg.eta_critic * adv * self.e_critic, -2.0, 2.0)
        self.b_critic = torch.clamp(self.b_critic + self.cfg.eta_critic * adv * self.e_b_critic, -2.0, 2.0)
        self.e_gate.zero_()
        self.e_b_gate.zero_()
        self.e_critic.zero_()
        self.e_b_critic.zero_()
        self.last_gate_val = 0.0

    # ------------------------------------------------------------------
    # Pure-spike autoregressive generation
    # ------------------------------------------------------------------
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
            seal: FrameSeal043 | None = None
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
