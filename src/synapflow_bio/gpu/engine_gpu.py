"""GPU-driven discrete LIF SNN engine (zero Transformer, zero backprop).

Implements two verified execution paths on CUDA (FP32, torch.no_grad()):
  1. `sparse_event`: active spike index compression + CSR outgoing edge expansion
     + deterministic index_add_ into a circular delay ring buffer.
  2. `dense_batched`: batched sparse-COO matrix multiply (matmul) across B=1,16,64.

Also supports exact graph import from CPU BioNetwork for CPU <-> GPU equivalence tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from synapflow_bio.core.config import BioConfig
from synapflow_bio.core.types import TrialTrace
from synapflow_bio.encoding.decoder import decode_output_counts
from synapflow_bio.gpu.device import peak_vram_mib
from synapflow_bio.neurons.populations import PopulationLayout
from synapflow_bio.synapses.graph import SynapseGraph


@dataclass
class GpuTrialResult:
    spikes_by_tick: list[list[int]]
    output_counts: list[int]
    e_spike_counts: dict[int, int]
    e_spike_total: int
    i_spike_total: int
    out_spike_total: int
    deliveries: int
    ticks_simulated: int
    predicted_out: int | None
    margin: int
    refused: bool
    refusal_reason: str
    guard_hit: bool
    guard_reason: str
    nan_detected: bool
    self_excitation_detected: bool
    final_v: np.ndarray | None = None
    peak_vram_mib: float = 0.0


class GpuSnnEngine:
    """Sparse CSR + circular delay ring-buffer LIF simulator on CUDA."""

    def __init__(
        self,
        n_total: int,
        n_in: int,
        n_e: int,
        n_i: int,
        n_out: int,
        beta: float = 0.85,
        v_reset: float = 0.0,
        refractory_ticks: int = 2,
        input_current: float = 1.25,
        delay_max: int = 3,
        max_ticks: int = 64,
        max_deliveries: int = 100_000,
        half_lives: tuple[float, float, float] = (1.0, 4.0, 16.0),
        device: str = "cuda:0",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.n_total = int(n_total)
        self.n_in = int(n_in)
        self.n_e = int(n_e)
        self.n_i = int(n_i)
        self.n_out = int(n_out)
        self.e_start = self.n_in
        self.e_end = self.e_start + self.n_e
        self.i_start = self.e_end
        self.i_end = self.i_start + self.n_i
        self.out_start = self.i_end
        self.out_end = self.out_start + self.n_out

        self.beta = float(beta)
        self.v_reset = float(v_reset)
        self.refractory_ticks = int(refractory_ticks)
        self.input_current = float(input_current)
        self.delay_max = max(1, int(delay_max))
        self.max_ticks = int(max_ticks)
        self.max_deliveries = int(max_deliveries)
        self.ring_len = self.delay_max + 2
        self.half_lives = half_lives

        # Precompute 3-timescale trace decay multipliers: 2^(-1/H_k)
        self.trace_decays = torch.tensor(
            [2.0 ** (-1.0 / h) for h in half_lives],
            dtype=torch.float32,
            device=self.device,
        )

        self.thresholds = torch.ones(self.n_total, dtype=torch.float32, device=self.device)
        # CSR base graph (fixed + compacted mature)
        self.row_ptr = torch.zeros(self.n_total + 1, dtype=torch.int64, device=self.device)
        self.col_dst = torch.empty(0, dtype=torch.int64, device=self.device)
        self.edge_w = torch.empty(0, dtype=torch.float32, device=self.device)
        self.edge_d = torch.empty(0, dtype=torch.int64, device=self.device)
        self.edge_active = torch.empty(0, dtype=torch.bool, device=self.device)
        self.out_deg = torch.zeros(self.n_total, dtype=torch.int64, device=self.device)

        # Optional dense-batched sparse COO matrix per delay d (for throughput profiling)
        self._coo_by_delay: dict[int, torch.Tensor] = {}

        # Bounded incremental delta zone for newly grown edges before compaction
        self.delta_src: list[int] = []
        self.delta_dst: list[int] = []
        self.delta_w: list[float] = []
        self.delta_d: list[int] = []
        self.delta_max_edges: int = 8192

    @torch.no_grad()
    def load_edges_csr(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        weight: np.ndarray,
        delay: np.ndarray,
        active: np.ndarray | None = None,
        build_coo_by_delay: bool = False,
    ) -> None:
        """Load edges into sorted CSR layout on GPU."""
        n_edges = len(src)
        if n_edges == 0:
            self.row_ptr.zero_()
            self.out_deg.zero_()
            self.col_dst = torch.empty(0, dtype=torch.int64, device=self.device)
            self.edge_w = torch.empty(0, dtype=torch.float32, device=self.device)
            self.edge_d = torch.empty(0, dtype=torch.int64, device=self.device)
            self.edge_active = torch.empty(0, dtype=torch.bool, device=self.device)
            self._coo_by_delay = {}
            return

        # Deterministic sort by (src, dst, delay)
        order = np.lexsort((delay, dst, src))
        s = src[order].astype(np.int64)
        d = dst[order].astype(np.int64)
        w = weight[order].astype(np.float32)
        dl = delay[order].astype(np.int64)
        act = np.ones(n_edges, dtype=bool) if active is None else active[order].astype(bool)

        counts = np.bincount(s, minlength=self.n_total)
        row_ptr = np.zeros(self.n_total + 1, dtype=np.int64)
        row_ptr[1:] = np.cumsum(counts)

        self.row_ptr = torch.from_numpy(row_ptr).to(self.device)
        self.out_deg = torch.from_numpy(counts.astype(np.int64)).to(self.device)
        self.col_dst = torch.from_numpy(d).to(self.device)
        self.edge_w = torch.from_numpy(w).to(self.device)
        self.edge_d = torch.from_numpy(dl).to(self.device)
        self.edge_active = torch.from_numpy(act).to(self.device)

        self._coo_by_delay = {}
        if build_coo_by_delay:
            unique_delays = sorted(int(x) for x in np.unique(dl))
            for dv in unique_delays:
                mask = (dl == dv) & act
                if not np.any(mask):
                    continue
                # Matrix shape [N, N] mapping src -> dst: out = W @ s
                indices = torch.from_numpy(np.vstack([d[mask], s[mask]])).to(self.device)
                vals = torch.from_numpy(w[mask]).to(self.device)
                sp = torch.sparse_coo_tensor(
                    indices, vals, size=(self.n_total, self.n_total), dtype=torch.float32, device=self.device
                ).coalesce()
                self._coo_by_delay[dv] = sp

    @torch.no_grad()
    def set_thresholds(self, thresholds: np.ndarray) -> None:
        self.thresholds = torch.from_numpy(thresholds.astype(np.float32)).to(self.device)

    @classmethod
    def from_cpu_graph(
        cls,
        cfg: BioConfig,
        layout: PopulationLayout,
        graph: SynapseGraph,
        thresholds: np.ndarray,
        device: str = "cuda:0",
    ) -> GpuSnnEngine:
        """Import exact state from CPU SynapseGraph for equivalence checks."""
        eng = cls(
            n_total=layout.n_total,
            n_in=layout.n_in,
            n_e=layout.n_e,
            n_i=layout.n_i,
            n_out=layout.n_out,
            beta=cfg.beta,
            v_reset=cfg.v_reset,
            refractory_ticks=cfg.refractory_ticks,
            input_current=cfg.input_current,
            delay_max=cfg.delay_max,
            max_ticks=cfg.max_ticks,
            max_deliveries=cfg.max_deliveries,
            device=device,
        )
        eng.set_thresholds(thresholds)
        srcs, dsts, ws, ds = [], [], [], []
        for e in graph.fixed_edges:
            srcs.append(e.src)
            dsts.append(e.dst)
            ws.append(e.weight)
            ds.append(e.delay)
        for e in graph.iter_mature_edges():
            if not graph.active_group_mask.get(e.group_id, False):
                continue
            srcs.append(e.src)
            dsts.append(e.dst)
            ws.append(e.weight)
            ds.append(e.delay)
        eng.load_edges_csr(
            np.asarray(srcs, dtype=np.int64),
            np.asarray(dsts, dtype=np.int64),
            np.asarray(ws, dtype=np.float32),
            np.asarray(ds, dtype=np.int64),
        )
        return eng

    @classmethod
    def create_random(
        cls,
        n_total: int,
        avg_out_degree: int = 16,
        delay_max: int = 3,
        seed: int = 42,
        device: str = "cuda:0",
        build_coo_by_delay: bool = True,
    ) -> GpuSnnEngine:
        """Create a balanced E/I random sparse SNN at arbitrary scale (S/M/L/XL)."""
        n_in = max(16, int(n_total * 0.08))
        n_out = max(16, int(n_total * 0.02))
        rem = n_total - n_in - n_out
        n_e = int(rem * 0.8)
        n_i = rem - n_e
        eng = cls(
            n_total=n_total,
            n_in=n_in,
            n_e=n_e,
            n_i=n_i,
            n_out=n_out,
            delay_max=delay_max,
            max_deliveries=max(100_000, n_total * avg_out_degree * 8),
            device=device,
        )
        rng = np.random.default_rng(seed)
        n_edges = n_total * avg_out_degree
        # Vectorized random sparse graph generation (fast even for 1M / 16M edges!)
        src = np.repeat(np.arange(n_total, dtype=np.int64), avg_out_degree)
        dst = rng.integers(eng.e_start, n_total, size=n_edges, dtype=np.int64)
        # Avoid self-loops deterministically
        self_mask = dst == src
        if np.any(self_mask):
            dst[self_mask] = ((dst[self_mask] - eng.e_start + 1) % (n_total - eng.e_start)) + eng.e_start
        delay = rng.integers(1, delay_max + 1, size=n_edges, dtype=np.int64)
        is_inh = (src >= eng.i_start) & (src < eng.i_end)
        weight = np.where(is_inh, -0.35, 0.22).astype(np.float32)
        eng.thresholds.fill_(1.0)
        eng.thresholds[eng.i_start : eng.i_end].fill_(0.95)
        eng.load_edges_csr(src, dst, weight, delay, build_coo_by_delay=build_coo_by_delay)
        return eng

    @torch.no_grad()
    def _expand_sparse_events(
        self,
        spike_ids: torch.Tensor,
        ring: torch.Tensor,
        t: int,
    ) -> int:
        """Expand all active spike IDs via CSR into circular ring buffer. Returns deliveries."""
        if spike_ids.numel() == 0 or self.col_dst.numel() == 0:
            return 0
        degs = self.out_deg[spike_ids]
        total_out = int(degs.sum().item())
        if total_out == 0:
            return 0
        starts = self.row_ptr[spike_ids]
        # Vectorized CSR gather without Python loops over neurons!
        rep_starts = torch.repeat_interleave(starts, degs)
        cum_degs = torch.cumsum(degs, dim=0)
        group_offsets = torch.repeat_interleave(cum_degs - degs, degs)
        local_idx = torch.arange(total_out, device=self.device, dtype=torch.int64) - group_offsets
        e_idx = rep_starts + local_idx

        act = self.edge_active[e_idx]
        if not bool(act.all().item()):
            e_idx = e_idx[act]
        if e_idx.numel() == 0:
            return 0

        dsts = self.col_dst[e_idx]
        ws = self.edge_w[e_idx]
        slots = (t + self.edge_d[e_idx]) % self.ring_len
        flat_idx = slots * self.n_total + dsts
        ring.view(-1).index_add_(0, flat_idx, ws)
        return int(e_idx.numel())

    @torch.no_grad()
    def run_single_trial_sparse(
        self,
        cue_channels: list[int],
        t_end: int = 16,
        min_output_spikes: int = 2,
        min_output_margin: int = 1,
        return_final_v: bool = False,
    ) -> GpuTrialResult:
        """Run one isolated sparse event-driven trial on GPU (matches CPU engine)."""
        sim_end = min(int(t_end), self.max_ticks)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        v = torch.full((self.n_total,), self.v_reset, dtype=torch.float32, device=self.device)
        ref_until = torch.full((self.n_total,), -1, dtype=torch.int64, device=self.device)
        ring = torch.zeros((self.ring_len, self.n_total), dtype=torch.float32, device=self.device)

        if cue_channels:
            ch_t = torch.tensor(
                [c for c in cue_channels if 0 <= c < self.n_in],
                dtype=torch.int64,
                device=self.device,
            )
            if ch_t.numel() > 0:
                ring[0].index_add_(0, ch_t, torch.full((ch_t.numel(),), self.input_current, device=self.device))

        spikes_by_tick: list[list[int]] = []
        e_counts_t = torch.zeros(self.n_e, dtype=torch.int64, device=self.device)
        out_counts_t = torch.zeros(self.n_out, dtype=torch.int64, device=self.device)
        e_total = 0
        i_total = 0
        out_total = 0
        deliveries = 0
        guard_hit = False
        guard_reason = ""
        nan_detected = False
        self_exc = False
        ticks_sim = 0

        is_in_mask = torch.arange(self.n_total, device=self.device) < self.n_in

        for t in range(sim_end + 1):
            ticks_sim = t + 1
            slot = t % self.ring_len
            cur_in = ring[slot].clone()
            ring[slot].zero_()

            # Input neurons fire if current >= 1.0
            in_fire = is_in_mask & (cur_in >= 1.0)

            # Non-input LIF update
            non_in = ~is_in_mask
            in_ref = non_in & (t <= ref_until)
            upd = non_in & (t > ref_until)
            if t > 0:
                v = torch.where(upd, v * self.beta + cur_in, v)
            else:
                v = torch.where(upd, v + cur_in, v)
            v = torch.where(in_ref, torch.full_like(v, self.v_reset), v)

            if not bool(torch.isfinite(v).all().item()):
                nan_detected = True
                guard_hit = True
                guard_reason = "nan_detected"
                spikes_by_tick.append([])
                break

            lif_fire = upd & (v >= self.thresholds)
            fire_mask = in_fire | lif_fire
            v = torch.where(lif_fire, torch.full_like(v, self.v_reset), v)
            ref_until = torch.where(lif_fire, torch.full_like(ref_until, t + self.refractory_ticks), ref_until)

            spike_ids = torch.nonzero(fire_mask, as_tuple=False).squeeze(-1)
            s_list = [int(x) for x in spike_ids.cpu().tolist()] if spike_ids.numel() > 0 else []
            spikes_by_tick.append(s_list)

            if spike_ids.numel() > 0:
                e_m = (spike_ids >= self.e_start) & (spike_ids < self.e_end)
                i_m = (spike_ids >= self.i_start) & (spike_ids < self.i_end)
                o_m = (spike_ids >= self.out_start) & (spike_ids < self.out_end)
                if bool(e_m.any().item()):
                    e_ids = spike_ids[e_m] - self.e_start
                    e_counts_t.index_add_(0, e_ids, torch.ones_like(e_ids))
                    e_total += int(e_ids.numel())
                if bool(i_m.any().item()):
                    i_total += int(i_m.sum().item())
                if bool(o_m.any().item()):
                    o_ids = spike_ids[o_m] - self.out_start
                    out_counts_t.index_add_(0, o_ids, torch.ones_like(o_ids))
                    out_total += int(o_ids.numel())

                d_added = self._expand_sparse_events(spike_ids, ring, t)
                deliveries += d_added
                if deliveries > self.max_deliveries:
                    guard_hit = True
                    guard_reason = "max_deliveries"
                    break

        if len(cue_channels) == 0 and any(len(s) > 0 for s in spikes_by_tick):
            self_exc = True

        out_counts = [int(x) for x in out_counts_t.cpu().tolist()]
        e_counts_cpu = e_counts_t.cpu().tolist()
        e_spike_counts = {
            self.e_start + idx: int(cnt) for idx, cnt in enumerate(e_counts_cpu) if cnt > 0
        }
        pred_out, margin, refused, reason = decode_output_counts(
            out_counts, min_output_spikes=min_output_spikes, min_output_margin=min_output_margin
        )
        final_v = v.cpu().numpy() if return_final_v else None
        return GpuTrialResult(
            spikes_by_tick=spikes_by_tick,
            output_counts=out_counts,
            e_spike_counts=e_spike_counts,
            e_spike_total=e_total,
            i_spike_total=i_total,
            out_spike_total=out_total,
            deliveries=deliveries,
            ticks_simulated=ticks_sim,
            predicted_out=pred_out,
            margin=margin,
            refused=refused,
            refusal_reason=reason,
            guard_hit=guard_hit,
            guard_reason=guard_reason,
            nan_detected=nan_detected,
            self_excitation_detected=self_exc,
            final_v=final_v,
            peak_vram_mib=peak_vram_mib(self.device),
        )

    @torch.no_grad()
    def run_batched_benchmark(
        self,
        batch_size: int,
        ticks: int = 16,
        active_per_sample: int = 16,
        mode: str = "sparse_event",
        seed: int = 123,
    ) -> dict[str, Any]:
        """Benchmark sparse_event vs dense_batched (COO mm) across batch sizes B=1,16,64."""
        rng = torch.Generator(device=self.device).manual_seed(seed)
        v = torch.zeros((batch_size, self.n_total), dtype=torch.float32, device=self.device)
        ref_until = torch.full((batch_size, self.n_total), -1, dtype=torch.int64, device=self.device)
        ring = torch.zeros((self.ring_len, batch_size, self.n_total), dtype=torch.float32, device=self.device)

        # Inject sparse input spikes at t=0
        in_cols = torch.randint(0, self.n_in, (batch_size, active_per_sample), generator=rng, device=self.device)
        row_idx = torch.arange(batch_size, device=self.device).unsqueeze(1).expand_as(in_cols)
        ring[0, row_idx, in_cols] = self.input_current

        total_spikes = 0
        total_deliveries = 0

        for t in range(ticks):
            slot = t % self.ring_len
            cur_in = ring[slot]
            in_fire = cur_in >= 1.0
            in_fire[:, self.n_in :] = False

            upd = t > ref_until
            upd[:, : self.n_in] = False
            v = torch.where(upd, v * self.beta + cur_in, v)
            lif_fire = upd & (v >= self.thresholds.unsqueeze(0))
            fire = in_fire | lif_fire
            v = torch.where(lif_fire, torch.zeros_like(v), v)
            ref_until = torch.where(lif_fire, torch.full_like(ref_until, t + self.refractory_ticks), ref_until)
            ring[slot].zero_()

            n_sp = int(fire.sum().item())
            total_spikes += n_sp
            if n_sp == 0:
                continue

            if mode == "sparse_event":
                # Flatten (b, nid) active spikes
                nz = torch.nonzero(fire, as_tuple=False)
                b_ids = nz[:, 0]
                s_ids = nz[:, 1]
                degs = self.out_deg[s_ids]
                t_out = int(degs.sum().item())
                if t_out == 0:
                    continue
                starts = self.row_ptr[s_ids]
                rep_starts = torch.repeat_interleave(starts, degs)
                rep_b = torch.repeat_interleave(b_ids, degs)
                cum_degs = torch.cumsum(degs, dim=0)
                offs = torch.repeat_interleave(cum_degs - degs, degs)
                e_idx = rep_starts + (torch.arange(t_out, device=self.device) - offs)
                dsts = self.col_dst[e_idx]
                ws = self.edge_w[e_idx]
                slots = (t + self.edge_d[e_idx]) % self.ring_len
                flat_idx = (slots * batch_size + rep_b) * self.n_total + dsts
                ring.view(-1).index_add_(0, flat_idx, ws)
                total_deliveries += t_out
            else:
                # Sparse COO matmul per delay bucket
                f_mat = fire.to(torch.float32).transpose(0, 1)  # [N, B]
                for dv, sp_mat in self._coo_by_delay.items():
                    dst_slot = (t + dv) % self.ring_len
                    out = torch.sparse.mm(sp_mat, f_mat).transpose(0, 1)  # [B, N]
                    ring[dst_slot].add_(out)
                    total_deliveries += n_sp * int(self.col_dst.numel() // max(1, self.n_total))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "total_spikes": total_spikes,
            "total_deliveries": total_deliveries,
            "peak_vram_mib": round(peak_vram_mib(self.device), 2),
        }
