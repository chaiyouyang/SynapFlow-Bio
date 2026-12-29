"""Synchronous tick-by-tick discrete LIF reference engine (ground-truth verifier)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from synapflow_bio.core.config import BioConfig
from synapflow_bio.core.types import TrialTrace
from synapflow_bio.encoding.decoder import decode_output_counts
from synapflow_bio.neurons.lif import is_finite_number
from synapflow_bio.neurons.populations import PopulationLayout
from synapflow_bio.plasticity.traces import ActivityTraces
from synapflow_bio.synapses.graph import SynapseGraph


def run_sync_reference(
    cfg: BioConfig,
    layout: PopulationLayout,
    graph: SynapseGraph,
    thresholds: np.ndarray,
    cue_channels: list[int],
    trace_helper: ActivityTraces,
    t_end: int | None = None,
    record_v: bool = False,
) -> tuple[TrialTrace, np.ndarray]:
    """Simple dense tick-by-tick reference simulation for equivalence checking.

    Returns (TrialTrace, final_membrane_potentials).
    """
    sim_end = cfg.t_pred if t_end is None else min(t_end, cfg.max_ticks)
    n = layout.n_total
    v = np.full(n, cfg.v_reset, dtype=np.float64)
    refractory_until = np.full(n, -1, dtype=np.int64)

    max_buf = sim_end + cfg.delay_max + 2
    inbox: list[list[float]] = [[0.0] * n for _ in range(max_buf)]
    group_out_deliv: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    # Inject cue input spikes at t=0
    for ch in cue_channels:
        if 0 <= ch < layout.n_in:
            inbox[0][ch] += cfg.input_current

    spikes_by_tick: list[list[int]] = []
    output_counts = [0] * layout.n_out
    e_spike_counts: dict[int, int] = defaultdict(int)
    e_spike_ticks: dict[int, list[int]] = defaultdict(list)
    e_last_spike_tick: dict[int, int] = {}
    i_spike_total = 0
    e_spike_total = 0
    out_spike_total = 0
    deliveries = 0
    guard_hit = False
    guard_reason = ""
    nan_detected = False
    self_excitation = False

    v_history: dict[int, list[float]] = {nid: [] for nid in range(n)} if record_v else {}

    ticks_simulated = 0
    for t in range(sim_end + 1):
        ticks_simulated = t + 1
        cur_in = inbox[t]
        tick_spikes: list[int] = []

        # Step 1: update all neurons synchronously for tick t
        for nid in range(n):
            if layout.is_input(nid):
                # Input neurons fire directly when stimulated at t=0
                if cur_in[nid] >= 1.0:
                    tick_spikes.append(nid)
                continue

            if t <= refractory_until[nid]:
                v[nid] = cfg.v_reset
                if record_v:
                    v_history[nid].append(float(v[nid]))
                continue

            if t > 0:
                v[nid] = v[nid] * cfg.beta
            v[nid] = v[nid] + cur_in[nid]

            if not is_finite_number(float(v[nid])):
                nan_detected = True
                guard_hit = True
                guard_reason = "nan_detected"
                break

            if v[nid] >= float(thresholds[nid]):
                tick_spikes.append(nid)
                v[nid] = cfg.v_reset
                refractory_until[nid] = t + cfg.refractory_ticks

            if record_v:
                v_history[nid].append(float(v[nid]))

        if guard_hit:
            spikes_by_tick.append(tick_spikes)
            break

        # Step 2: record population counters & schedule delayed outgoing deliveries
        for nid in tick_spikes:
            if layout.is_e(nid):
                e_spike_total += 1
                e_spike_counts[nid] += 1
                e_spike_ticks[nid].append(t)
                e_last_spike_tick[nid] = t
            elif layout.is_i(nid):
                i_spike_total += 1
            elif layout.is_out(nid):
                out_spike_total += 1
                output_counts[layout.global_to_out_id(nid)] += 1

            # Fixed edges
            for edge in graph.outgoing_fixed[nid]:
                deliveries += 1
                if deliveries > cfg.max_deliveries:
                    guard_hit = True
                    guard_reason = "max_deliveries"
                    break
                dst_t = t + edge.delay
                if dst_t < max_buf:
                    inbox[dst_t][edge.dst] += edge.weight
            if guard_hit:
                break

            # Active mature grown edges
            for edge in graph.outgoing_mature.get(nid, ()):
                if not graph.active_group_mask.get(edge.group_id, False):
                    continue
                deliveries += 1
                if deliveries > cfg.max_deliveries:
                    guard_hit = True
                    guard_reason = "max_deliveries"
                    break
                dst_t = t + edge.delay
                if dst_t < max_buf:
                    inbox[dst_t][edge.dst] += edge.weight
                    if dst_t <= sim_end and layout.is_out(edge.dst):
                        out_idx = layout.global_to_out_id(edge.dst)
                        group_out_deliv[edge.group_id][out_idx] += edge.weight
            if guard_hit:
                break

        spikes_by_tick.append(tick_spikes)
        if guard_hit:
            break

    # Self-excitation check on extended run with zero external input
    if t_end is not None and t_end >= cfg.max_ticks and len(cue_channels) == 0:
        if any(len(s) > 0 for s in spikes_by_tick):
            self_excitation = True

    e_traces_at_fb = trace_helper.compute_traces_at_fb(e_spike_ticks, cfg.t_fb)
    pred_out, margin, refused, reason = decode_output_counts(
        output_counts,
        min_output_spikes=cfg.min_output_spikes,
        min_output_margin=cfg.min_output_margin,
    )

    trace = TrialTrace(
        cue_channels=list(cue_channels),
        t_end=sim_end,
        ticks_simulated=ticks_simulated,
        deliveries=deliveries,
        spikes_by_tick=spikes_by_tick,
        output_counts=output_counts,
        e_spike_counts=dict(e_spike_counts),
        e_last_spike_tick=e_last_spike_tick,
        e_traces_at_fb=e_traces_at_fb,
        i_spike_total=i_spike_total,
        e_spike_total=e_spike_total,
        out_spike_total=out_spike_total,
        group_output_deliveries={gid: dict(m) for gid, m in group_out_deliv.items()},
        v_history=v_history,
        predicted_out=pred_out,
        margin=margin,
        refused=refused,
        refusal_reason=reason,
        guard_hit=guard_hit,
        guard_reason=guard_reason,
        self_excitation_detected=self_excitation,
        nan_detected=nan_detected,
        engine="sync_reference",
    )
    return trace, v
