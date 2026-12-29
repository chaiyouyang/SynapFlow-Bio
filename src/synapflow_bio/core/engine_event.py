"""Sparse event-driven discrete LIF simulation engine."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from synapflow_bio.core.config import BioConfig
from synapflow_bio.core.types import TrialTrace
from synapflow_bio.encoding.decoder import decode_output_counts
from synapflow_bio.neurons.lif import build_beta_power_table, is_finite_number
from synapflow_bio.neurons.populations import PopulationLayout
from synapflow_bio.plasticity.traces import ActivityTraces
from synapflow_bio.synapses.graph import SynapseGraph


class EventDrivenEngine:
    """Sparse event-driven LIF engine matching SyncReferenceEngine bit-for-bit on spikes."""

    def __init__(self, cfg: BioConfig, layout: PopulationLayout) -> None:
        self.cfg = cfg
        self.layout = layout
        self.beta_pow = build_beta_power_table(cfg.beta, cfg.max_ticks + cfg.delay_max + 4)

    def run_trial(
        self,
        graph: SynapseGraph,
        thresholds: np.ndarray,
        cue_channels: list[int],
        trace_helper: ActivityTraces,
        t_end: int | None = None,
        record_v_limit: int = 0,
        final_v_out: list[float] | None = None,
    ) -> TrialTrace:
        """Run one isolated closed-book trial starting from clean short-term state."""
        cfg = self.cfg
        lay = self.layout
        sim_end = cfg.t_pred if t_end is None else min(t_end, cfg.max_ticks)
        n = lay.n_total

        # Sparse per-neuron state (only touched when events arrive)
        v = [cfg.v_reset] * n
        last_update = [0] * n
        refractory_until = [-1] * n

        # Sparse event buckets indexed by tick t
        max_buf = sim_end + cfg.delay_max + 2
        buckets: list[dict[int, float]] = [{} for _ in range(max_buf)]
        group_out_deliv: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))

        # Inject cue spikes at t=0
        for ch in cue_channels:
            if 0 <= ch < lay.n_in:
                buckets[0][ch] = buckets[0].get(ch, 0.0) + cfg.input_current

        spikes_by_tick: list[list[int]] = []
        output_counts = [0] * lay.n_out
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

        # Optional sampled V(t) history for WebUI playback (reconstructed lazily after trial)
        v_snapshots_by_tick: list[dict[int, float]] | None = [] if record_v_limit > 0 else None
        ticks_simulated = 0

        for t in range(sim_end + 1):
            ticks_simulated = t + 1
            cur_bucket = buckets[t]
            tick_spikes: list[int] = []

            if cur_bucket:
                # Sort arriving neuron IDs for deterministic traversal & spike list order
                for nid in sorted(cur_bucket.keys()):
                    current_in = cur_bucket[nid]
                    if lay.is_input(nid):
                        if current_in >= 1.0:
                            tick_spikes.append(nid)
                        continue

                    if t <= refractory_until[nid]:
                        v[nid] = cfg.v_reset
                        last_update[nid] = t
                        continue

                    dt = t - last_update[nid]
                    val = v[nid] * self.beta_pow[dt] + current_in
                    last_update[nid] = t

                    if not is_finite_number(val):
                        nan_detected = True
                        guard_hit = True
                        guard_reason = "nan_detected"
                        break

                    if val >= float(thresholds[nid]):
                        tick_spikes.append(nid)
                        v[nid] = cfg.v_reset
                        refractory_until[nid] = t + cfg.refractory_ticks
                    else:
                        v[nid] = val

            if guard_hit:
                spikes_by_tick.append(tick_spikes)
                break

            # Schedule outgoing deliveries for spikes fired at tick t
            for nid in tick_spikes:
                if lay.is_e(nid):
                    e_spike_total += 1
                    e_spike_counts[nid] += 1
                    e_spike_ticks[nid].append(t)
                    e_last_spike_tick[nid] = t
                elif lay.is_i(nid):
                    i_spike_total += 1
                elif lay.is_out(nid):
                    out_spike_total += 1
                    output_counts[lay.global_to_out_id(nid)] += 1

                for edge in graph.outgoing_fixed[nid]:
                    deliveries += 1
                    if deliveries > cfg.max_deliveries:
                        guard_hit = True
                        guard_reason = "max_deliveries"
                        break
                    dst_t = t + edge.delay
                    if dst_t < max_buf:
                        b = buckets[dst_t]
                        b[edge.dst] = b.get(edge.dst, 0.0) + edge.weight
                if guard_hit:
                    break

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
                        b = buckets[dst_t]
                        b[edge.dst] = b.get(edge.dst, 0.0) + edge.weight
                        if dst_t <= sim_end and lay.is_out(edge.dst):
                            out_idx = lay.global_to_out_id(edge.dst)
                            group_out_deliv[edge.group_id][out_idx] += edge.weight
                if guard_hit:
                    break

            spikes_by_tick.append(tick_spikes)
            if v_snapshots_by_tick is not None:
                # Capture only updated neurons at this tick; unvisited neurons decay lazily
                snap: dict[int, float] = {}
                if cur_bucket:
                    for nid in cur_bucket:
                        if not lay.is_input(nid):
                            snap[nid] = v[nid]
                v_snapshots_by_tick.append(snap)

            if guard_hit:
                break

        # Detect runaway self-excitation if trial ran near hard cap and still firing
        if len(cue_channels) == 0 and any(len(s) > 0 for s in spikes_by_tick):
            self_excitation = True
        elif t_end is not None and t_end >= cfg.max_ticks and len(spikes_by_tick) >= cfg.max_ticks:
            tail = spikes_by_tick[-8:]
            if all(len(s) > 0 for s in tail):
                self_excitation = True

        # Reconstruct exact final potentials if requested by equivalence test
        if final_v_out is not None:
            final_v_out.clear()
            for nid in range(n):
                if lay.is_input(nid) or sim_end <= refractory_until[nid]:
                    final_v_out.append(cfg.v_reset)
                else:
                    dt = sim_end - last_update[nid]
                    final_v_out.append(v[nid] * self.beta_pow[dt])

        # Build compact V(t) history for WebUI top active E/I/OUT neurons
        v_history: dict[int, list[float]] = {}
        if v_snapshots_by_tick is not None and record_v_limit > 0:
            # Select top active E + top active I + top active OUT neurons
            top_e = sorted(e_spike_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
            top_o = sorted(
                ((lay.out_id_to_global(i), c) for i, c in enumerate(output_counts) if c > 0),
                key=lambda kv: (-kv[1], kv[0]),
            )[:4]
            chosen: list[int] = [nid for nid, _ in top_e] + [nid for nid, _ in top_o]
            # Add a couple of active I neurons if present
            i_active = sorted(
                {nid for s in spikes_by_tick for nid in s if lay.is_i(nid)}
            )[:2]
            chosen.extend(i_active)
            # Deduplicate preserving order
            seen: set[int] = set()
            tracked = []
            for nid in chosen:
                if nid not in seen and len(tracked) < record_v_limit:
                    seen.add(nid)
                    tracked.append(nid)

            if tracked:
                for nid in tracked:
                    series: list[float] = []
                    cur_v = cfg.v_reset
                    cur_ref = -1
                    cur_last = 0
                    for t_idx, s_tick in enumerate(spikes_by_tick):
                        if nid in s_tick:
                            # Show pre-spike peak or threshold level visually marked cleanly
                            series.append(float(thresholds[nid]))
                            cur_v = cfg.v_reset
                            cur_ref = t_idx + cfg.refractory_ticks
                            cur_last = t_idx
                        elif t_idx <= cur_ref:
                            series.append(cfg.v_reset)
                            cur_v = cfg.v_reset
                            cur_last = t_idx
                        elif nid in v_snapshots_by_tick[t_idx]:
                            cur_v = v_snapshots_by_tick[t_idx][nid]
                            cur_last = t_idx
                            series.append(cur_v)
                        else:
                            dt = t_idx - cur_last
                            series.append(cur_v * self.beta_pow[dt])
                    v_history[nid] = series

        e_traces_at_fb = trace_helper.compute_traces_at_fb(e_spike_ticks, cfg.t_fb)
        pred_out, margin, refused, reason = decode_output_counts(
            output_counts,
            min_output_spikes=cfg.min_output_spikes,
            min_output_margin=cfg.min_output_margin,
        )

        return TrialTrace(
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
            engine="event_driven",
        )
