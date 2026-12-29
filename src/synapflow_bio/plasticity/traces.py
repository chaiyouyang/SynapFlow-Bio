"""Causal presynaptic activity traces for local temporal learning."""

from __future__ import annotations

from synapflow_bio.neurons.lif import build_beta_power_table


class ActivityTraces:
    """Computes decaying presynaptic eligibility traces at feedback tick t_fb."""

    def __init__(self, trace_decay: float, max_ticks: int) -> None:
        self.trace_decay = float(trace_decay)
        self.decay_table = build_beta_power_table(self.trace_decay, max_ticks + 4)

    def compute_traces_at_fb(
        self,
        e_spike_ticks: dict[int, list[int]],
        t_fb: int,
    ) -> dict[int, float]:
        """Causal trace x_j(t_fb) = sum_{t_s < t_fb} trace_decay^(t_fb - t_s)."""
        traces: dict[int, float] = {}
        for nid, ticks in e_spike_ticks.items():
            val = 0.0
            for t_s in ticks:
                if t_s < t_fb:
                    dt = t_fb - t_s
                    if dt < len(self.decay_table):
                        val += self.decay_table[dt]
                    else:
                        val += self.trace_decay ** dt
            if val > 0.0:
                traces[nid] = val
        return traces
