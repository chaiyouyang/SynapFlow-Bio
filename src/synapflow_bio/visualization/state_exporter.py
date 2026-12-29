"""Compact state exporter for the real-data Chinese WebUI."""

from __future__ import annotations

from typing import Any

import numpy as np

from synapflow_bio.memory.manager import BioNetwork
from synapflow_bio.visualization.telemetry import collect_system_telemetry


def export_webui_state(
    net: BioNetwork,
    metrics: dict[str, Any],
    last_trace: dict[str, Any] | None = None,
    last_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lay = net.layout
    e_th = net.thresholds[lay.e_start : lay.e_end]
    hist_counts, hist_edges = np.histogram(e_th, bins=12, range=(net.cfg.theta_min, net.cfg.theta_max))

    return {
        "paused": net.paused,
        "current_version_id": net.current_version_id,
        "step_count": net.step_count,
        "populations": {
            "n_in": lay.n_in,
            "n_e": lay.n_e,
            "n_i": lay.n_i,
            "n_out": lay.n_out,
            "n_total": lay.n_total,
            "ranges": {
                "in": [lay.in_start, lay.in_end],
                "e": [lay.e_start, lay.e_end],
                "i": [lay.i_start, lay.i_end],
                "out": [lay.out_start, lay.out_end],
            },
        },
        "synapses": net.graph.stats(),
        "grown_edges": net.graph.export_grown_edges_summary(),
        "mature_fingerprint": net.graph.mature_fingerprint(),
        "thresholds": {
            "e_min": round(float(np.min(e_th)), 4),
            "e_mean": round(float(np.mean(e_th)), 4),
            "e_max": round(float(np.max(e_th)), 4),
            "e_std": round(float(np.std(e_th)), 4),
            "hist_counts": [int(c) for c in hist_counts],
            "hist_edges": [round(float(x), 3) for x in hist_edges],
        },
        "labels": [
            {"out_id": i, "label": net.label_registry.id_to_label[i]}
            for i in range(len(net.label_registry.id_to_label))
        ],
        "metrics": metrics,
        "telemetry": collect_system_telemetry(
            net.total_deliveries_lifetime,
            net.total_cpu_seconds_lifetime,
            max_rss_mib=net.cfg.max_rss_mib,
        ),
        "version_history": list(reversed(net.version_history[-30:])),
        "reserved_bio2": {
            "neurogenesis": net.neurogenesis.status_dict(),
            "sleep": {"enabled": False, "stage": "Bio-2+ 预留（Bio-1 未启用）"},
            "energy_metabolism": {"enabled": False, "stage": "仅统计事件投递数/CPU/RSS，无物理焦耳"},
        },
        "last_trace": last_trace,
        "last_event": last_event,
        "config": {
            "t_pred": net.cfg.t_pred,
            "t_fb": net.cfg.t_fb,
            "beta": net.cfg.beta,
            "trace_decay": net.cfg.trace_decay,
            "candidate_neighborhood_size": net.cfg.candidate_neighborhood_size,
            "max_candidates_per_feedback": net.cfg.max_candidates_per_feedback,
            "min_output_spikes": net.cfg.min_output_spikes,
            "min_output_margin": net.cfg.min_output_margin,
            "max_ticks": net.cfg.max_ticks,
            "max_deliveries": net.cfg.max_deliveries,
            "enable_homeostasis": net.cfg.enable_homeostasis,
            "enable_recurrence": net.cfg.enable_recurrence,
        },
    }
