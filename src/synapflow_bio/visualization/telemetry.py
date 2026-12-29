"""Live CPU, RAM, thread, and throughput telemetry for BioNetwork."""

from __future__ import annotations

import os
import threading
from typing import Any

import psutil


def collect_system_telemetry(
    total_deliveries: int,
    total_cpu_seconds: float,
    max_rss_mib: int = 1024,
) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    rss_mib = proc.memory_info().rss / (1024.0 * 1024.0)
    cpu_pct = proc.cpu_percent(interval=None)
    throughput = (
        total_deliveries / total_cpu_seconds if total_cpu_seconds > 1e-9 else 0.0
    )
    return {
        "rss_mib": round(rss_mib, 2),
        "max_rss_mib": max_rss_mib,
        "rss_usage_pct": round(100.0 * rss_mib / max(1, max_rss_mib), 2),
        "cpu_pct": round(cpu_pct, 2),
        "threads": threading.active_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "gpu_used": False,
        "total_deliveries_lifetime": total_deliveries,
        "total_cpu_ms_lifetime": round(total_cpu_seconds * 1000.0, 2),
        "deliveries_per_sec": round(throughput, 1),
    }
