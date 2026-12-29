"""Single-thread CPU and memory resource guardrails."""

from __future__ import annotations

import os
import psutil


def enforce_single_thread_env() -> None:
    """Force BLAS/OpenMP single-threaded execution for deterministic CPU budget."""
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"


def current_rss_mib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def check_rss_budget(max_rss_mib: float) -> tuple[bool, float]:
    rss = current_rss_mib()
    return rss <= max_rss_mib, rss
