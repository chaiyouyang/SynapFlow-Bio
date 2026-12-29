"""Exact discrete LIF dynamics helpers shared by sync and event engines."""

from __future__ import annotations

import math


def build_beta_power_table(beta: float, max_dt: int) -> list[float]:
    """Iterative power table so V * beta_pow[dt] matches tick-by-tick V *= beta bit-for-bit."""
    table = [1.0] * (max_dt + 1)
    for dt in range(1, max_dt + 1):
        table[dt] = table[dt - 1] * beta
    return table


def is_finite_number(val: float) -> bool:
    return math.isfinite(val)
