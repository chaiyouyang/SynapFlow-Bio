"""Dual-GPU telemetry, VRAM guardrails, and safe device helpers."""

from __future__ import annotations

import subprocess
from typing import Any

import torch

GPU0_VRAM_LIMIT_MIB = 18 * 1024  # RTX 3090 Ti 24 GiB -> 18 GiB guardrail
GPU1_VRAM_LIMIT_MIB = 8 * 1024   # RTX 3080 Ti 12 GiB -> 8 GiB guardrail
MAX_SAFE_TEMP_C = 85


def query_gpu_stats() -> list[dict[str, Any]]:
    """Query live GPU util, memory, and temperature via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        )
    except Exception:
        return []

    stats: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        idx = int(parts[0])
        try:
            power_w = float(parts[7])
        except ValueError:
            power_w = 0.0
        stats.append(
            {
                "index": idx,
                "name": parts[1],
                "util_pct": int(float(parts[2])),
                "mem_used_mib": int(float(parts[3])),
                "mem_free_mib": int(float(parts[4])),
                "mem_total_mib": int(float(parts[5])),
                "temp_c": int(float(parts[6])),
                "power_w": round(power_w, 1),
                "budget_mib": GPU0_VRAM_LIMIT_MIB if idx == 0 else GPU1_VRAM_LIMIT_MIB,
            }
        )
    return stats


def check_vram_and_temp_budget(device_index: int = 0) -> tuple[bool, str]:
    """Return (ok, reason) checking VRAM cap and thermal safety."""
    if not torch.cuda.is_available():
        return False, "cuda_unavailable"
    stats = query_gpu_stats()
    for g in stats:
        if g["index"] == device_index:
            limit = GPU0_VRAM_LIMIT_MIB if device_index == 0 else GPU1_VRAM_LIMIT_MIB
            if g["mem_used_mib"] > limit:
                return False, f"vram_exceeded:{g['mem_used_mib']}MiB>{limit}MiB"
            if g["temp_c"] >= MAX_SAFE_TEMP_C:
                return False, f"temp_exceeded:{g['temp_c']}C>={MAX_SAFE_TEMP_C}C"
            return True, "ok"
    return True, "nvidia_smi_unavailable"


def allocated_vram_mib(device: torch.device | str) -> float:
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0.0
    return torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)


def peak_vram_mib(device: torch.device | str) -> float:
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
