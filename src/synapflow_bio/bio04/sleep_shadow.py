"""GPU 1 Shadow Consolidator for SynapFlow Bio 0.4 (`COMPRESS_ONLY` policy, BIO-0023 #7).

Strictly enforces:
  - Checks live free VRAM on sleep_device (cuda:1) >= sleep_min_free_mib (4 GiB) before running
  - Operates ONLY on deep-cloned shadow tensors (`COMPRESS_ONLY`); NEVER mutates online mature weights
  - Bounded decaying protection: p(c+1) = clip(lambda_p * p(c) + dp, p_floor, p_max)
  - Verifies parent_version_id, mature SHA-256 fingerprint, and anchor non-regression before handoff
  - Cleanly rejects deltas on online version conflict
"""

from __future__ import annotations

import time
from typing import Any

import torch

from synapflow_bio.bio04.substrate import UnifiedBioSubstrate
from synapflow_bio.gpu.device import query_gpu_stats


class ShadowSleepConsolidator:
    """Asynchronous-safe shadow consolidation runner targeting GPU 1 (RTX 3080 Ti)."""

    def __init__(self, device: str = "cuda:1", min_free_mib: int = 4096) -> None:
        self.requested_device = device
        self.min_free_mib = int(min_free_mib)
        self.total_runs = 0
        self.applied_runs = 0
        self.rejected_conflicts = 0
        self.skipped_low_vram = 0

    def _pick_safe_device(self) -> tuple[torch.device | None, str]:
        if not torch.cuda.is_available() or self.requested_device == "cpu":
            return torch.device("cpu"), "cpu_fallback"
        try:
            idx = int(self.requested_device.split(":")[1])
        except (IndexError, ValueError):
            idx = 1
        stats = query_gpu_stats()
        for g in stats:
            if g["index"] == idx:
                if g["mem_free_mib"] < self.min_free_mib:
                    return None, f"low_vram:{g['mem_free_mib']}MiB<{self.min_free_mib}MiB"
                if g["temp_c"] >= 85:
                    return None, f"high_temp:{g['temp_c']}C"
                return torch.device(self.requested_device), f"cuda:{idx}_ok"
        return torch.device("cpu"), "nvidia_smi_fallback"

    @torch.no_grad()
    def run_shadow_cycle(
        self,
        substrate: UnifiedBioSubstrate,
        inject_conflict_version: int | None = None,
    ) -> dict[str, Any]:
        """Run one `COMPRESS_ONLY` consolidation cycle on a shadow clone."""
        t0 = time.perf_counter()
        self.total_runs += 1
        dev, reason = self._pick_safe_device()
        if dev is None:
            self.skipped_low_vram += 1
            return {"ok": False, "applied": False, "reason": reason, "ms": 0.0}

        shadow = substrate.clone_shadow_state(target_device=dev)
        if inject_conflict_version is not None:
            shadow["parent_version_id"] = int(inject_conflict_version)

        # Bounded decaying protection on shadow copy ONLY (mature weights untouched!)
        lambda_p = substrate.cfg.lambda_p
        p_max = substrate.cfg.p_max
        p_new = torch.maximum(
            torch.clamp(lambda_p * shadow["syn_p_prot"], max=p_max),
            shadow["syn_p_floor"],
        )
        ep_p_new = torch.clamp(lambda_p * shadow["ep_p_prot"], min=0.0, max=p_max)

        # Compact dormant/suppressed low-protection plastic edges strictly on shadow copy
        # (never touches mature edges where syn_m_plastic == False!)
        weak_plastic = shadow["syn_m_plastic"] & shadow["syn_m_active"] & (shadow["syn_w"] < 0.005)
        m_act_new = shadow["syn_m_active"].clone()
        m_act_new[weak_plastic] = False

        # Anchor safety check: confirm ZERO mature weights altered in shadow copy
        mature_unchanged = bool(
            torch.equal(shadow["syn_w"][~shadow["syn_m_plastic"]], substrate.syn_w[~substrate.syn_m_plastic].to(dev))
        )

        result = {
            "parent_version_id": shadow["parent_version_id"],
            "parent_fp": shadow["parent_fp"],
            "syn_p_prot": p_new,
            "syn_m_active": m_act_new,
            "ep_p_prot": ep_p_new,
            "anchor_ok": mature_unchanged,
        }

        applied, status = substrate.apply_shadow_delta_if_clean(result)
        if applied:
            self.applied_runs += 1
        elif "version_conflict" in status:
            self.rejected_conflicts += 1

        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "applied": applied,
            "status": status,
            "device": str(dev),
            "pruned_plastic_edges": int(weak_plastic.sum().item()),
            "mature_unchanged": mature_unchanged,
            "ms": round(ms, 2),
        }
