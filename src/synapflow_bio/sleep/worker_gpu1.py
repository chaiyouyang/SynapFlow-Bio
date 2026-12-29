"""Stage F: Independent GPU 1 (RTX 3080 Ti) async sleep & consolidation worker.

Design principles (per Bio-0.2 Section 7.1):
  - Runs in its own isolated subprocess on `cuda:1` (<= 8 GiB VRAM guardrail).
  - Loads read-only parent snapshot written by GPU 0 (`RTX 3090 Ti`).
  - Performs bounded replay (`is_replay=True`, NEVER counts as independent evidence!),
    conflict detection, dormant-mask pruning proposal, and old-knowledge regression check.
  - Emits a compact versioned delta proposal containing `parent_version_id`.
  - GPU 0 rejects any stale proposal whose `parent_version_id != current_version_id`,
    and triggers auto-rollback on regression!
  - Gracefully falls back when GPU 1 is unavailable.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from synapflow_bio.gpu.associative_gpu import GpuAssociativeMemory
from synapflow_bio.gpu.device import check_vram_and_temp_budget, peak_vram_mib


def run_sleep_consolidation_on_device(
    snapshot_path: str,
    codebook_cues: list[list[int]],
    codebook_targets: list[list[int]],
    parent_version_id: str,
    device: str = "cuda:1",
    max_replay_items: int = 32,
) -> dict[str, Any]:
    """Execute one bounded async sleep consolidation cycle on GPU 1 (or fallback CPU)."""
    t0 = time.perf_counter()
    use_dev = device
    fallback_used = False
    if device.startswith("cuda"):
        dev_idx = int(device.split(":")[1]) if ":" in device else 0
        if not torch.cuda.is_available() or dev_idx >= torch.cuda.device_count():
            use_dev = "cpu"
            fallback_used = True
        else:
            ok, reason = check_vram_and_temp_budget(dev_idx)
            if not ok:
                return {
                    "ok": False,
                    "reason": f"gpu1_guardrail:{reason}",
                    "parent_version_id": parent_version_id,
                    "fallback_used": True,
                }

    mem = GpuAssociativeMemory.load_snapshot(snapshot_path, device=use_dev)
    if use_dev.startswith("cuda"):
        dev_idx = int(use_dev.split(":")[1]) if ":" in use_dev else 0
        torch.cuda.reset_peak_memory_stats(dev_idx)
    base_fp = mem.mature_fingerprint()

    # Build unit-normalized target codebook tensor
    n_items = min(len(codebook_cues), max_replay_items)
    if n_items == 0:
        return {
            "ok": True,
            "parent_version_id": parent_version_id,
            "device": use_dev,
            "fallback_used": fallback_used,
            "base_retention": 1.0,
            "proposed_dormant_groups": [],
            "conflicts_detected": 0,
            "mature_fingerprint": base_fp,
            "peak_vram_mib": round(peak_vram_mib(use_dev), 2),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    cb = torch.zeros((len(codebook_targets), mem.n_out), dtype=torch.float32, device=mem.device)
    for i, bits in enumerate(codebook_targets):
        if bits:
            cb[i, bits] = 1.0 / (len(bits) ** 0.5)

    def eval_retention() -> tuple[int, int]:
        hits = 0
        conflicts = 0
        for i in range(n_items):
            pred, score, margin = mem.predict_best_match(codebook_cues[i], cb, min_score=0.25, min_margin=0.02)
            if pred == i:
                hits += 1
            elif pred is not None:
                conflicts += 1
        return hits, conflicts

    base_hits, conflicts = eval_retention()
    base_ret = base_hits / max(1, n_items)

    # Shielding ablation check: test up to 4 active groups to see if any are redundant/harmful
    proposed_dormant: list[int] = []
    tested_groups = 0
    for gid in range(len(mem.group_active)):
        if not mem.group_active[gid]:
            continue
        if tested_groups >= 4:
            break
        tested_groups += 1
        mem.group_active[gid] = False
        mem._dirty = True
        alt_hits, _ = eval_retention()
        mem.group_active[gid] = True
        mem._dirty = True
        if alt_hits > base_hits:
            proposed_dormant.append(gid)

    # Confirm mature weights were NEVER modified during sleep
    post_fp = mem.mature_fingerprint()
    assert post_fp == base_fp, "Sleep worker violated mature weight immutability!"

    return {
        "ok": True,
        "parent_version_id": parent_version_id,
        "device": use_dev,
        "fallback_used": fallback_used,
        "replay_items": n_items,
        "is_replay": True,
        "base_hits": base_hits,
        "base_retention": round(base_ret, 4),
        "conflicts_detected": conflicts,
        "proposed_dormant_groups": proposed_dormant,
        "mature_fingerprint": post_fp,
        "fingerprint_ok": post_fp == base_fp,
        "peak_vram_mib": round(peak_vram_mib(use_dev), 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def apply_sleep_delta(
    primary_mem: GpuAssociativeMemory,
    current_version_id: str,
    proposal: dict[str, Any],
    verify_retention_fn=None,
) -> dict[str, Any]:
    """Validate parent_version_id match on GPU 0 and apply proposal atomically with rollback."""
    if not proposal.get("ok"):
        return {"applied": False, "reason": proposal.get("reason", "proposal_failed")}
    if proposal.get("parent_version_id") != current_version_id:
        return {
            "applied": False,
            "reason": "stale_parent_version_conflict",
            "expected": current_version_id,
            "got": proposal.get("parent_version_id"),
        }

    dormant_list = proposal.get("proposed_dormant_groups", [])
    if not dormant_list:
        return {"applied": True, "deactivated": [], "rolled_back": False, "reason": "no_changes_needed"}

    saved_mask = list(primary_mem.group_active)
    before_ret = float(verify_retention_fn()) if verify_retention_fn else 1.0
    for gid in dormant_list:
        if 0 <= gid < len(primary_mem.group_active):
            primary_mem.deactivate_group(gid)
    after_ret = float(verify_retention_fn()) if verify_retention_fn else 1.0

    # Auto-rollback if regression detected on primary GPU 0!
    if after_ret + 1e-6 < before_ret:
        primary_mem.group_active = saved_mask
        primary_mem._dirty = True
        return {
            "applied": False,
            "rolled_back": True,
            "reason": f"regression_detected:{before_ret:.3f}->{after_ret:.3f}",
        }

    return {
        "applied": True,
        "deactivated": list(dormant_list),
        "rolled_back": False,
        "before_retention": round(before_ret, 4),
        "after_retention": round(after_ret, 4),
    }


def spawn_sleep_subprocess(
    python_exe: str,
    snapshot_path: str,
    payload_path: str,
    out_path: str,
    device: str = "cuda:1",
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Launch isolated GPU 1 sleep worker subprocess and return JSON result."""
    code = (
        "import json, sys; "
        "from synapflow_bio.sleep.worker_gpu1 import run_sleep_consolidation_on_device; "
        "p = json.load(open(sys.argv[2], encoding='utf-8')); "
        "res = run_sleep_consolidation_on_device(sys.argv[1], p['cues'], p['targets'], p['parent_version_id'], device=sys.argv[4]); "
        "json.dump(res, open(sys.argv[3], 'w', encoding='utf-8'), ensure_ascii=False, indent=2)"
    )
    proc = subprocess.run(
        [python_exe, "-c", code, snapshot_path, payload_path, out_path, device],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        return {"ok": False, "reason": f"subprocess_error:{proc.stderr.strip()[:300]}"}
    return json.loads(Path(out_path).read_text(encoding="utf-8"))
