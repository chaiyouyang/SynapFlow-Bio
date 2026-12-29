"""Clock 4 (`Consolidation Cycle`): GPU 1 (RTX 3080 Ti) async Bio 0.3 consolidator."""

from __future__ import annotations

import time
from typing import Any

import torch

from synapflow_bio.bio03.kernel_gpu import Bio03Kernel
from synapflow_bio.gpu.device import check_vram_and_temp_budget, peak_vram_mib


@torch.no_grad()
def run_bio03_consolidation_cycle(
    kernel: Bio03Kernel,
    verify_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    device: str = "cuda:1",
) -> dict[str, Any]:
    """Run one bounded Consolidation Cycle on GPU 1 (or fallback CPU).

    Performs:
      1. `EPISODIC -> CANDIDATE` recurring independent-context distillation;
      2. Cross-context verification hits (strictly tagged `SLEEP_REPLAY`, ZERO slow-state writes!);
      3. `CANDIDATE -> MATURE_FROZEN` promotion with SHA-256 fingerprint verification;
      4. P0-5 bounded decaying protection `p(c+1) = clip(lambda_p * p(c), p_floor, p_max)`
         & safe reclamation.
    """
    t0 = time.perf_counter()
    use_dev = device
    fallback = False
    if device.startswith("cuda"):
        idx = int(device.split(":")[1]) if ":" in device else 0
        if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
            use_dev = "cpu"
            fallback = True
        else:
            ok, reason = check_vram_and_temp_budget(idx)
            if not ok:
                return {"ok": False, "reason": f"gpu1_guardrail:{reason}"}
            torch.cuda.reset_peak_memory_stats(idx)

    fp_before = kernel.mature_fingerprint()
    slow_before = kernel.slow_state_updates

    # 1) Distill recurring episodic memories into CANDIDATE pool
    n_to_cand = kernel.promote_episodic_to_candidate(sim_threshold=0.65)

    # 2) Verify candidates against paired validation contexts (NEVER mutates p_floor/theta/LP!)
    cand_hits = 0
    for c in kernel.candidate_pool:
        c.ttl -= 1
        for k_v, v_v in verify_pairs:
            kv = k_v.to(kernel.device)
            vv = v_v.to(kernel.device)
            if float(torch.dot(c.key_vec, kv).item()) >= 0.70 and float(torch.dot(c.val_vec, vv).item()) >= 0.70:
                c.verify_hits += 1
                cand_hits += 1

    # 3) Promote verified candidates -> MATURE_FROZEN
    n_to_mature = kernel.verify_and_promote_mature(min_verify_hits=1)

    # 4) Bounded decaying protection + dormant/reclaim pass (P0-5)
    decay_info = kernel.consolidation_decay_and_reclaim(reclaim_below_p=0.25)

    # Verify ZERO slow-state contamination occurred from SLEEP_REPLAY!
    assert kernel.slow_state_updates == slow_before, "SLEEP_REPLAY violated slow-state isolation!"

    return {
        "ok": True,
        "device": use_dev,
        "fallback_used": fallback,
        "promoted_to_candidate": n_to_cand,
        "candidate_verify_hits": cand_hits,
        "promoted_to_mature": n_to_mature,
        **decay_info,
        "mature_fingerprint_before": fp_before[:16],
        "mature_fingerprint_after": kernel.mature_fingerprint()[:16],
        "peak_vram_mib": round(peak_vram_mib(use_dev), 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
