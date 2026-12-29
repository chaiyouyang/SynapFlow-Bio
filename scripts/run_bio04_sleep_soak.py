"""Dual-GPU Online + Shadow Sleep (`COMPRESS_ONLY`) Stability Soak for Bio 0.4."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.bio04_english_tasks import (
    CAT_POOL,
    COLOR_POOL,
    bootstrap_seen_english_training,
    generate_unseen_nonce_entities,
)
from synapflow_bio.bio04.config import Bio04Config, Provenance
from synapflow_bio.bio04.sleep_shadow import ShadowSleepConsolidator
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate
from synapflow_bio.gpu.device import check_vram_and_temp_budget, query_gpu_stats


def main(n_cycles: int = 36) -> None:
    t0 = time.perf_counter()
    proc = psutil.Process()
    rss_start = proc.memory_info().rss / (1024.0 * 1024.0)

    cfg = Bio04Config(device="cuda:0" if torch.cuda.is_available() else "cpu", sleep_device="cuda:1", seed=201)
    sub = UnifiedBioSubstrate(cfg)
    bootstrap_seen_english_training(sub)
    fp0 = sub.mature_fingerprint()
    sleep = ShadowSleepConsolidator(device="cuda:1", min_free_mib=cfg.sleep_min_free_mib)

    ents = generate_unseen_nonce_entities(201, n=24)
    # Seed 4 permanent anchor facts
    anchors = [(ents[i], CAT_POOL[i % len(CAT_POOL)]) for i in range(4)]
    for ent, cat in anchors:
        sub.ingest_statement(f"A {ent} is a {cat}.")

    history = []
    stopped_reason = "completed"
    for c in range(1, n_cycles + 1):
        ok0, r0 = check_vram_and_temp_budget(0)
        ok1, r1 = check_vram_and_temp_budget(1)
        if not ok0 or not ok1:
            stopped_reason = f"guardrail:{r0}|{r1}"
            break

        # Online learning step on GPU 0
        ent = ents[4 + (c % 20)]
        col = COLOR_POOL[c % len(COLOR_POOL)]
        sub.ingest_statement(f"A {ent} is {col}.", provenance=Provenance.USER_ASSERTION)

        # Every 6th cycle, deliberately inject a stale parent_version_id conflict!
        inject = (sub.version_id - 1) if (c % 6 == 0) else None
        sr = sleep.run_shadow_cycle(sub, inject_conflict_version=inject)

        # Anchor regression check
        with sub.eval_context():
            anc_ok = sum(1 for a_e, a_c in anchors if sub.answer_question(f"What is a {a_e}?").text == f"A {a_c}.")

        history.append({
            "cycle": c,
            "sleep_applied": sr.get("applied", False),
            "sleep_status": sr.get("status", sr.get("reason", "")),
            "sleep_dev": sr.get("device", ""),
            "anchor_hits": anc_ok,
            "mature_fp_ok": (sub.mature_fingerprint() == fp0),
            "nan_hits": sub.last_nan_hits,
            "sleep_ms": sr.get("ms", 0.0),
        })

    rss_end = proc.memory_info().rss / (1024.0 * 1024.0)
    summary = {
        "n_cycles_target": n_cycles,
        "n_cycles_completed": len(history),
        "stopped_reason": stopped_reason,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rss_start_mib": round(rss_start, 2),
        "rss_end_mib": round(rss_end, 2),
        "rss_drift_mib": round(rss_end - rss_start, 2),
        "sleep_applied_runs": sleep.applied_runs,
        "sleep_rejected_conflicts": sleep.rejected_conflicts,
        "sleep_skipped_low_vram": sleep.skipped_low_vram,
        "all_mature_fp_ok": all(h["mature_fp_ok"] for h in history),
        "all_anchors_4of4": all(h["anchor_hits"] == 4 for h in history),
        "total_nan_hits": int(sub.last_nan_hits),
        "gpu_final": query_gpu_stats(),
        "tail": history[-6:],
    }
    out = ROOT / "results" / "bio_0.4" / "sleep_soak.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out}")
    print(json.dumps({k: v for k, v in summary.items() if k != "tail"}, indent=2))


if __name__ == "__main__":
    main()
