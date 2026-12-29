"""Sem-5: 100-round consecutive opposite knowledge corrections rigidity stress test.

Directly answers Codex's BIO-0003 Experiment 5:
  Run 100 consecutive rounds of opposite knowledge corrections under permanent mature
  weight freeze, tracking every round:
    - New-knowledge learning success rate
    - Old-answer residual / interference rate
    - Untouched anchor fact retention rate
    - Mature weight SHA-256 fingerprint immutability
    - Active vs dormant groups & total storage bytes growth
    - Per-round compute latency (ms)
"""

from __future__ import annotations

import time
from typing import Any

from synapflow_bio.core.config import BioConfig
from synapflow_bio.encoding.sparse_cue import generate_sparse_cues
from synapflow_bio.memory.manager import BioNetwork


def run_100round_rigidity_test(
    n_rounds: int = 100,
    n_flipping: int = 8,
    n_anchors: int = 8,
    seed: int = 100,
) -> dict[str, Any]:
    """Run n_rounds of opposite flipping corrections on n_flipping cues alongside n_anchors."""
    cfg = BioConfig(
        seed=seed,
        n_in=256,
        n_e=512,
        n_i=128,
        n_out=32,
        max_new_synapses_total=50_000,  # raise guardrail strictly to measure true O(R) growth curve!
        enable_homeostasis=True,
    )
    net = BioNetwork(cfg)
    total_cues = n_flipping + n_anchors
    cues = generate_sparse_cues(n_cues=total_cues, n_channels=256, active_k=16, max_overlap=4, seed=seed + 500)
    flip_cues = cues[:n_flipping]
    anchor_cues = cues[n_flipping:]

    # Assign disjoint output IDs: anchors -> 0..n_anchors-1, flip pair A/B -> n_anchors..
    anchor_labels = list(range(n_anchors))
    flip_a = [n_anchors + i for i in range(n_flipping)]
    flip_b = [n_anchors + n_flipping + i for i in range(n_flipping)]

    # Initial teaching of anchors and flip_a
    for cue, lbl in zip(anchor_cues, anchor_labels):
        net.teach(cue, lbl)
    for cue, lbl in zip(flip_cues, flip_a):
        net.teach(cue, lbl)

    prev_sigs = net.snapshot_mature_signatures()
    all_immutability_ok = True
    round_curve: list[dict[str, Any]] = []

    for r in range(1, n_rounds + 1):
        t0 = time.perf_counter()
        target_list = flip_b if (r % 2 == 1) else flip_a
        old_list = flip_a if (r % 2 == 1) else flip_b

        for cue, tgt in zip(flip_cues, target_list):
            net.teach(cue, tgt)

        # Check strict mature weight immutability against ALL previously created mature edges
        if not net.verify_immutability_against(prev_sigs):
            all_immutability_ok = False
        prev_sigs = net.snapshot_mature_signatures()

        # Closed-book evaluation after round r
        new_hits = 0
        old_residuals = 0
        anchor_hits = 0
        for cue, tgt, old in zip(flip_cues, target_list, old_list):
            p = net.predict(cue).predicted_out
            if p == tgt:
                new_hits += 1
            elif p == old:
                old_residuals += 1
        for cue, lbl in zip(anchor_cues, anchor_labels):
            if net.predict(cue).predicted_out == lbl:
                anchor_hits += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st = net.graph.stats()
        # Estimate bytes: active edges * 24B vs cumulative mature (active+dormant) * 24B + fixed
        active_bytes = (st["fixed_edges"] + st["active_grown_edges"]) * 24
        total_bytes = (st["fixed_edges"] + st["mature_grown_edges_total"]) * 24

        if r in (1, 5, 10, 25, 50, 75, 100) or r == n_rounds:
            round_curve.append(
                {
                    "round": r,
                    "new_success_rate": round(new_hits / n_flipping, 4),
                    "old_residual_rate": round(old_residuals / n_flipping, 4),
                    "anchor_retention_rate": round(anchor_hits / n_anchors, 4),
                    "active_groups": st["groups_active"],
                    "dormant_groups": st["groups_dormant"],
                    "mature_edges_total": st["mature_grown_edges_total"],
                    "active_grown_edges": st["active_grown_edges"],
                    "dormant_grown_edges": st["dormant_grown_edges"],
                    "active_bytes": active_bytes,
                    "total_bytes": total_bytes,
                    "round_ms": round(elapsed_ms, 2),
                    "mature_fingerprint_ok": all_immutability_ok,
                }
            )

    return {
        "n_rounds": n_rounds,
        "n_flipping": n_flipping,
        "n_anchors": n_anchors,
        "all_immutability_ok": all_immutability_ok,
        "final_stats": net.graph.stats(),
        "final_fingerprint": net.graph.mature_fingerprint()[:16],
        "curve": round_curve,
    }
