"""Stage 2 Benchmark Runner: SynapFlow Bio 0.4 Gates U1 & U2 (English Only, 3 seeds).

Reports 3 independent capability columns honestly:
  (a) engineering_checks (causal engram ablation, EVAL zero-drift, mature SHA-256)
  (b) seen_entity_trained_acc
  (c) unseen_entity_generalization_acc
And separates `eos_stop_rate` / `refusal_stop_rate` / `hard_cutoff_rate`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.bio04_english_tasks import (
    CAT_POOL,
    COLOR_POOL,
    LOC_POOL,
    SEEN_ENTITIES,
    bootstrap_seen_english_training,
    generate_unseen_nonce_entities,
)
from synapflow_bio.bio04.config import Bio04Config, Provenance
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate

SEEDS = [201, 202, 203]


def run_seed(seed: int) -> dict[str, Any]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(seed)
    sub = UnifiedBioSubstrate(Bio04Config(device=dev, seed=seed))
    train_info = bootstrap_seen_english_training(sub)
    fp0 = sub.mature_fingerprint()

    # Column (b): Seen-entity check (3 seen entities)
    seen_hits = 0
    seen_total = 0
    for ent, cat, col, loc in SEEN_ENTITIES[:3]:
        sub.ingest_statement(f"A {ent} is a {cat}.")
        sub.ingest_statement(f"A {ent} is {col}.")
        sub.ingest_statement(f"A {ent} grows in {loc}.")
        with sub.eval_context():
            for q, exp in (
                (f"What is a {ent}?", f"A {cat}."),
                (f"What color is a {ent}?", f"{col.capitalize()}."),
                (f"Where does a {ent} grow?", f"In {loc}."),
            ):
                seen_total += 1
                if sub.answer_question(q).text == exp:
                    seen_hits += 1

    # Gate U1: Single unseen random entity replay + causal engram ablation
    u1_ents = generate_unseen_nonce_entities(seed, n=8)
    u1_exact = 0
    u1_eos = 0
    u1_cutoff = 0
    u1_ablate_collapsed = 0
    u1_samples = []
    for i, ent in enumerate(u1_ents[:4]):
        cat = str(rng.choice(CAT_POOL))
        sub.reset_wm()
        st = sub.ingest_statement(f"A {ent} is a {cat}.", provenance=Provenance.USER_ASSERTION)
        with sub.eval_context():
            r = sub.answer_question(f"What is a {ent}?")
        ok = r.text == f"A {cat}."
        if ok:
            u1_exact += 1
        if r.stop_reason == "eos":
            u1_eos += 1
        if r.stop_reason == "hard_cutoff":
            u1_cutoff += 1
        # Causal ablation: mask engram -> MUST collapse
        sub.ep_eval_masked.add(st["engram_id"])
        with sub.eval_context():
            r_ab = sub.answer_question(f"What is a {ent}?")
        sub.ep_eval_masked.remove(st["engram_id"])
        if r_ab.text != f"A {cat}.":
            u1_ablate_collapsed += 1
        u1_samples.append({"entity": ent, "expected": f"A {cat}.", "got": r.text, "stop": r.stop_reason, "ablated_got": r_ab.text})

    # Gate U2: Unseen random entities multi-attribute differentiation + unknown refusal
    u2_known_hits = 0
    u2_known_total = 0
    u2_refusal_hits = 0
    u2_refusal_total = 0
    u2_eos_stops = 0
    u2_hard_cutoffs = 0
    u2_samples = []
    wm_pre_eval = sub.wm_z.clone()
    theta_pre_eval = sub.theta.clone()

    for ent in u1_ents[4:8]:
        cat = str(rng.choice(CAT_POOL))
        col = str(rng.choice(COLOR_POOL))
        loc = str(rng.choice(LOC_POOL))
        sub.reset_wm()
        sub.ingest_statement(f"A {ent} is a {cat}.")
        sub.ingest_statement(f"A {ent} is {col}.")
        sub.ingest_statement(f"A {ent} grows in {loc}.")
        with sub.eval_context():
            for q, exp in (
                (f"What is a {ent}?", f"A {cat}."),
                (f"What color is a {ent}?", f"{col.capitalize()}."),
                (f"Where does a {ent} grow?", f"In {loc}."),
            ):
                r = sub.answer_question(q)
                u2_known_total += 1
                if r.text == exp:
                    u2_known_hits += 1
                if r.stop_reason == "eos":
                    u2_eos_stops += 1
                if r.stop_reason == "hard_cutoff":
                    u2_hard_cutoffs += 1
                u2_samples.append({"q": q, "expected": exp, "got": r.text, "stop": r.stop_reason, "op_sim": r.op_sim})
            r_unk = sub.answer_question(f"How much does a {ent} weigh?")
            u2_refusal_total += 1
            if r_unk.stop_reason == "refusal" and r_unk.text == "I don't know.":
                u2_refusal_hits += 1
            u2_samples.append({"q": f"How much does a {ent} weigh?", "expected": "I don't know.", "got": r_unk.text, "stop": r_unk.stop_reason, "op_sim": r_unk.op_sim})

    eval_zero_drift = bool(torch.equal(sub.wm_z, wm_pre_eval) and torch.equal(sub.theta, theta_pre_eval))
    immut_ok = (sub.mature_fingerprint() == fp0)

    return {
        "seed": seed,
        "train_info": train_info,
        "engineering_checks": {
            "mature_immutability_ok": immut_ok,
            "eval_zero_drift": eval_zero_drift,
            "u1_ablation_collapse_rate": round(u1_ablate_collapsed / 4.0, 4),
        },
        "seen_entity_acc": round(seen_hits / max(1, seen_total), 4),
        "gate_u1": {
            "exact_match_rate": round(u1_exact / 4.0, 4),
            "eos_stop_rate": round(u1_eos / 4.0, 4),
            "hard_cutoff_rate": round(u1_cutoff / 4.0, 4),
            "samples": u1_samples,
        },
        "gate_u2": {
            "unseen_known_exact_rate": round(u2_known_hits / max(1, u2_known_total), 4),
            "unknown_refusal_rate": round(u2_refusal_hits / max(1, u2_refusal_total), 4),
            "eos_stop_rate": round(u2_eos_stops / max(1, u2_known_total), 4),
            "hard_cutoff_rate": round(u2_hard_cutoffs / max(1, u2_known_total), 4),
            "samples": u2_samples[:8],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== SynapFlow Bio 0.4 Gates U1 & U2 (English Only, 3 seeds) ===")
    runs = [run_seed(s) for s in SEEDS]
    summary = {
        "stage": "U1_U2",
        "language": "english_only",
        "seeds": SEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "means": {
            "seen_entity_acc": round(float(np.mean([r["seen_entity_acc"] for r in runs])), 4),
            "u1_exact_match": round(float(np.mean([r["gate_u1"]["exact_match_rate"] for r in runs])), 4),
            "u1_eos_stop": round(float(np.mean([r["gate_u1"]["eos_stop_rate"] for r in runs])), 4),
            "u1_hard_cutoff": round(float(np.mean([r["gate_u1"]["hard_cutoff_rate"] for r in runs])), 4),
            "u1_ablation_collapse": round(float(np.mean([r["engineering_checks"]["u1_ablation_collapse_rate"] for r in runs])), 4),
            "u2_unseen_known_exact": round(float(np.mean([r["gate_u2"]["unseen_known_exact_rate"] for r in runs])), 4),
            "u2_unknown_refusal": round(float(np.mean([r["gate_u2"]["unknown_refusal_rate"] for r in runs])), 4),
        },
        "runs": runs,
    }
    out = ROOT / "results" / "bio_0.4" / "u1_u2_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out} ({summary['elapsed_s']}s)")
    print("Means:", json.dumps(summary["means"], indent=2))


if __name__ == "__main__":
    main()
