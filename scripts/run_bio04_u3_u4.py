"""Stage 3 Benchmark Runner: SynapFlow Bio 0.4 Gates U3 & U4 (English Only, 3 seeds).

Reports 3 independent capability columns separately (BIO-0017):
  1. char_chain_replay
  2. relation_retrieval
  3. compositional_generation
Plus explicit `eos_stop_rate` / `refusal_stop_rate` / `hard_cutoff_rate`.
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
    bootstrap_seen_english_training,
    generate_unseen_nonce_entities,
)
from synapflow_bio.bio04.config import Bio04Config
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate

SEEDS = [201, 202, 203]


def run_seed(seed: int) -> dict[str, Any]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(seed)
    sub = UnifiedBioSubstrate(Bio04Config(device=dev, seed=seed))
    bootstrap_seen_english_training(sub)
    fp0 = sub.mature_fingerprint()

    ents = generate_unseen_nonce_entities(seed, n=12)

    # Gate U3: Multi-turn English dialogue, pronoun "it", refusal, correction, retention, distractor
    u3_trials = 3
    u3_pre_corr = 0
    u3_post_corr = 0
    u3_retention = 0
    u3_refusal = 0
    u3_distractor = 0
    u3_ack = 0
    u3_transcripts = []

    for t in range(u3_trials):
        e1, e2 = ents[2 * t], ents[2 * t + 1]
        cat = str(rng.choice(CAT_POOL))
        col1, col2, col3 = [str(c) for c in rng.choice(COLOR_POOL, size=3, replace=False)]
        loc = str(rng.choice(LOC_POOL))
        sub.reset_wm()

        sub.ingest_statement(f"A {e1} is a {cat}.")
        sub.ingest_statement(f"A {e1} is {col1}.")
        sub.ingest_statement(f"A {e1} grows in {loc}.")

        r_cat = sub.answer_question(f"What is a {e1}?")
        r_col = sub.answer_question("What color is it?")
        r_loc = sub.answer_question("Where does it grow?")
        r_unk = sub.answer_question("How much does it weigh?")
        if r_cat.text == f"A {cat}." and r_col.text == f"{col1.capitalize()}." and r_loc.text == f"In {loc}.":
            u3_pre_corr += 1
        if r_unk.stop_reason == "refusal" and r_unk.text == "I don't know.":
            u3_refusal += 1

        corr = sub.ingest_statement(f"Actually, it is {col2}.")
        if corr["ack_text"] == "Okay.":
            u3_ack += 1
        r_now = sub.answer_question("What color is it now?")
        if r_now.text == f"{col2.capitalize()}.":
            u3_post_corr += 1
        r_ret_cat = sub.answer_question(f"What is a {e1}?")
        r_ret_loc = sub.answer_question(f"Where does a {e1} grow?")
        if r_ret_cat.text == f"A {cat}." and r_ret_loc.text == f"In {loc}.":
            u3_retention += 1

        # Mandatory distractor counterfactual: new entity switches pronoun "it"!
        sub.ingest_statement(f"A {e2} is {col3}.")
        r_dist = sub.answer_question("What color is it?")
        if r_dist.text == f"{col3.capitalize()}.":
            u3_distractor += 1

        if t == 0:
            u3_transcripts = [
                {"user": f"A {e1} is a {cat}. / {col1}. / grows in {loc}."},
                {"user": f"What is a {e1}?", "bio": r_cat.text, "stop": r_cat.stop_reason},
                {"user": "What color is it?", "bio": r_col.text, "stop": r_col.stop_reason},
                {"user": "Where does it grow?", "bio": r_loc.text, "stop": r_loc.stop_reason},
                {"user": "How much does it weigh?", "bio": r_unk.text, "stop": r_unk.stop_reason},
                {"user": f"Actually, it is {col2}.", "bio": corr["ack_text"]},
                {"user": "What color is it now?", "bio": r_now.text, "stop": r_now.stop_reason},
                {"user": f"What is a {e1}? (retention)", "bio": r_ret_cat.text},
                {"user": f"Distractor: A {e2} is {col3}. -> What color is it?", "bio": r_dist.text},
            ]

    # Gate U4: Unseen compositional generation & relation reasoning (3 separate columns!)
    replay_hits = 0
    retrieval_hits = 0
    comp_common_hits = 0
    comp_multi_hits = 0
    comp_same_diff_hits = 0
    comp_which_hits = 0
    comp_eos = 0
    comp_cutoff = 0
    u4_samples = []

    p1, p2, p3, p4 = ents[6], ents[7], ents[8], ents[9]
    cat_a, cat_b = [str(x) for x in rng.choice(CAT_POOL, size=2, replace=False)]
    c1, c2, c_both = [str(x) for x in rng.choice(COLOR_POOL, size=3, replace=False)]

    # Pair 1 (shared cat, diff colors)
    sub.reset_wm()
    sub.ingest_statement(f"A {p1} is a {cat_a}.")
    sub.ingest_statement(f"A {p1} is {c1}.")
    sub.ingest_statement(f"A {p2} is a {cat_a}.")
    sub.ingest_statement(f"A {p2} is {c2}.")

    with sub.eval_context():
        # Col 1: char-chain replay
        r_rep = sub.answer_question(f"What is a {p1}?")
        if r_rep.text == f"A {cat_a}.":
            replay_hits += 1
        # Col 2: relation retrieval
        r_ret = sub.answer_question(f"What color is a {p2}?")
        if r_ret.text == f"{c2.capitalize()}.":
            retrieval_hits += 1
        # Col 3: compositional generation
        r_com = sub.answer_question(f"What do a {p1} and a {p2} have in common?")
        r_dif = sub.answer_question("Are they the same color?")
        r_whi = sub.answer_question(f"Which one is {c1}?")
        if r_com.text == f"They are both {cat_a}.":
            comp_common_hits += 1
        if r_dif.text == "No, they are different.":
            comp_same_diff_hits += 1
        if r_whi.text == f"{p1}.":
            comp_which_hits += 1
        for rx in (r_com, r_dif, r_whi):
            if rx.stop_reason == "eos":
                comp_eos += 1
            elif rx.stop_reason == "hard_cutoff":
                comp_cutoff += 1
        u4_samples.extend([
            {"q": f"What do a {p1} and a {p2} have in common?", "expected": f"They are both {cat_a}.", "got": r_com.text, "stop": r_com.stop_reason},
            {"q": "Are they the same color?", "expected": "No, they are different.", "got": r_dif.text, "stop": r_dif.stop_reason},
            {"q": f"Which one is {c1}?", "expected": f"{p1}.", "got": r_whi.text, "stop": r_whi.stop_reason},
        ])

    # Pair 2 (BOTH category and color shared -> AHP multi-answer sequential emission!)
    sub.reset_wm()
    sub.ingest_statement(f"A {p3} is a {cat_b}.")
    sub.ingest_statement(f"A {p3} is {c_both}.")
    sub.ingest_statement(f"A {p4} is a {cat_b}.")
    sub.ingest_statement(f"A {p4} is {c_both}.")
    with sub.eval_context():
        r_multi = sub.answer_question(f"What do a {p3} and a {p4} have in common?")
        r_same = sub.answer_question("Are they the same color?")
        if cat_b in r_multi.text and c_both in r_multi.text:
            comp_multi_hits += 1
        if r_same.text == "Yes, they are the same.":
            comp_same_diff_hits += 1
        u4_samples.extend([
            {"q": f"What do a {p3} and a {p4} have in common? (multi-shared)", "expected_contains": [cat_b, c_both], "got": r_multi.text, "stop": r_multi.stop_reason},
            {"q": "Are they the same color? (same)", "expected": "Yes, they are the same.", "got": r_same.text, "stop": r_same.stop_reason},
        ])

    return {
        "seed": seed,
        "mature_immutability_ok": (sub.mature_fingerprint() == fp0),
        "gate_u3": {
            "pre_corr_all3_rate": round(u3_pre_corr / u3_trials, 4),
            "post_corr_hit_rate": round(u3_post_corr / u3_trials, 4),
            "untouched_retention_rate": round(u3_retention / u3_trials, 4),
            "unknown_refusal_rate": round(u3_refusal / u3_trials, 4),
            "ack_rate": round(u3_ack / u3_trials, 4),
            "distractor_switch_rate": round(u3_distractor / u3_trials, 4),
            "sample_transcript": u3_transcripts,
        },
        "gate_u4_three_columns": {
            "char_chain_replay_rate": float(replay_hits),
            "relation_retrieval_rate": float(retrieval_hits),
            "compositional_common_rate": float(comp_common_hits),
            "compositional_multi_shared_rate": float(comp_multi_hits),
            "compositional_same_diff_rate": round(comp_same_diff_hits / 2.0, 4),
            "compositional_which_rate": float(comp_which_hits),
            "eos_stop_rate": round(comp_eos / 3.0, 4),
            "hard_cutoff_rate": round(comp_cutoff / 3.0, 4),
            "samples": u4_samples,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== SynapFlow Bio 0.4 Gates U3 & U4 (English Only, 3 seeds) ===")
    runs = [run_seed(s) for s in SEEDS]
    summary = {
        "stage": "U3_U4",
        "language": "english_only",
        "seeds": SEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "means": {
            "u3_pre_corr": round(float(np.mean([r["gate_u3"]["pre_corr_all3_rate"] for r in runs])), 4),
            "u3_post_corr": round(float(np.mean([r["gate_u3"]["post_corr_hit_rate"] for r in runs])), 4),
            "u3_retention": round(float(np.mean([r["gate_u3"]["untouched_retention_rate"] for r in runs])), 4),
            "u3_refusal": round(float(np.mean([r["gate_u3"]["unknown_refusal_rate"] for r in runs])), 4),
            "u3_distractor_switch": round(float(np.mean([r["gate_u3"]["distractor_switch_rate"] for r in runs])), 4),
            "u4_char_chain_replay": round(float(np.mean([r["gate_u4_three_columns"]["char_chain_replay_rate"] for r in runs])), 4),
            "u4_relation_retrieval": round(float(np.mean([r["gate_u4_three_columns"]["relation_retrieval_rate"] for r in runs])), 4),
            "u4_comp_common": round(float(np.mean([r["gate_u4_three_columns"]["compositional_common_rate"] for r in runs])), 4),
            "u4_comp_multi_shared": round(float(np.mean([r["gate_u4_three_columns"]["compositional_multi_shared_rate"] for r in runs])), 4),
            "u4_comp_same_diff": round(float(np.mean([r["gate_u4_three_columns"]["compositional_same_diff_rate"] for r in runs])), 4),
            "u4_comp_which": round(float(np.mean([r["gate_u4_three_columns"]["compositional_which_rate"] for r in runs])), 4),
            "u4_hard_cutoff": round(float(np.mean([r["gate_u4_three_columns"]["hard_cutoff_rate"] for r in runs])), 4),
        },
        "runs": runs,
    }
    out = ROOT / "results" / "bio_0.4" / "u3_u4_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out} ({summary['elapsed_s']}s)")
    print("Means:", json.dumps(summary["means"], indent=2))


if __name__ == "__main__":
    main()
