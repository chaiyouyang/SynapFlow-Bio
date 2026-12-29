"""Unit tests for SynapFlow Bio 0.4 Gates U3 & U4 (dialogue, coref, correction, composition)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.bio04_english_tasks import bootstrap_seen_english_training, generate_unseen_nonce_entities
from synapflow_bio.bio04.config import Bio04Config
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate


def test_u3_full_english_dialogue_pronoun_distractor_and_correction() -> None:
    sub = UnifiedBioSubstrate(Bio04Config(device="cpu", seed=201))
    bootstrap_seen_english_training(sub)
    e1, e2 = generate_unseen_nonce_entities(201, n=2)

    sub.ingest_statement(f"A {e1} is a fruit.")
    sub.ingest_statement(f"A {e1} is blue.")
    sub.ingest_statement(f"A {e1} grows in valleys.")

    assert sub.answer_question(f"What is a {e1}?").text == "A fruit."
    assert sub.answer_question("What color is it?").text == "Blue."
    assert sub.answer_question("Where does it grow?").text == "In valleys."
    r_unk = sub.answer_question("How much does it weigh?")
    assert r_unk.text == "I don't know."
    assert r_unk.stop_reason == "refusal"

    # Conversational correction on pronoun "it"
    corr = sub.ingest_statement("Actually, it is green.")
    assert corr["is_correction"] is True
    assert corr["ack_text"] == "Okay."
    assert len(corr["suppressed_ids"]) >= 1
    assert sub.answer_question("What color is it now?").text == "Green."
    # Untouched attributes MUST stay intact!
    assert sub.answer_question(f"What is a {e1}?").text == "A fruit."
    assert sub.answer_question(f"Where does a {e1} grow?").text == "In valleys."

    # Mandatory distractor counterfactual: new entity overwrites "it" focus!
    sub.ingest_statement(f"A {e2} is yellow.")
    assert sub.answer_question("What color is it?").text == "Yellow."


def test_u4_compositional_common_same_diff_which_and_multi_shared() -> None:
    sub = UnifiedBioSubstrate(Bio04Config(device="cpu", seed=202))
    bootstrap_seen_english_training(sub)
    e1, e2, e3, e4 = generate_unseen_nonce_entities(202, n=4)

    # Pair 1: share category ("fruit"), differ in color ("blue" vs "yellow")
    sub.ingest_statement(f"A {e1} is a fruit.")
    sub.ingest_statement(f"A {e1} is blue.")
    sub.ingest_statement(f"A {e2} is a fruit.")
    sub.ingest_statement(f"A {e2} is yellow.")

    r_common = sub.answer_question(f"What do a {e1} and a {e2} have in common?")
    assert r_common.text == "They are both fruit."
    assert r_common.autonomous_stop is True
    r_diff = sub.answer_question("Are they the same color?")
    assert r_diff.text == "No, they are different."
    r_which = sub.answer_question("Which one is blue?")
    assert r_which.text == f"{e1}."

    # Pair 2: share BOTH category AND color -> AHP multi-answer sequential emission!
    sub.reset_wm()
    sub.ingest_statement(f"A {e3} is a tool.")
    sub.ingest_statement(f"A {e3} is orange.")
    sub.ingest_statement(f"A {e4} is a tool.")
    sub.ingest_statement(f"A {e4} is orange.")

    r_both = sub.answer_question(f"What do a {e3} and a {e4} have in common?")
    assert "tool" in r_both.text and "orange" in r_both.text
    r_same = sub.answer_question("Are they the same color?")
    assert r_same.text == "Yes, they are the same."
