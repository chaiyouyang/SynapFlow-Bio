"""Unit tests for SynapFlow Bio 0.4 Gates U1 & U2 (English-only unseen generalization)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.bio04_english_tasks import bootstrap_seen_english_training, generate_unseen_nonce_entities
from synapflow_bio.bio04.config import Bio04Config, Provenance
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate


def test_u1_single_entity_replay_and_causal_engram_ablation() -> None:
    sub = UnifiedBioSubstrate(Bio04Config(device="cpu", seed=201))
    bootstrap_seen_english_training(sub)

    unseen = generate_unseen_nonce_entities(201, n=1)[0]
    info = sub.ingest_statement(f"A {unseen} is a fruit.", provenance=Provenance.USER_ASSERTION)
    assert info["stored"] is True
    eid = info["engram_id"]
    assert eid >= 0

    res = sub.answer_question(f"What is a {unseen}?")
    assert res.text == "A fruit."
    assert res.stop_reason == "eos"
    assert res.autonomous_stop is True

    # Mandatory causal counterfactual: mask the episodic engram -> MUST collapse/refuse!
    sub.ep_eval_masked.add(eid)
    res_masked = sub.answer_question(f"What is a {unseen}?")
    sub.ep_eval_masked.remove(eid)
    assert res_masked.text != "A fruit."


def test_u2_unseen_multi_attribute_and_refusal_and_eval_zero_drift() -> None:
    sub = UnifiedBioSubstrate(Bio04Config(device="cpu", seed=202))
    bootstrap_seen_english_training(sub)
    unseen = generate_unseen_nonce_entities(202, n=1)[0]

    sub.ingest_statement(f"A {unseen} is a tree.")
    sub.ingest_statement(f"A {unseen} is purple.")
    sub.ingest_statement(f"A {unseen} grows in deserts.")

    fp_before = sub.mature_fingerprint()
    wm_before = sub.wm_z.clone()
    with sub.eval_context():
        r_cat = sub.answer_question(f"What is a {unseen}?")
        r_col = sub.answer_question(f"What color is a {unseen}?")
        r_loc = sub.answer_question(f"Where does a {unseen} grow?")
        r_unk = sub.answer_question(f"How much does a {unseen} weigh?")

    assert sub.mature_fingerprint() == fp_before
    assert (sub.wm_z == wm_before).all()
    assert r_cat.text == "A tree."
    assert r_col.text == "Purple."
    assert r_loc.text == "In deserts."
    assert r_unk.text == "I don't know."
    assert r_unk.stop_reason == "refusal"
