"""Unit tests for Bio 0.2.1 five core semantic/plasticity modules."""

from __future__ import annotations

import torch

from synapflow_bio.growth.rigidity_100round import run_100round_rigidity_test
from synapflow_bio.language.boundary_discovery import evaluate_boundary_discovery
from synapflow_bio.language.concept_clustering import evaluate_concept_clustering
from synapflow_bio.language.gating_ablation import build_gating_model
from synapflow_bio.language.sequence_snn import MultiTimescaleSequenceSNN
from synapflow_bio.plasticity.credit_assignment import run_credit_assignment_trial


def test_sem1_boundary_discovery_runs() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    snn = MultiTimescaleSequenceSNN(n_in=256, n_e=256, n_i=64, seed=42, device=dev)
    sents = [["苹果", "是", "一种", "水果"], ["香蕉", "是", "一种", "水果"], ["小猫", "喜欢", "吃鱼"]]
    for _ in range(3):
        for w in sents:
            snn.learn_sentence("".join(w))
    res = evaluate_boundary_discovery(sents, snn)
    assert set(res["metrics"].keys()) == {"transitional_prob", "surprisal_peak", "multiscale_activity_delta", "combined"}


def test_sem2_concept_clustering_runs() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    snn = MultiTimescaleSequenceSNN(n_in=256, n_e=256, n_i=64, seed=42, device=dev)
    corpus = [
        "苹果是一种水果。", "香蕉是一种水果。",
        "小猫喜欢吃鱼。", "小狗喜欢吃肉。",
        "猫害怕狗。", "狗害怕虎。",
    ]
    for _ in range(4):
        for s in corpus:
            snn.learn_sentence(s)
    res = evaluate_concept_clustering(
        snn,
        {"fruit": ["苹果", "香蕉"], "animal": ["小猫", "小狗"]},
        corpus,
        [("小猫", "小狗", "鱼")],
    )
    assert "separation_margin" in res and "adversarial_pass_rate" in res


def test_sem3_all_four_gating_models_run() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    for name in ("additive_lif", "nonlinear_hidden_additive", "multiplicative_dendritic", "hrr_vsa_binding"):
        m = build_gating_model(name, dim=256, seed=42, device=dev)
        m.train_episode("苹果是一种水果。", "苹果是什么？", "水果")
        m.train_episode("小猫喜欢吃鱼。", "小猫喜欢吃什么？", "鱼")
        m.absorb_fact("西瓜是一种水果。")
        out = m.answer("西瓜是什么？", min_score=0.0)
        assert "text" in out and "score" in out


def test_sem4_credit_assignment_delay_ordering() -> None:
    r2 = run_credit_assignment_trial("two_factor_hebbian", delay=4, context_dependent=False, seed=42)
    r3 = run_credit_assignment_trial("three_factor_eligibility", delay=4, context_dependent=False, seed=42)
    r4 = run_credit_assignment_trial("four_factor_context", delay=4, context_dependent=True, seed=42)
    assert r3["accuracy"] > r2["accuracy"]
    assert r4["accuracy"] >= 0.9


def test_sem5_rigidity_short() -> None:
    res = run_100round_rigidity_test(n_rounds=6, n_flipping=4, n_anchors=4, seed=42)
    assert res["all_immutability_ok"] is True
    assert len(res["curve"]) >= 2
