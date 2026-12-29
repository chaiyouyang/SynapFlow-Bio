"""Unit tests for Stage D (learned composition), Stage E (3-level growth), Stage F (GPU-1 sleep)."""

from __future__ import annotations

import torch

from synapflow_bio.encoding.sparse_cue import generate_sparse_cues
from synapflow_bio.gpu.associative_gpu import GpuAssociativeMemory
from synapflow_bio.growth.three_level_growth import ThreeLevelGrowingSNN
from synapflow_bio.reasoning.learned_composition import LearnedCompositionCircuit, TwoHopMotif
from synapflow_bio.sleep.worker_gpu1 import apply_sleep_delta, run_sleep_consolidation_on_device


def test_learned_composition_opaque_symbols() -> None:
    circ = LearnedCompositionCircuit(n_symbols=4, lr=0.5, threshold=0.45)
    # Symbol 2 is transitive; Symbol 1 is non-transitive (zero hardcoded names!)
    m_trans_fwd = TwoHopMotif(2, 2, 1, 1, 1, 1, True, True, True, True)
    m_trans_rev = TwoHopMotif(2, 2, -1, -1, 1, 1, True, True, True, True)
    m_nontrans = TwoHopMotif(1, 1, 1, 1, 1, 1, True, True, True, True)
    m_cross_scope = TwoHopMotif(2, 2, 1, 1, 1, 1, False, True, True, True)

    assert circ.predict(m_trans_fwd) == "unknown"  # before learning
    circ.learn(m_trans_fwd, "support")
    circ.learn(m_trans_rev, "refute")
    circ.learn(m_nontrans, "unknown")

    assert circ.predict(m_trans_fwd) == "support"
    assert circ.predict(m_trans_rev) == "refute"
    assert circ.predict(m_nontrans) == "unknown"
    assert circ.predict(m_cross_scope) == "unknown"


def test_three_level_growth_dedup_and_immutability() -> None:
    g = ThreeLevelGrowingSNN(mode="local_signal_growth", n_e_base=64, n_reserved=16, synapse_slot_cap_per_neuron=2, pressure_threshold_l2=1.5, pressure_threshold_l3=2.5, seed=7)
    cues = generate_sparse_cues(n_cues=16, seed=8)
    # Repeated replay of same event_id must NOT accumulate growth pressure
    g.learn_step(cues[0], 0, event_id="evt_0")
    p_after_first = float(g.pressure.max())
    g.learn_step(cues[0], 1, event_id="evt_0", is_replay=True)
    assert float(g.pressure.max()) <= p_after_first + 1e-6

    # Diverse independent errors trigger growth cleanly
    for i in range(1, 16):
        g.learn_step(cues[i], i % 8, event_id=f"evt_{i}")
    s = g.summary()
    assert s["synapses_added"] > 0
    assert s["mature_fingerprint"] == g.mature_fingerprint()[:16]


def test_sleep_worker_and_version_conflict(tmp_path) -> None:
    dev_primary = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev_sleep = "cuda:1" if torch.cuda.device_count() >= 2 else "cpu"

    mem = GpuAssociativeMemory(n_in=256, n_e=256, n_out=256, seed=42, device=dev_primary)
    cues = generate_sparse_cues(n_cues=8, seed=11)
    targets = generate_sparse_cues(n_cues=8, seed=22)
    for i in range(8):
        mem.teach_association(cues[i], targets[i])

    snap = tmp_path / "p.json"
    mem.save_snapshot(snap)
    prop = run_sleep_consolidation_on_device(str(snap), cues, targets, parent_version_id="v0008", device=dev_sleep)
    assert prop["ok"] is True
    assert prop["fingerprint_ok"] is True

    # Stale parent version must be rejected
    stale_res = apply_sleep_delta(mem, current_version_id="v0009", proposal=prop)
    assert stale_res["applied"] is False
    assert stale_res["reason"] == "stale_parent_version_conflict"

    # Matching version accepted
    ok_res = apply_sleep_delta(mem, current_version_id="v0008", proposal=prop)
    assert ok_res["applied"] is True
