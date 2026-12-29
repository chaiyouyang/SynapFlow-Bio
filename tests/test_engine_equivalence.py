"""Unit tests: CPU sync vs CPU event vs GPU cuda:0 LIF equivalence & Bio 0.1 immutability."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from synapflow_bio.core.config import BioConfig
from synapflow_bio.encoding.sparse_cue import generate_sparse_cues
from synapflow_bio.gpu.engine_gpu import GpuSnnEngine
from synapflow_bio.memory.manager import BioNetwork


def test_cpu_sync_vs_event_bit_exact() -> None:
    cfg = BioConfig(seed=42, t_pred=16, t_fb=17)
    net = BioNetwork(cfg)
    cues = generate_sparse_cues(n_cues=6, seed=99)

    # Test BEFORE learning
    for cue in cues[:3]:
        ev_trace = net.predict(cue, t_end=16)
        sy_trace, _ = net.predict_sync_reference(cue, t_end=16)
        assert ev_trace.spikes_by_tick == sy_trace.spikes_by_tick
        assert ev_trace.output_counts == sy_trace.output_counts
        assert ev_trace.deliveries == sy_trace.deliveries

    # Teach 3 associations so mature grown edges participate
    for i in range(3):
        net.teach(cues[i], target_out=i)

    # Test AFTER learning (with mature grown edges active)
    for cue in cues[:3]:
        ev_trace = net.predict(cue, t_end=16)
        sy_trace, _ = net.predict_sync_reference(cue, t_end=16)
        assert ev_trace.spikes_by_tick == sy_trace.spikes_by_tick
        assert ev_trace.output_counts == sy_trace.output_counts
        assert ev_trace.predicted_out == sy_trace.predicted_out
        assert ev_trace.deliveries == sy_trace.deliveries


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cpu_vs_gpu_cuda0_equivalence() -> None:
    cfg = BioConfig(seed=42, t_pred=16, t_fb=17)
    net = BioNetwork(cfg)
    cues = generate_sparse_cues(n_cues=5, seed=101)
    for i in range(3):
        net.teach(cues[i], target_out=i * 3)

    gpu_eng = GpuSnnEngine.from_cpu_graph(cfg, net.layout, net.graph, net.thresholds, device="cuda:0")
    for cue in cues:
        cpu_t = net.predict(cue, t_end=16)
        gpu_t = gpu_eng.run_single_trial_sparse(cue, t_end=16, min_output_spikes=cfg.min_output_spikes, min_output_margin=cfg.min_output_margin)
        assert gpu_t.spikes_by_tick == cpu_t.spikes_by_tick
        assert gpu_t.output_counts == cpu_t.output_counts
        assert gpu_t.predicted_out == cpu_t.predicted_out
        assert gpu_t.deliveries == cpu_t.deliveries
        assert not gpu_t.nan_detected
        assert not gpu_t.self_excitation_detected


def test_mature_weight_immutability_and_rollback(tmp_path) -> None:
    cfg = BioConfig(seed=77)
    net = BioNetwork(cfg)
    cues = generate_sparse_cues(n_cues=4, seed=202)
    net.teach(cues[0], target_out=5)
    v_after_teach = net.current_version_id
    sig0 = net.snapshot_mature_signatures()

    assert net.predict(cues[0]).predicted_out == 5
    # Correction changes behavior WITHOUT changing mature edge numeric weights!
    net.teach(cues[0], target_out=11)
    assert net.verify_immutability_against(sig0)
    assert net.predict(cues[0]).predicted_out == 11

    # Save & reload from disk
    snap = tmp_path / "bio.json"
    net.save_snapshot(snap)
    reloaded = BioNetwork.load_snapshot(snap)
    assert reloaded.predict(cues[0]).predicted_out == 11
    assert reloaded.verify_immutability_against(sig0)

    # Rollback restores old prediction
    reloaded.rollback(v_after_teach)
    assert reloaded.predict(cues[0]).predicted_out == 5
    assert reloaded.verify_immutability_against(sig0)
