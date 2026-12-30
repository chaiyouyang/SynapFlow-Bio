"""Unit tests for Bio 0.4.1 Stage M1: sealing, zero-bypass readout, silence causal ablation."""

from __future__ import annotations

import torch

from synapflow_bio.bio041 import Bio041Config, Provenance, SpikingSubstrate041


def test_output_silence_emits_zero_and_cannot_predict() -> None:
    """Setting theta[P_char_out] = 1e6 MUST produce 0 spikes and 100% zero_spike_rate."""
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=101, g_inh=1.0, bg_drive=0.20)
    net = SpikingSubstrate041(cfg)
    tid_a = net.codec.encode_ids("A")[0]
    tid_b = net.codec.encode_ids("B")[0]

    # Train briefly so output actually spikes beforehand
    for _ in range(25):
        net.reset_dynamics(reset_wm=True)
        seal, _ = net.run_frame_char(tid_a, add_noise=False)
        net.apply_eprop_update(seal, tid_b, mode="hybrid", provenance=Provenance.REAL_ENV)

    # Silence P_char_out completely
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        net.reset_dynamics(reset_wm=True)
        seal_sil, _ = net.run_frame_char(tid_a, add_noise=False)
        assert float(seal_sil.out_counts.sum().item()) == 0.0
        assert seal_sil.decode.is_zero is True
        assert seal_sil.decode.token_id == -1


def test_readout_only_does_not_modify_hidden_weights() -> None:
    """In readout_only mode, EVERY synapse with dst outside P_char_out must stay bitwise unchanged."""
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=102, g_inh=1.0, bg_drive=0.20)
    net = SpikingSubstrate041(cfg)
    w_before = net.syn_w.clone()
    tid_a = net.codec.encode_ids("A")[0]
    tid_b = net.codec.encode_ids("B")[0]

    for _ in range(10):
        net.reset_dynamics(reset_wm=True)
        seal, _ = net.run_frame_char(tid_a, add_noise=False)
        net.apply_eprop_update(seal, tid_b, mode="readout_only", provenance=Provenance.REAL_ENV)

    hid_mask = ~net.mask_dst_out
    assert torch.equal(net.syn_w[hid_mask], w_before[hid_mask])
    assert not torch.equal(net.syn_w[net.mask_dst_out], w_before[net.mask_dst_out])


def test_hybrid_learns_single_char_mapping_from_spikes() -> None:
    """e-prop hybrid must genuinely learn A->B, C->D, E->F strictly from discrete spike counts."""
    cfg = Bio041Config(
        device="cpu",
        ei_profile="balanced_80_20",
        seed=103,
        t_frame=12,
        g_inh=1.0,
        bg_drive=0.24,
        eta_readout=0.26,
        eta_hidden=0.06,
        temp_sm=1.6,
        gamma_pd=0.35,
    )
    net = SpikingSubstrate041(cfg)
    pairs = [(net.codec.encode_ids(x)[0], net.codec.encode_ids(y)[0]) for x, y in [("A", "B"), ("C", "D"), ("E", "F")]]

    for _ in range(70):
        for x, y in pairs:
            net.reset_dynamics(reset_wm=True)
            seal, _ = net.run_frame_char(x, add_noise=False)
            net.apply_eprop_update(seal, y, mode="hybrid", provenance=Provenance.REAL_ENV)

    hits = 0
    with net.eval_context():
        for x, y in pairs:
            net.reset_dynamics(reset_wm=True)
            seal, _ = net.run_frame_char(x, add_noise=False)
            if (not seal.decode.is_zero) and seal.decode.token_id == y:
                hits += 1
    assert hits == 3, f"Expected 3/3 on A->B, C->D, E->F, got {hits}/3"
