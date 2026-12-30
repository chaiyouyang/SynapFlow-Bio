"""Unit tests for Bio 0.4.1 Stage M2: autonomous PBWM gating without external cue signals."""

from __future__ import annotations

import torch

from synapflow_bio.bio041 import Bio041Config, SpikingSubstrate041


def test_pbwm_neutral_regime_decays_at_rho_neutral() -> None:
    """When all 3 gate probs <= 0.50, wm_latch MUST decay by rho_neutral (0.80)."""
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=201, rho_neutral=0.80)
    net = SpikingSubstrate041(cfg)
    net.w_gate.zero_()
    net.b_gate.zero_()  # softmax([0,0,0]) = [0.333, 0.333, 0.333] <= 0.50
    net.wm_latch.fill_(1.0)
    ctx_act = torch.zeros(cfg.n_ctx)
    info = net.autonomous_gate_step(net.codec.encode_ids("a")[0], ctx_act, explore=False)
    assert info["eff_action"] == -1
    assert torch.allclose(net.wm_latch, torch.full_like(net.wm_latch, 0.80), atol=1e-6)


def test_pbwm_gate_learns_only_from_neural_ctx_and_delayed_reward() -> None:
    """Applying delayed reward M updates w_gate solely via accumulated e_gate trace."""
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=202)
    net = SpikingSubstrate041(cfg)
    w_before = net.w_gate.clone()
    ctx = torch.zeros(cfg.n_ctx)
    ctx[0] = 0.5
    net.autonomous_gate_step(net.codec.encode_ids("A")[0], ctx, explore=False)
    assert float(torch.linalg.norm(net.e_gate).item()) > 0.0
    net.apply_gate_reward(1.0)
    assert not torch.equal(net.w_gate, w_before)
    assert float(torch.linalg.norm(net.e_gate).item()) == 0.0
