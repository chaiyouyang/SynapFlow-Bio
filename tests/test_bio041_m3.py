"""Unit tests for Bio 0.4.1 Stage M3: pure-spike autoregressive English generation & CI silence audit."""

from __future__ import annotations

from synapflow_bio.bio041 import Bio041Config, SpikingSubstrate041


def test_ci_silence_audit_blocks_generation() -> None:
    """Silencing P_char_out (theta=1e6) MUST produce empty text and stop_reason='silent'."""
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=301, g_inh=1.0, bg_drive=0.22)
    net = SpikingSubstrate041(cfg)
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        out = net.generate_from_spikes("dax", max_len=16, add_noise=False)
        assert out["text"] == ""
        assert out["stop_reason"] == "silent"
        assert out["len"] == 0
