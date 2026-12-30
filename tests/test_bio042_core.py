"""Unit tests for SynapFlow Bio 0.4.2 (SynapGenesis) core invariants and anti-bypass."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from synapflow_bio.bio042 import (
    EnglishCharCodec042,
    Provenance,
    SynapGenesisConfig,
    SynapGenesisSubstrate,
)

BIO042_DIR = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio042"


def test_ast_anti_bypass_scan_bio042() -> None:
    banned_substrings = (
        "ep_seq_w",
        "pos_basis",
        "w_refuse_seq",
        "w_ack_seq",
        "w_comp_",
        "slot_texts",
        "wm_latch_with_dedup",
        "u_write",
        "u_maint",
        "u_clear",
        "t_cue",
        "min_gen_len",
    )
    banned_calls = {"find", "upper"}
    py_files = sorted(BIO042_DIR.glob("*.py"))
    assert len(py_files) >= 4
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        for tok in banned_substrings:
            assert tok not in src, f"Banned token {tok!r} found in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in banned_calls, f"Banned .{node.func.attr}() in {path.name}:{node.lineno}"


def test_exact_population_budgets() -> None:
    for k, exp_out, exp_ctx in [(1, 128, 1708), (4, 404, 1432), (8, 808, 1028)]:
        cfg = SynapGenesisConfig(device="cpu", pop_k=k, expand_out_diag=False, seed=11)
        net = SynapGenesisSubstrate(cfg)
        assert net.n_total == 4096
        assert net.cfg.n_char_out == exp_out
        assert net.cfg.n_ctx == exp_ctx
        assert net.n_inh == 820
        assert net.n_syn == 131_072

    cfg_diag = SynapGenesisConfig(device="cpu", pop_k=8, expand_out_diag=True, seed=11)
    net_diag = SynapGenesisSubstrate(cfg_diag)
    assert net_diag.cfg.n_ctx == 1708
    assert net_diag.n_total == 4776
    assert net_diag.n_syn == 131_072


def test_id_permutation_preserves_roundtrip_and_moves_eos() -> None:
    c_raw = EnglishCharCodec042(id_perm_seed=None)
    c_perm = EnglishCharCodec042(id_perm_seed=999)
    assert c_raw.eos_id == 1
    assert c_perm.eos_id > 5
    msg = "a cat is red."
    ids = c_perm.encode_ids(msg, add_eos=True)
    assert c_perm.decode_ids(ids, stop_at_eos=True) == msg
    # Physical receptor vector for 'a' is identical regardless of ID permutation
    va_raw = c_raw.encode_char_spike(c_raw.encode_ids("a")[0], "cpu")
    va_perm = c_perm.encode_char_spike(c_perm.encode_ids("a")[0], "cpu")
    assert torch.equal(va_raw, va_perm)


def test_ttfs_tie_breaks_by_earlier_real_spike_tick() -> None:
    codec = EnglishCharCodec042()
    counts = torch.zeros(codec.vocab_size, dtype=torch.float32)
    ft = torch.full((codec.vocab_size,), 12.0, dtype=torch.float32)
    tid_a = codec.encode_ids("a")[0]
    counts[codec.eos_id] = 2.0
    counts[tid_a] = 2.0
    # 'a' fired earlier (tick 1) than <EOS> (tick 5)
    ft[codec.eos_id] = 5.0
    ft[tid_a] = 1.0
    res_low = codec.decode_from_output_spikes(counts, pop_k=1, first_ticks=ft, tie_mode="lowest_id")
    res_ttfs = codec.decode_from_output_spikes(counts, pop_k=1, first_ticks=ft, tie_mode="ttfs_tie")
    assert res_low.token_id == codec.eos_id and res_low.eos_tie_selected is True
    assert res_ttfs.token_id == tid_a and res_ttfs.eos_in_tie is True and res_ttfs.eos_tie_selected is False


def test_single_spike_delay_d3_and_eval_zero_drift() -> None:
    cfg = SynapGenesisConfig(device="cpu", seed=7, bg_noise_std=0.0, bg_drive=0.0, kappa_nmda=0.0)
    net = SynapGenesisSubstrate(cfg)
    net.reset_dynamics(reset_wm=True)
    net.syn_src = torch.tensor([0], dtype=torch.long)
    net.syn_dst = torch.tensor([1000], dtype=torch.long)
    net.syn_delay = torch.tensor([3], dtype=torch.long)
    net.syn_sign = torch.tensor([1.0], dtype=torch.float32)
    net.syn_is_exc = torch.tensor([True], dtype=torch.bool)
    net.syn_w = torch.tensor([2.0], dtype=torch.float32)
    net.syn_z_pre = torch.zeros(1)
    net.syn_elig = torch.zeros(1)
    net.syn_m_plastic = torch.ones(1)
    net.wm_rec_enabled = False
    net._rebuild_masks()

    ext0 = torch.zeros(net.n_total)
    ext0[0] = 2.0
    got = []
    for t in range(6):
        net.step_one_tick(ext_current=(ext0 if t == 0 else None), add_noise=False, tick_in_frame=t)
        got.append(float(net.last_i_exc[1000].item()))
    assert got == pytest.approx([0.0, 0.0, 0.0, 2.0, 0.0, 0.0], abs=1e-6)

    # Full-tensor eval zero-drift including sprouting attempt inside eval_context
    net2 = SynapGenesisSubstrate(SynapGenesisConfig(device="cpu", pop_k=4, growth_enabled=True, seed=9))
    snap = net2.snapshot_full_state()
    tid = net2.codec.encode_ids("a")[0]
    with net2.eval_context():
        seal = net2.run_frame_char(tid)
        net2.apply_synapgenesis_update(seal, tid, mode="hybrid", provenance=Provenance.EVAL)
        assert net2.maybe_sprout_synapses(seal, tid, provenance=Provenance.EVAL) == 0
        net2.apply_gate_reward(1.0)
    after = net2.snapshot_full_state()
    for k, bv in snap.items():
        av = after[k]
        if isinstance(bv, torch.Tensor):
            assert torch.equal(bv, av), f"EVAL drift on {k}"  # type: ignore[arg-type]
        else:
            assert bv == av, f"EVAL scalar drift on {k}"


def test_onpolicy_4act_pbwm_and_neutral_action() -> None:
    cfg = SynapGenesisConfig(device="cpu", gate_mode="onpolicy_4act_lowdim_td", seed=17)
    net = SynapGenesisSubstrate(cfg)
    assert net.w_gate.shape == (4, 32)
    # Force NEUTRAL (action 3) deterministically in greedy mode
    net.w_gate.zero_()
    net.b_gate = torch.tensor([-5.0, -5.0, -5.0, 5.0])
    net.wm_latch.fill_(1.0)
    info = net.autonomous_gate_step(net.codec.encode_ids("a")[0], torch.zeros(cfg.n_ctx), explore=False)
    assert info["action"] == 3
    assert torch.allclose(net.wm_latch, torch.full_like(net.wm_latch, cfg.rho_neutral), atol=1e-6)
    # Verify exact action 3 got positive score-function gradient component
    assert float(net.e_b_gate[3].item()) > 0.0
    net.apply_gate_reward(1.0)
    assert float(torch.linalg.norm(net.e_gate).item()) == 0.0


def test_growth_sprouting_and_ci_silence() -> None:
    cfg = SynapGenesisConfig(device="cpu", pop_k=4, growth_enabled=True, sprout_max_per_cycle=8, seed=21)
    net = SynapGenesisSubstrate(cfg)
    n0 = net.n_syn
    tid = net.codec.encode_ids("c")[0]
    seal = net.run_frame_char(tid)
    added = net.maybe_sprout_synapses(seal, tid, provenance=Provenance.REAL_ENV)
    assert added > 0 and net.n_syn == n0 + added
    assert bool((net.syn_w >= 0.0).all().item())
    assert bool((net.syn_sign[n0:] == 1.0).all().item())

    # CI silence audit
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        out = net.generate_from_spikes("a cat", max_len=12, tie_mode="ttfs_tie")
        assert out["text"] == "" and out["stop_reason"] == "silent"
