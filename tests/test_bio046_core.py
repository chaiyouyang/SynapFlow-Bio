"""Unit tests for SynapGenesis Bio 0.4.6: P_ep zero-spike hard guard, 2x2 WM policy x content, learnable alpha_wm, region-adaptive b_R, zero EVAL drift, and BPC / n-gram baselines."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from synapflow_bio.bio046 import (
    Provenance,
    REGION_NAMES,
    SynapGenesis046Config,
    SynapGenesis046Substrate,
    evaluate_ep_separability,
    ngram_baseline_bpc,
)

BIO046_DIR = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio046"


def test_ast_anti_bypass_scan_bio046() -> None:
    banned_substrings = (
        "ep_seq_w", "pos_basis", "w_refuse_seq", "w_ack_seq", "w_comp_",
        "slot_texts", "wm_latch_with_dedup", "u_write", "u_maint", "u_clear",
        "t_cue", "min_gen_len",
    )
    banned_calls = {"find", "upper"}
    py_files = sorted(BIO046_DIR.glob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        for tok in banned_substrings:
            assert tok not in src, f"Banned token {tok!r} in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in banned_calls, f"Banned .{node.func.attr}() in {path.name}:{node.lineno}"


def test_exact_scale_s_budget_and_ep_direct_conservation() -> None:
    for ep_dir in (0, 2048):
        cfg = SynapGenesis046Config(device="cpu", seed=11, ep_direct_synapses=ep_dir)
        net = SynapGenesis046Substrate(cfg)
        rep = net.parameter_budget_report()
        assert rep["n_neurons"] == 4096
        assert rep["n_synapses"] == 131_072
        assert rep["ep_direct_synapses"] == ep_dir
        is_c2e = ((net.syn_src >= net.sl_char_in.start) & (net.syn_src < net.sl_char_in.stop) & (net.syn_dst >= net.sl_ep.start) & (net.syn_dst < net.sl_ep.stop))
        assert int(is_c2e.sum().item()) == ep_dir


def test_ep_zero_spike_hard_rejection_and_separability_guard() -> None:
    net = SynapGenesis046Substrate(SynapGenesis046Config(device="cpu", seed=13))
    zero_ep = torch.zeros(net.cfg.n_ep_pop, dtype=torch.float32)
    rec, ok = net.record_ep_cue(zero_ep, encode_mode="raw_topk")
    assert rec is None and (not ok)
    assert net.ep_silent_rejects == 1

    # Low coverage (< 0.90) must return INVALID_SILENT_ENCODING with None cosine/rank
    sep_bad = evaluate_ep_separability([None, None, None], [0, 1, 2], n_ep_pop=512, min_valid_coverage=0.90)
    assert sep_bad["status"] == "INVALID_SILENT_ENCODING"
    assert not sep_bad["valid"]
    assert sep_bad["pairwise_cos_diff"] is None
    assert sep_bad["effective_rank"] is None

    # Valid distinct cues pass cleanly
    ep1 = torch.zeros(net.cfg.n_ep_pop); ep1[:16] = 1.0
    ep2 = torch.zeros(net.cfg.n_ep_pop); ep2[32:48] = 1.0
    r1, ok1 = net.record_ep_cue(ep1, encode_mode="raw_topk")
    r2, ok2 = net.record_ep_cue(ep2, encode_mode="raw_topk")
    r3, ok3 = net.record_ep_cue(ep1, encode_mode="raw_topk")
    r4, ok4 = net.record_ep_cue(ep2, encode_mode="raw_topk")
    assert ok1 and ok2 and ok3 and ok4
    sep_ok = evaluate_ep_separability([r1, r2, r3, r4], [0, 1, 0, 1], n_ep_pop=512, min_valid_coverage=0.90)
    assert sep_ok["status"] == "VALID"
    assert sep_ok["valid"]
    assert sep_ok["same_item_repeat_cos"] == pytest.approx(1.0, abs=1e-4)
    assert sep_ok["pairwise_cos_diff"] == pytest.approx(0.0, abs=1e-4)


def test_decoupled_2x2_wm_policy_by_content_routing() -> None:
    tid_a = 10
    for pol in ("ideal_gate", "soft_gated_decay"):
        n_int = SynapGenesis046Substrate(SynapGenesis046Config(device="cpu", seed=21, wm_policy_mode=pol, wm_content_mode="internal_repr"))
        n_chr = SynapGenesis046Substrate(SynapGenesis046Config(device="cpu", seed=21, wm_policy_mode=pol, wm_content_mode="char_code_diag"))
        n_int.step_frame_with_wm(tid_a, add_noise=False, oracle_action=1)
        n_chr.step_frame_with_wm(tid_a, add_noise=False, oracle_action=1)
        assert not torch.allclose(n_int.wm_state, n_chr.wm_state)
        assert float(n_chr.wm_state.abs().sum().item()) > 0.0


def test_learnable_alpha_wm_resets_counters_and_zero_evolving() -> None:
    # zero_evolving forces effective alpha=0.0 while wm_state still evolves
    nz = SynapGenesis046Substrate(SynapGenesis046Config(device="cpu", seed=31, wm_gain_mode="zero_evolving"))
    tid = nz.codec.encode_ids("c")[0]
    nz.step_frame_with_wm(tid, add_noise=False)
    assert nz._effective_wm_alpha() == 0.0
    assert nz.i_wm_rms_last == 0.0
    assert float(nz.wm_state.abs().sum().item()) > 0.0

    # Learnable alpha_wm: refractory/spike reset + clear_wm_slot reset + separate telemetry counters
    nl = SynapGenesis046Substrate(SynapGenesis046Config(device="cpu", seed=31, wm_gain_mode="learnable", wm_alpha_init=0.0, eta_wm_alpha=0.5))
    nl.wm_state.fill_(1.0)
    nl.z_alpha.fill_(0.5)
    nl.ref_cnt[nl.sl_wm] = 1
    nl.step_one_tick(add_noise=False)
    # Refractory period zeroes z_alpha
    assert float(nl.z_alpha.abs().sum().item()) == 0.0

    nl.ref_cnt[nl.sl_wm] = 0
    nl.z_alpha.fill_(1.0)
    nl.e_alpha.fill_(1.0)
    nl.clear_wm_slot(0)
    assert float(nl.z_alpha[:128].abs().sum().item()) == 0.0
    assert float(nl.z_alpha[128:].abs().sum().item()) > 0.0

    # Drive update with non-zero e_alpha snapshot -> separate counters work
    seal = nl.step_frame_with_wm(tid, add_noise=False)
    seal.e_alpha_snap.fill_(1.0)
    nl.apply_synapgenesis_update(seal, tid, mode="hybrid", provenance=Provenance.REAL_ENV)
    assert nl.wm_alpha_first_nonzero_step is not None
    # Verify bounds [0, wm_alpha_max]
    assert 0.0 <= float(nl.wm_alpha.item()) <= nl.cfg.wm_alpha_max


def test_region_adaptive_bg_theta_independence_and_zero_eval_drift() -> None:
    cfg = SynapGenesis046Config(
        device="cpu", seed=41, region_bg_mode="region_adaptive",
        adapt_char_out_bg=False, use_theta_homeo=False, eta_b=0.05, b_max=0.20,
    )
    net = SynapGenesis046Substrate(cfg)
    theta0 = net.theta.clone()
    tid = net.codec.encode_ids("a")[0]
    for _ in range(5):
        seal = net.step_frame_with_wm(tid, add_noise=False)
        net.apply_synapgenesis_update(seal, tid, provenance=Provenance.REAL_ENV)
    # theta unchanged because use_theta_homeo=False
    assert torch.equal(net.theta, theta0)
    # P_char_out bg unchanged because adapt_char_out_bg=False
    assert float(net.region_b[4].item()) == 0.0
    # At least one silent internal region increased its b_R
    assert float(net.region_b[:4].max().item()) > 0.0
    # Zero drift during eval_context()
    snap = net.snapshot_full_state()
    with net.eval_context():
        s_ev = net.step_frame_with_wm(tid, add_noise=False)
        net.apply_synapgenesis_update(s_ev, tid, provenance=Provenance.EVAL)
        net.generate_from_spikes("a ", max_len=6)
    after = net.snapshot_full_state()
    for k, bv in snap.items():
        av = after[k]
        if isinstance(bv, torch.Tensor):
            assert torch.equal(bv, av), f"EVAL drift on {k}"  # type: ignore[arg-type]
        elif isinstance(bv, np.ndarray):
            assert np.array_equal(bv, av), f"EVAL numpy drift on {k}"  # type: ignore[arg-type]
        else:
            assert bv == av, f"EVAL scalar drift on {k}"
    rdiag = net.region_diagnostics()
    assert set(rdiag.keys()) == set(REGION_NAMES)


def test_bpc_ngram_baselines_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    ng = ngram_baseline_bpc("ababababa" * 20, "ababab", vocab_size=101, alpha=0.5)
    assert ng["trigram"]["bpc"] < ng["unigram"]["bpc"]
    assert ng["bigram"]["acc"] > 0.8

    net = SynapGenesis046Substrate(SynapGenesis046Config(device="cpu", seed=51, region_bg_mode="region_adaptive"))
    net.region_b.fill_(0.07)
    ckpt = tmp_path / "ckpt.pt"
    net.save_checkpoint(ckpt)
    net2 = SynapGenesis046Substrate(SynapGenesis046Config(device="cpu", seed=52))
    net2.load_checkpoint(ckpt)
    assert float(net2.region_b[0].item()) == pytest.approx(0.07, abs=1e-6)
    assert torch.allclose(net.syn_w, net2.syn_w, atol=2e-3)
