"""Unit tests for SynapGenesis Bio 0.4.5: P0-B 5 mandatory WM CI guards, soft-leak gated decay, 4 slots, EpCue, and bounded CIs."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from synapflow_bio.bio045 import (
    Provenance,
    SynapGenesis045Config,
    SynapGenesis045Substrate,
    build_disjoint_prefix_suffix_templates,
    cluster_bootstrap_ci,
    make_pos_tie_rng,
    wilson_ci,
)

BIO045_DIR = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio045"


def test_ast_anti_bypass_scan_bio045() -> None:
    banned_substrings = (
        "ep_seq_w", "pos_basis", "w_refuse_seq", "w_ack_seq", "w_comp_",
        "slot_texts", "wm_latch_with_dedup", "u_write", "u_maint", "u_clear",
        "t_cue", "min_gen_len",
    )
    banned_calls = {"find", "upper"}
    py_files = sorted(BIO045_DIR.glob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        for tok in banned_substrings:
            assert tok not in src, f"Banned token {tok!r} in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in banned_calls, f"Banned .{node.func.attr}() in {path.name}:{node.lineno}"


def test_p0b_five_mandatory_wm_ci_guards() -> None:
    cfg = SynapGenesis045Config(device="cpu", seed=201, wm_arch="indep_4x128", wm_mode="soft_gated_decay")
    net = SynapGenesis045Substrate(cfg)
    assert net.n_total == 4096 and net.n_syn == 131_072

    # (1) Gate calls == exact prompt + generated frames & (2) effective writes > 0 & (3) per-slot state change
    net.reset_wm_telemetry()
    out = net.generate_from_spikes("a cat", max_len=6, add_noise=False, sample_idx=3)
    expected_calls = len("a cat") + int(out["total_gen_steps"])
    # Last generated step that hits EOS/silent does not feed back another char
    assert expected_calls - 1 <= int(out["wm_gate_calls"]) <= expected_calls + 1
    assert int(out["wm_effective_writes"]) > 0

    # (3b) Independent 4x128 slots actually diverge (not broadcast repeat!)
    net.reset_dynamics(reset_wm=True)
    for idx, tid in enumerate(net.codec.encode_ids("a cat")):
        net.step_frame_with_wm(tid, wm_mode="soft_gated_decay", add_noise=False, sample_idx=0, step_idx=idx)
    sm = net.wm_state.view(4, 128)
    assert float(torch.linalg.vector_norm(sm[0] - sm[1]).item()) > 1e-4
    diag = net.slot_diagnostics()
    assert len(diag["slot_utilization"]) == 4

    # (4) Causal gate-to-output impact: changing WM state shifts P_wm and P_char_out spikes
    tid_q = net.codec.encode_ids(" ")[0]
    with net.eval_context():
        net.wm_state.fill_(1.2)
        s_on = net.step_frame_with_wm(tid_q, wm_mode="soft_gated_decay", add_noise=False, sample_idx=9, step_idx=0)
    with net.eval_context():
        net.wm_rec_enabled = False
        s_off = net.step_frame_with_wm(tid_q, wm_mode="no_wm", add_noise=False, sample_idx=9, step_idx=0)
    assert float(s_on.wm_act.sum().item()) > float(s_off.wm_act.sum().item())
    assert not torch.equal(s_on.out_counts, s_off.out_counts)

    # (5) Position-indexed RNG no-op ablation produces 100% identical output
    g1 = net.generate_from_spikes("a cat", max_len=10, add_noise=False, sample_idx=5)
    with net.eval_context():
        # no-op mask (all ones)
        net.syn_m_plastic.fill_(1.0)
        g2 = net.generate_from_spikes("a cat", max_len=10, add_noise=False, sample_idx=5)
    assert g1["text"] == g2["text"] and g1["stop_reason"] == g2["stop_reason"]
    r1 = make_pos_tie_rng(201, 5, 2).integers(0, 100)
    r2 = make_pos_tie_rng(201, 5, 2).integers(0, 100)
    assert r1 == r2


def test_soft_gated_decay_vs_fixed_decay_math_and_b_wm_immutability() -> None:
    cfg_g = SynapGenesis045Config(device="cpu", seed=17, wm_arch="indep_4x128", wm_mode="soft_gated_decay", gate_init_bias=10.0)
    cfg_f = SynapGenesis045Config(device="cpu", seed=17, wm_arch="indep_4x128", wm_mode="soft_fixed_decay", gate_init_bias=10.0)
    ng = SynapGenesis045Substrate(cfg_g)
    nf = SynapGenesis045Substrate(cfg_f)
    b0 = ng.b_wm_soft.clone()

    # Pre-seed identical non-zero eligibility trace; with g_t ~ 1.0, gated decay wipes old trace!
    ng.e_g_soft.fill_(1.0)
    nf.e_g_soft.fill_(1.0)
    tid = ng.codec.encode_ids("a")[0]
    sg = ng.step_frame_with_wm(tid, wm_mode="soft_gated_decay", add_noise=False)
    sf = nf.step_frame_with_wm(tid, wm_mode="soft_fixed_decay", add_noise=False)
    assert float(sg.e_g_soft_snap.abs().mean().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(ng.e_g_soft.abs().mean().item()) < 0.01
    assert float(nf.e_g_soft.abs().mean().item()) > 0.85

    ng.apply_synapgenesis_update(sg, tid, wm_mode="soft_gated_decay", update_wm_gate=True)
    assert torch.equal(ng.b_wm_soft, b0)


def test_slot_architectures_clear_swap_and_budget() -> None:
    for arch, exp_dim in (("shared_1x128", 128), ("single_1x512", 512), ("indep_4x128", 512), ("indep_4x128_comp_write", 512), ("indep_4x128_comp_read", 512)):
        net = SynapGenesis045Substrate(SynapGenesis045Config(device="cpu", seed=3, wm_arch=arch))
        rep = net.parameter_budget_report()
        assert rep["n_neurons"] == 4096 and rep["n_synapses"] == 131_072
        assert rep["wm_state_floats"] == exp_dim
        tid = net.codec.encode_ids("c")[0]
        net.step_frame_with_wm(tid, add_noise=False)
        if arch.startswith("indep_4x128"):
            s0_before = net.wm_state[:128].clone()
            s1_before = net.wm_state[128:256].clone()
            net.swap_wm_slots(0, 1)
            assert torch.equal(net.wm_state[:128], s1_before) and torch.equal(net.wm_state[128:256], s0_before)
            net.clear_wm_slot(0)
            assert float(net.wm_state[:128].abs().max().item()) == 0.0


def test_ep_cue_modes_byte_cap_and_bounded_cis() -> None:
    net = SynapGenesis045Substrate(SynapGenesis045Config(device="cpu", seed=5))
    tid = net.codec.encode_ids("d")[0]
    seal = net.step_frame_with_wm(tid, add_noise=False)
    for em in ("raw_topk", "centered_topk", "local_comp_sparse"):
        rec = net.record_ep_cue(seal.ep_act, encode_mode=em)
        assert rec.byte_size() <= 64 and rec.indices.dtype == np.uint16 and rec.values.dtype == np.uint8

    w = wilson_ci(0, 10)
    assert 0.0 <= w[0] <= w[1] <= 1.0
    b = cluster_bootstrap_ci([0.0, 0.0, 0.0, 0.5, 0.0], clamp_unit=True)
    assert 0.0 <= b[0] <= b[1] <= 1.0
    tr, te = build_disjoint_prefix_suffix_templates()
    assert len(tr) == 128 and len(te) == 128
    assert len({p for p, _ in tr} & {p for p, _ in te}) == 0
    assert len({s for _, s in tr} & {s for _, s in te}) == 0


def test_d3_delay_eval_drift_and_silence_audit() -> None:
    cfg = SynapGenesis045Config(device="cpu", seed=7, bg_noise_std=0.0, bg_drive=0.0, kappa_nmda=0.0)
    net = SynapGenesis045Substrate(cfg)
    net.reset_dynamics(reset_wm=True)
    net.syn_src = torch.tensor([0], dtype=torch.long)
    net.syn_dst = torch.tensor([1000], dtype=torch.long)
    net.syn_delay = torch.tensor([3], dtype=torch.long)
    net.syn_sign = torch.tensor([1.0], dtype=torch.float32)
    net.syn_is_exc = torch.tensor([True], dtype=torch.bool)
    net.syn_w = torch.tensor([2.0], dtype=torch.float32)
    net.syn_z_pre = torch.zeros(1)
    net.syn_z_pre_bar = torch.zeros(1)
    net.syn_elig = torch.zeros(1)
    net.syn_m_plastic = torch.ones(1)
    net.wm_rec_enabled = False
    net._rebuild_masks()
    ext0 = torch.zeros(net.n_total); ext0[0] = 2.0
    got = []
    for t in range(6):
        net.step_one_tick(ext_current=(ext0 if t == 0 else None), add_noise=False, tick_in_frame=t)
        got.append(float(net.last_i_exc[1000].item()))
    assert got == pytest.approx([0.0, 0.0, 0.0, 2.0, 0.0, 0.0], abs=1e-6)

    net2 = SynapGenesis045Substrate(SynapGenesis045Config(device="cpu", seed=9, bg_drive=0.0))
    snap = net2.snapshot_full_state()
    tid = net2.codec.encode_ids("a")[0]
    with net2.eval_context():
        seal = net2.step_frame_with_wm(tid)
        net2.apply_synapgenesis_update(seal, tid, provenance=Provenance.EVAL)
        net2.theta[net2.sl_char_out] = 1e6
        gs = net2.generate_from_spikes("a cat", max_len=10)
        assert gs["text"] == "" and gs["stop_reason"] == "silent"
    after = net2.snapshot_full_state()
    for k, bv in snap.items():
        av = after[k]
        if isinstance(bv, torch.Tensor):
            assert torch.equal(bv, av), f"EVAL drift on {k}"  # type: ignore[arg-type]
        elif isinstance(bv, np.ndarray):
            assert np.array_equal(bv, av), f"EVAL numpy drift on {k}"  # type: ignore[arg-type]
        else:
            assert bv == av, f"EVAL scalar drift on {k}"
