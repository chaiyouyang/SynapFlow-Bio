"""Unit tests for SynapGenesis Bio 0.4.4 core invariants, B_wm immutability, EpCue capacity, fixed-budget rewiring, and anti-bypass."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from synapflow_bio.bio044 import (
    Provenance,
    SynapGenesis044Config,
    SynapGenesis044Substrate,
    build_64_entity_templates,
    eval_ridge_probe,
    exact_entity_end_index,
)

BIO044_DIR = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio044"


def test_ast_anti_bypass_scan_bio044() -> None:
    banned_substrings = (
        "ep_seq_w", "pos_basis", "w_refuse_seq", "w_ack_seq", "w_comp_",
        "slot_texts", "wm_latch_with_dedup", "u_write", "u_maint", "u_clear",
        "t_cue", "min_gen_len",
    )
    banned_calls = {"find", "upper"}
    py_files = sorted(BIO044_DIR.glob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        for tok in banned_substrings:
            assert tok not in src, f"Banned token {tok!r} in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in banned_calls, f"Banned .{node.func.attr}() in {path.name}:{node.lineno}"


def test_zero_label_signatures_on_structural_methods() -> None:
    for fn in (SynapGenesis044Substrate.rewire_fixed_budget, SynapGenesis044Substrate.autonomous_sprout_synapses):
        params = list(inspect.signature(fn).parameters.keys())
        for p in params:
            pl = p.lower()
            assert "target" not in pl and "label" not in pl and "token" not in pl, (
                f"Forbidden label-like param {p!r} on {fn.__name__}"
            )


def test_b_wm_immutability_and_zero_feedback_no_drift() -> None:
    net = SynapGenesis044Substrate(SynapGenesis044Config(device="cpu", seed=11))
    ba0 = net.b_wm_act.clone()
    bh0 = net.b_wm_hid.clone()
    w1_0 = net.w_g1.clone()
    w2_0 = net.w_g2.clone()

    tid_a, tid_b = net.codec.encode_ids("ab")
    seal = net.run_frame_char(tid_a, add_noise=False)
    net.wm_gate_step(tid_a, seal.ctx_act, mode="b_wm_3factor", explore=True)
    d_out = torch.zeros(net.vocab_size)
    d_out[tid_b] = 1.0

    # zero_feedback must not move gate weights
    net.apply_wm_3factor_feedback(d_out, mode="zero_feedback", reset_traces=False)
    assert torch.equal(net.w_g1, w1_0) and torch.equal(net.w_g2, w2_0)

    # b_wm_3factor updates gate weights while B_wm stays bit-identical
    net.apply_wm_3factor_feedback(d_out, mode="b_wm_3factor", reset_traces=True)
    assert torch.equal(net.b_wm_act, ba0) and torch.equal(net.b_wm_hid, bh0)
    assert (not torch.equal(net.w_g2, w2_0)) or (not torch.equal(net.w_g1, w1_0))


def test_ep_cue_capacity_and_no_text() -> None:
    net = SynapGenesis044Substrate(SynapGenesis044Config(device="cpu", seed=13, ep_cue_k=16, ep_cue_max=32))
    tid = net.codec.encode_ids("a")[0]
    seal = net.run_frame_char(tid, add_noise=False)
    rec = net.record_ep_cue(seal.ep_act, span_frames=2)
    assert rec.indices.dtype == np.uint16 and len(rec.indices) == 16
    assert rec.values.dtype == np.uint8 and len(rec.values) == 16
    assert rec.byte_size() <= 64
    stats = net.ep_cue_stats()
    assert stats["n_cues"] == 1 and stats["total_bytes"] <= 64
    assert 0.0 < stats["sparsity"] <= 0.05


def test_fixed_budget_rewiring_and_frozen_protection() -> None:
    net = SynapGenesis044Substrate(SynapGenesis044Config(device="cpu", seed=17, n_synapses_init=131_072))
    net.freeze_top_plastic_synapses(frac=0.30)
    frozen_mask = net.syn_m_plastic < 0.5
    w_frozen = net.syn_w[frozen_mask].clone()
    tid = net.codec.encode_ids("a")[0]
    seal = net.run_frame_char(tid, add_noise=False)

    for step, mode in enumerate(("rand_prune_rand_regrow", "low_contrib_prune_rand_regrow", "low_contrib_prune_local_err_regrow"), start=1):
        net.rewire_fixed_budget(seal, mode=mode, n_rewire=16, step_idx=step * 10, provenance=Provenance.REAL_ENV)
        assert net.n_syn == 131_072
        assert len(net.syn_w) == 131_072
        assert torch.equal(net.syn_w[frozen_mask], w_frozen)


def test_d3_delay_eval_drift_and_silence_audit() -> None:
    cfg = SynapGenesis044Config(device="cpu", seed=7, bg_noise_std=0.0, bg_drive=0.0, kappa_nmda=0.0)
    net = SynapGenesis044Substrate(cfg)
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
    net.syn_elig_ema = torch.zeros(1)
    net.syn_rare_hit = torch.zeros(1)
    net.syn_birth_step = torch.zeros(1, dtype=torch.int64)
    net.syn_m_plastic = torch.ones(1)
    net.wm_rec_enabled = False
    net._rebuild_masks()

    ext0 = torch.zeros(net.n_total); ext0[0] = 2.0
    got = []
    for t in range(6):
        net.step_one_tick(ext_current=(ext0 if t == 0 else None), add_noise=False, tick_in_frame=t)
        got.append(float(net.last_i_exc[1000].item()))
    assert got == pytest.approx([0.0, 0.0, 0.0, 2.0, 0.0, 0.0], abs=1e-6)

    net2 = SynapGenesis044Substrate(
        SynapGenesis044Config(device="cpu", use_pre_centered_elig=True, use_ff_dc_cancel=True, seed=9)
    )
    snap = net2.snapshot_full_state()
    tid = net2.codec.encode_ids("a")[0]
    with net2.eval_context():
        seal = net2.run_frame_char(tid)
        net2.apply_synapgenesis_update(seal, tid, mode="hybrid", provenance=Provenance.EVAL)
        assert net2.rewire_fixed_budget(seal, provenance=Provenance.EVAL) == 0
        assert net2.autonomous_sprout_synapses(seal, provenance=Provenance.EVAL) == 0
        net2.theta[net2.sl_char_out] = 1e6
        gs = net2.generate_from_spikes("a cat", max_len=12)
        assert gs["text"] == "" and gs["stop_reason"] == "silent"
    after = net2.snapshot_full_state()
    for k, bv in snap.items():
        av = after[k]
        if isinstance(bv, torch.Tensor):
            assert torch.equal(bv, av), f"EVAL drift on {k}"  # type: ignore[arg-type]
        else:
            assert bv == av, f"EVAL scalar drift on {k}"


def test_64_template_disjoint_split_and_exact_index() -> None:
    tr, te = build_64_entity_templates()
    assert len(tr) == 32 and len(te) == 32
    assert len({p for p, _ in tr} & {p for p, _ in te}) == 0
    assert exact_entity_end_index("a ", "cat") == 4
    assert ("a " + "cat" + " is red.")[exact_entity_end_index("a ", "cat")] == "t"

    rng = np.random.default_rng(0)
    x_tr = rng.normal(size=(40, 8)).astype(np.float32)
    y_tr = np.arange(40) % 4
    for c in range(4):
        x_tr[y_tr == c, c] += 3.0
    x_te = rng.normal(size=(40, 8)).astype(np.float32)
    y_te = np.arange(40) % 4
    for c in range(4):
        x_te[y_te == c, c] += 3.0
    res = eval_ridge_probe(x_tr, y_tr, x_te, y_te, n_classes=4)
    assert res["test_acc"] > 0.85
