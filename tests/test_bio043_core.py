"""Unit tests for SynapGenesis Bio 0.4.3 core invariants, autonomous growth signature, and anti-bypass."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from synapflow_bio.bio043 import (
    Provenance,
    SynapGenesis043Config,
    SynapGenesis043Substrate,
    compute_repr_metrics,
)

BIO043_DIR = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio043"


def test_ast_anti_bypass_scan_bio043() -> None:
    banned_substrings = (
        "ep_seq_w", "pos_basis", "w_refuse_seq", "w_ack_seq", "w_comp_",
        "slot_texts", "wm_latch_with_dedup", "u_write", "u_maint", "u_clear",
        "t_cue", "min_gen_len",
    )
    banned_calls = {"find", "upper"}
    py_files = sorted(BIO043_DIR.glob("*.py"))
    assert len(py_files) >= 4
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        for tok in banned_substrings:
            assert tok not in src, f"Banned token {tok!r} in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in banned_calls, f"Banned .{node.func.attr}() in {path.name}:{node.lineno}"


def test_autonomous_sprout_has_zero_target_label_param() -> None:
    """BIO-D18 #4: Group E autonomous sprouting MUST NOT accept any target/label argument."""
    sig = inspect.signature(SynapGenesis043Substrate.autonomous_sprout_synapses)
    params = list(sig.parameters.keys())
    for p in params:
        pl = p.lower()
        assert "target" not in pl and "label" not in pl and "token" not in pl, (
            f"Forbidden label-like param {p!r} on autonomous_sprout_synapses"
        )
    assert params == ["self", "seal", "provenance"]


def test_exact_4096_and_group_b_synapse_counts() -> None:
    n_a = SynapGenesis043Substrate(SynapGenesis043Config(device="cpu", n_synapses_init=131_072, seed=1))
    assert n_a.n_total == 4096 and n_a.n_syn == 131_072 and n_a.n_inh == 820
    n_b = SynapGenesis043Substrate(SynapGenesis043Config(device="cpu", n_synapses_init=133_760, seed=1))
    assert n_b.n_total == 4096 and n_b.n_syn == 133_760 and n_b.n_inh == 820


def test_d3_delay_eval_drift_and_silence_audit() -> None:
    cfg = SynapGenesis043Config(device="cpu", seed=7, bg_noise_std=0.0, bg_drive=0.0, kappa_nmda=0.0)
    net = SynapGenesis043Substrate(cfg)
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

    ext0 = torch.zeros(net.n_total); ext0[0] = 2.0
    got = []
    for t in range(6):
        net.step_one_tick(ext_current=(ext0 if t == 0 else None), add_noise=False, tick_in_frame=t)
        got.append(float(net.last_i_exc[1000].item()))
    assert got == pytest.approx([0.0, 0.0, 0.0, 2.0, 0.0, 0.0], abs=1e-6)

    net2 = SynapGenesis043Substrate(SynapGenesis043Config(device="cpu", use_ctx_decorr=True, use_ctx_sparse_comp=True, use_ctx_fast_slow=True, seed=9))
    snap = net2.snapshot_full_state()
    tid = net2.codec.encode_ids("a")[0]
    with net2.eval_context():
        seal = net2.run_frame_char(tid)
        net2.apply_synapgenesis_update(seal, tid, mode="hybrid", provenance=Provenance.EVAL)
        assert net2.autonomous_sprout_synapses(seal, provenance=Provenance.EVAL) == 0
        net2.apply_gate_reward(1.0)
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


def test_freeze_top_plastic_synapses_locks_e_and_i() -> None:
    net = SynapGenesis043Substrate(SynapGenesis043Config(device="cpu", seed=19))
    frozen = net.freeze_top_plastic_synapses(frac=0.40)
    assert frozen > 0
    mask_f = net.syn_m_plastic < 0.5
    assert bool((mask_f & net.syn_is_exc).any().item())
    assert bool((mask_f & (~net.syn_is_exc)).any().item())
    w_before = net.syn_w.clone()
    tid_a, tid_b = net.codec.encode_ids("ab")
    for _ in range(5):
        seal = net.run_frame_char(tid_a, add_noise=False)
        net.apply_synapgenesis_update(seal, tid_b, mode="hybrid", provenance=Provenance.REAL_ENV)
    assert torch.equal(net.syn_w[mask_f], w_before[mask_f])
    assert bool((net.syn_w >= 0.0).all().item())


def test_repr_metrics_centered_vs_raw() -> None:
    # Identical large DC offset + orthogonal residuals => raw_cos high, centered_cos ~ 0
    dc = np.ones((4, 16), dtype=np.float32) * 10.0
    res = np.eye(4, 16, dtype=np.float32)
    m = compute_repr_metrics(dc + res, labels=["a", "a", "b", "b"])
    assert m["raw_cos"] > 0.99
    assert m["centered_cos"] < 0.0
    assert m["eff_rank"] > 2.5
