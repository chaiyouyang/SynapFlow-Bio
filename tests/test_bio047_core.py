"""Mandatory Stage 0 unit tests & CI guards for SynapGenesis Bio 0.4.7 (BIO-0046 / BIO-0047)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from synapflow_bio.bio047 import (
    SET_ADDED,
    SET_ANCHOR,
    SET_UPD_NEW,
    SET_UPD_OLD,
    SynapGenesis047Config,
    SynapGenesis047Substrate,
    cosine_lr_scale,
    generate_fast_binding_scenarios,
    ngram_baseline_bpc,
    score_2afc_from_counts,
    validate_four_set_disjointness,
)


def _device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def test_bio047_ast_no_bptt_or_pretrained() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio047"
    banned = {"backward", "autograd", "transformers", "AutoModel", "Adam", "AdamW", "SGD"}
    for py in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in banned, f"Banned import {a.name} in {py.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned, f"Banned import {node.module} in {py.name}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != "backward", f"Forbidden .backward() in {py.name}"


def test_bio047_four_set_disjointness_guard() -> None:
    rep = validate_four_set_disjointness(SET_ANCHOR, SET_UPD_OLD, SET_UPD_NEW, SET_ADDED)
    assert rep == {"n_anchor": 5, "n_upd_old": 5, "n_upd_new": 5, "n_added": 5}
    # Verify corrupted overlapping set is rejected immediately
    bad_upd_old = [("bax ", "white")] + SET_UPD_OLD[1:]
    with pytest.raises(AssertionError):
        validate_four_set_disjointness(SET_ANCHOR, bad_upd_old, SET_UPD_NEW, SET_ADDED)


def test_bio047_scale_s_and_fast_mask_budget() -> None:
    cfg = SynapGenesis047Config(seed=201, device=_device(), fast_hebbian_mode="delayed", fast_hebbian_scope="c2o_only")
    net = SynapGenesis047Substrate(cfg)
    assert net.n_total == 4096
    assert net.n_syn == 131_072
    rep = net.fast_memory_budget_report()
    assert rep["n_c2o_synapses"] == 24_240, f"Expected exact 24,240 c2o synapses, got {rep['n_c2o_synapses']}"
    assert rep["n_fast_synapses"] == 24_240
    assert rep["extra_vram_bytes"] > 0

    net_rc = SynapGenesis047Substrate(SynapGenesis047Config(seed=201, device=_device(), fast_hebbian_mode="delayed", fast_hebbian_scope="ctx_rec_plus_c2o"))
    rep_rc = net_rc.fast_memory_budget_report()
    assert rep_rc["n_fast_synapses"] == rep_rc["n_c2o_synapses"] + rep_rc["n_ctx_rec_synapses"]
    assert rep_rc["n_fast_synapses"] > 24_240


def test_bio047_fast_hebbian_dale_immutability_and_modes() -> None:
    cfg = SynapGenesis047Config(seed=201, device=_device(), fast_hebbian_mode="delayed", fast_hebbian_scope="c2o_only", fast_write_phase="input_only", eta_h=0.8)
    net = SynapGenesis047Substrate(cfg)
    w_long_orig = net.syn_w.clone()

    ids = net.codec.encode_ids("Dax is red.")
    for pos, tid in enumerate(ids):
        net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, sample_idx=0, step_idx=pos, allow_fast_write=True, is_gen_step=False, freeze_r_bar_fast=True)

    # W_long must stay strictly bit-exact untouched
    assert torch.equal(net.syn_w, w_long_orig), "Fast Hebbian mutated W_long!"
    # Fast H must be nonzero after input frames
    assert float(net.fast_h.abs().max().item()) > 0.0
    # Effective weights must preserve bounds [0, w_max] and Dale sign
    w_eff = net._compute_effective_weights()
    assert float(w_eff.min().item()) >= 0.0
    assert float(w_eff.max().item()) <= cfg.w_max
    assert torch.all((w_eff * net.syn_sign)[net.syn_is_exc] >= 0.0)
    assert torch.all((w_eff * net.syn_sign)[~net.syn_is_exc] <= 0.0)

    # input_only write phase must NOT write during generation steps
    wc_before = net.fast_write_count
    h_before = net.fast_h.clone()
    net.step_frame_with_wm(ids[0], wm_policy_mode="no_wm", add_noise=False, allow_fast_write=True, is_gen_step=True, freeze_r_bar_fast=True)
    assert net.fast_write_count == wc_before
    assert torch.equal(net.fast_h, h_before)

    # reset_fast_memory clears fast_h and z_fast_pre
    net.reset_fast_memory()
    assert float(net.fast_h.abs().sum().item()) == 0.0
    assert float(net.z_fast_pre.abs().sum().item()) == 0.0

    # eval_context must leave zero drift on fast_h and syn_w
    net.step_frame_with_wm(ids[0], wm_policy_mode="no_wm", add_noise=False, allow_fast_write=True)
    snap_h = net.fast_h.clone()
    snap_w = net.syn_w.clone()
    with net.eval_context():
        net.step_frame_with_wm(ids[1], wm_policy_mode="no_wm", add_noise=False, allow_fast_write=True)
    assert torch.equal(net.fast_h, snap_h)
    assert torch.equal(net.syn_w, snap_w)


def test_bio047_shuffled_and_frozen_random_controls() -> None:
    net_sh = SynapGenesis047Substrate(SynapGenesis047Config(seed=201, device=_device(), fast_hebbian_mode="shuffled_pretrace", eta_h=0.8))
    ids = net_sh.codec.encode_ids("Dax is red.")
    for pos, tid in enumerate(ids[:4]):
        net_sh.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, step_idx=pos, allow_fast_write=True)
    assert net_sh.fast_write_count == 4
    assert float(net_sh.fast_h.abs().max().item()) > 0.0

    net_fr = SynapGenesis047Substrate(SynapGenesis047Config(seed=201, device=_device(), fast_hebbian_mode="frozen_random", frozen_random_h_rms=0.15))
    h0 = net_fr.fast_h.clone()
    assert abs(float(torch.sqrt((h0 * h0).mean()).item()) - 0.15) < 0.02
    net_fr.step_frame_with_wm(ids[0], wm_policy_mode="no_wm", add_noise=False, allow_fast_write=True)
    assert torch.equal(net_fr.fast_h, h0)


def test_bio047_causal_ctx_live_state_swap() -> None:
    net = SynapGenesis047Substrate(SynapGenesis047Config(seed=201, device=_device(), fast_hebbian_mode="off"))
    net.reset_dynamics(reset_wm=True)
    for pos, tid in enumerate(net.codec.encode_ids("a cat")):
        net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, step_idx=pos)
    st_cat = net.capture_ctx_live_state()

    net.reset_dynamics(reset_wm=True)
    for pos, tid in enumerate(net.codec.encode_ids("a dog")):
        net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, step_idx=pos)
    st_dog = net.capture_ctx_live_state()
    assert not torch.equal(st_cat["spike_hist"], st_dog["spike_hist"])  # type: ignore[arg-type]

    # Overwrite live P_ctx with cat state and assert exact live buffer injection
    net.inject_ctx_live_state(st_cat)
    assert torch.equal(net.v[net.sl_ctx], st_cat["v"])  # type: ignore[arg-type]
    assert torch.equal(net.spike_hist[:, net.sl_ctx], st_cat["spike_hist"])  # type: ignore[arg-type]


def test_bio047_multistep_sleep_zero_cache_and_2afc_helpers() -> None:
    net = SynapGenesis047Substrate(SynapGenesis047Config(seed=201, device=_device(), ep_extra_bg=0.06, sleep_min_margin=0.1))
    # Produce a real valid P_ep cue
    for pos, tid in enumerate(net.codec.encode_ids("bax red")):
        seal = net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, step_idx=pos)
    rec, ok = net.record_ep_cue(seal.ep_act)
    assert ok and rec is not None
    # Verify cue has no ASCII/target strings
    assert set(rec.__dict__.keys()) == {"indices", "values", "span_frames"}

    ep1 = net.run_multistep_sleep_episode("endogenous_cued", k_steps=1, cue_idx=0, consolidate=False)
    ep6 = net.run_multistep_sleep_episode("endogenous_cued", k_steps=6, cue_idx=0, consolidate=False)
    assert 1 == int(ep1["actual_steps"])  # type: ignore[arg-type]
    assert 1 <= int(ep6["actual_steps"]) <= 6  # type: ignore[arg-type]

    # 2AFC helper
    counts = np.zeros(101, dtype=np.float32)
    counts[10] = 5.0
    counts[20] = 2.0
    r = score_2afc_from_counts(counts, id_target=10, id_foil=20)
    assert r["correct"] is True and r["margin"] == 3.0
    counts[20] = 5.0
    rt = score_2afc_from_counts(counts, id_target=10, id_foil=20)
    assert rt["is_tie"] is True and rt["soft_acc"] == 0.5

    # Cosine LR scale
    assert abs(cosine_lr_scale(0, 100, min_ratio=0.2) - 1.0) < 1e-6
    assert abs(cosine_lr_scale(99, 100, min_ratio=0.2) - 0.2) < 1e-6

    # 200-scenario generator balance check
    sc = generate_fast_binding_scenarios(n_scenarios=200, seed=4700)
    assert len(sc) == 200
    n_std = sum(1 for x in sc if x.kind == "standard")
    n_swp = sum(1 for x in sc if x.kind == "swapped")
    n_cor = sum(1 for x in sc if x.kind == "correction")
    n_unr = sum(1 for x in sc if x.kind == "unrelated_ret")
    assert (n_std, n_swp, n_cor, n_unr) == (80, 80, 20, 20)
    rec_rate = sum(1 for x in sc[:160] if x.query_is_recent) / 160.0
    assert abs(rec_rate - 0.5) < 1e-6

    # n-gram helper
    ng = ngram_baseline_bpc("ababababa", "abab")
    assert set(ng.keys()) == {"unigram", "bigram", "trigram"}
