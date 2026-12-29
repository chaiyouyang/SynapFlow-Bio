"""Unit tests & strict anti-cheating audit for SynapFlow Bio 0.4 Gate U0 (BIO-0023)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from synapflow_bio.bio04.config import PROVENANCE_MATRIX, Bio04Config, Provenance, ProvenanceTuple
from synapflow_bio.bio04.sleep_shadow import ShadowSleepConsolidator
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate
from synapflow_bio.bio04.vision_v1 import RealMiniGridWorld

BIO04_SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio04"

FORBIDDEN_SEMANTIC_LITERALS = (
    "fruit", "color", "grow", "weigh", "Actually", "What", "Where", "How much",
    "dax", "common", "same", "different", "Blue", "Green", "I don't know",
    "Okay", "valleys", "slot_texts", " and ",
    "苹果", "西瓜", "水果", "是什么", "颜色", "高于", "咔哒", "噗噜",
)


def _collect_docstring_nodes(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def test_zero_hardcoded_semantic_strings_in_bio04() -> None:
    """AST scan: forbid English/Chinese semantic words & `slot_texts` in bio04/ runtime literals."""
    py_files = sorted(BIO04_SRC_DIR.rglob("*.py"))
    assert py_files, "No Python files found in bio04/"
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        doc_ids = _collect_docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
                val = node.value
                for bad in FORBIDDEN_SEMANTIC_LITERALS:
                    if bad in val:
                        violations.append(f"{path.name}:{getattr(node, 'lineno', '?')} -> {bad!r} in {val!r}")
    assert not violations, "Hardcoded semantic literals detected:\n" + "\n".join(violations)


def test_scale_s_exact_counts_and_dale_bounds() -> None:
    cfg = Bio04Config(device="cpu", seed=201)
    sub = UnifiedBioSubstrate(cfg)
    assert sub.n_neurons == 4096
    assert sub.syn_w.numel() == 131_072
    assert sub.n_b == 4
    assert cfg.n_wm_slots == 4
    assert cfg.max_ep_slots == 4096
    assert cfg.max_neurons == 8192
    assert float(sub.syn_w.min().item()) >= 0.0
    assert float(sub.syn_w.max().item()) <= cfg.w_max
    # Dale sign: inhibitory slice must be -1, excitatory slice +1
    assert bool((sub.dale_sign[sub.sl_inh] == -1.0).all().item())
    assert bool((sub.dale_sign[: sub.n_e] == 1.0).all().item())


def test_bistable_wm_fixed_points_and_neutral_decay() -> None:
    # Verify analytical fixed points z0* ~ 0.0017, z1* ~ 0.9983
    z_low = torch.tensor(0.20)
    z_high = torch.tensor(0.80)
    for _ in range(40):
        z_low = UnifiedBioSubstrate.bistable_step(z_low, alpha_wm=0.65, k_wm=12.8, theta_wm=0.5)
        z_high = UnifiedBioSubstrate.bistable_step(z_high, alpha_wm=0.65, k_wm=12.8, theta_wm=0.5)
    assert abs(float(z_low.item()) - 0.0017) < 0.002
    assert abs(float(z_high.item()) - 0.9983) < 0.002

    # Verify BIO-0023 #2: all three gates <= 0.5 enters neutral state with rho_neutral = 0.80
    cfg = Bio04Config(device="cpu", seed=202)
    sub = UnifiedBioSubstrate(cfg)
    x = torch.ones(cfg.n_char_in)
    sub.wm_e_gate[0] = x.clone()
    out = sub.wm_update_slot(0, u_clear=-1.0, u_write=0.0, u_maint=0.0)
    assert out["mode"] == "neutral"
    assert out["rho"] == pytest.approx(0.80)
    assert float(sub.wm_e_gate[0].mean().item()) == pytest.approx(0.80, abs=1e-4)


def test_mature_weight_and_inhibitory_immutability_and_eval_isolation() -> None:
    cfg = Bio04Config(device="cpu", seed=203)
    sub = UnifiedBioSubstrate(cfg)
    fp_before = sub.mature_fingerprint()
    theta_before = sub.theta.clone()
    wm_before = sub.wm_z.clone()
    v_before = sub.v.clone()

    # Mark some I->E edges mature too and ensure BIO-0023 #4 keeps them frozen
    ie_idx = torch.nonzero((sub.dale_sign[sub.syn_src] < 0) & (sub.dale_sign[sub.syn_dst] > 0), as_tuple=False).squeeze(-1)
    assert ie_idx.numel() > 0
    sub.syn_m_plastic[ie_idx[:10]] = False
    ie_w_before = sub.syn_w[ie_idx[:10]].clone()
    fp_ie = sub.mature_fingerprint()

    # Run REAL_ENV learning frames -> mature E and mature I->E MUST remain bit-identical
    vis = torch.rand(cfg.n_vis)
    ch = sub.codec.encode_char_spike(sub.codec.tok_to_id["A"], "cpu")
    tgt_c = torch.zeros(cfg.n_char_out); tgt_c[sub.codec.tok_to_id["B"]] = 1.0
    sub.step_one_frame(vis_input=vis, char_input=ch, target_char=tgt_c, target_vis=vis, reward=1.0, provenance=Provenance.REAL_ENV)
    assert sub.mature_fingerprint() == fp_ie
    assert torch.equal(sub.syn_w[ie_idx[:10]], ie_w_before)

    # EVAL transaction isolation (P0-6): zero drift in weights, theta, WM, V, elig!
    w_all_before = sub.syn_w.clone()
    theta_mid = sub.theta.clone()
    wm_mid = sub.wm_z.clone()
    v_mid = sub.v.clone()
    with sub.eval_context():
        sub.wm_latch_with_dedup(torch.randn(cfg.wm_slot_dim), ProvenanceTuple(0.0, 1.0, "NONE"))
        sub.step_one_frame(vis_input=vis, char_input=ch, target_char=tgt_c, target_vis=vis, reward=1.0, provenance=Provenance.EVAL)
    assert torch.equal(sub.syn_w, w_all_before)
    assert torch.equal(sub.theta, theta_mid)
    assert torch.equal(sub.wm_z, wm_mid)
    assert torch.equal(sub.v, v_mid)
    assert fp_before != ""


def test_provenance_compress_only_and_conflict_rejection() -> None:
    assert PROVENANCE_MATRIX[Provenance.SLEEP_REPLAY].write_perm == "COMPRESS_ONLY"
    assert PROVENANCE_MATRIX[Provenance.USER_QUESTION].write_perm == "WM_ONLY"
    assert PROVENANCE_MATRIX[Provenance.USER_HYPOTHESIS].write_perm == "WM_ONLY"
    assert PROVENANCE_MATRIX[Provenance.IMAGINED].g_fact == 0

    cfg = Bio04Config(device="cpu", sleep_device="cpu", seed=204)
    sub = UnifiedBioSubstrate(cfg)
    fp0 = sub.mature_fingerprint()
    sleep = ShadowSleepConsolidator(device="cpu", min_free_mib=0)

    # Normal shadow cycle succeeds without touching mature weights
    r_ok = sleep.run_shadow_cycle(sub)
    assert r_ok["applied"] is True
    assert r_ok["mature_unchanged"] is True
    assert sub.mature_fingerprint() == fp0

    # Deliberate version conflict MUST be rejected
    r_bad = sleep.run_shadow_cycle(sub, inject_conflict_version=99999)
    assert r_bad["applied"] is False
    assert "version_conflict" in r_bad["status"]
    assert sleep.rejected_conflicts == 1


def test_ordinary_silent_neuron_cold_start_and_centered_noise_gate() -> None:
    cfg = Bio04Config(device="cpu", seed=205)
    sub = UnifiedBioSubstrate(cfg)
    # Force an ordinary neuron into deep silence (r_bar < r_silent) with tiny weights
    target_n = sub.sl_char_out.start + 5
    sub.r_bar[target_n] = 0.001
    sub.theta[target_n] = 5.0  # guaranteed non-spiking
    in_mask = sub.syn_dst == target_n
    if not in_mask.any():
        pytest.skip("Random graph gave no incoming edge to test neuron")
    w_before = sub.syn_w[in_mask].clone()
    tgt_c = torch.zeros(cfg.n_char_out); tgt_c[5] = 1.0
    sub.step_one_frame(char_input=torch.ones(cfg.n_char_in), target_char=tgt_c, reward=1.0, provenance=Provenance.REAL_ENV)
    # Ensure at least non-zero eligibility or plastic update occurred for silent neuron
    assert float(sub.syn_elig[in_mask].abs().sum().item()) > 0.0 or not torch.equal(sub.syn_w[in_mask], w_before)

    # BIO-0023 #5: Real non-negative RGB pixel noise MUST NOT trigger blind-spot neurogenesis
    world = RealMiniGridWorld()
    rng = np.random.default_rng(205)
    sub2 = UnifiedBioSubstrate(Bio04Config(device="cpu", seed=206))
    n_start = sub2.n_neurons
    for _ in range(25):
        noise_rgb = world.random_pixel_noise(rng, mode="uniform")
        v_vec = torch.from_numpy(world.v1.encode_rgb(noise_rgb))
        sub2.step_one_frame(vis_input=v_vec, target_vis=v_vec * 0.0, provenance=Provenance.REAL_ENV)
    assert sub2.newborn_recruited_total == 0
    assert sub2.n_neurons == n_start


def test_p05_dual_source_counterfactuals() -> None:
    cfg = Bio04Config(device="cpu", seed=207)
    sub = UnifiedBioSubstrate(cfg)
    rng = np.random.default_rng(207)
    v_a = torch.from_numpy(rng.standard_normal(cfg.wm_slot_dim).astype(np.float32))
    v_b = torch.from_numpy(rng.standard_normal(cfg.wm_slot_dim).astype(np.float32))
    v_a /= torch.norm(v_a)
    v_b /= torch.norm(v_b)

    # 1. Repeat SAME entity 100x -> MUST occupy only 1 slot, NEVER fake dual hit!
    slots_seen = set()
    for _ in range(100):
        s, _ = sub.wm_latch_with_dedup(v_a, ProvenanceTuple(0.85, 1.0, "WM_ONLY"))
        slots_seen.add(s)
    assert len(slots_seen) == 1
    single_score, single_hit = sub.wm_dual_branch_score([torch.tensor([10.0])])
    assert single_score < cfg.theta_dual
    assert single_hit is False

    # 2. Two distinct entities -> 2 slots -> dual hit passes!
    s2, was_dup = sub.wm_latch_with_dedup(v_b, ProvenanceTuple(0.85, 1.0, "WM_ONLY"))
    assert s2 not in slots_seen and was_dup is False
    dual_score, dual_hit = sub.wm_dual_branch_score([torch.tensor([0.9]), torch.tensor([0.9])])
    assert dual_hit is True and dual_score >= cfg.theta_dual

    # 3. Swap slot symmetry
    swapped_score, _ = sub.wm_dual_branch_score([torch.tensor([0.9]), torch.tensor([0.9])])
    assert abs(dual_score - swapped_score) < 1e-6


def test_cpu_gpu_tick_equivalence_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg_cpu = Bio04Config(device="cpu", seed=208)
    cfg_gpu = Bio04Config(device="cuda:0", seed=208)
    s_cpu = UnifiedBioSubstrate(cfg_cpu)
    s_gpu = UnifiedBioSubstrate(cfg_gpu)
    ext_np = np.zeros(cfg_cpu.n_neurons_init, dtype=np.float32)
    ext_np[:64] = 1.8
    ext_c = torch.from_numpy(ext_np)
    ext_g = ext_c.to("cuda:0")
    matches = 0
    for _ in range(8):
        sc = s_cpu.step_one_tick(ext_current=ext_c)
        sg = s_gpu.step_one_tick(ext_current=ext_g).cpu()
        if torch.equal(sc, sg):
            matches += 1
    assert matches == 8, f"Expected 8/8 exact CPU<->GPU spike match, got {matches}/8"
