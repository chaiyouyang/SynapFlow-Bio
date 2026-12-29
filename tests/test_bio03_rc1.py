"""Comprehensive unit tests for SynapFlow Bio 0.3 RC1 (all 7 P0 revisions)."""

from __future__ import annotations

import pathlib

import numpy as np
import torch

from synapflow_bio.bio03.config import Bio03Config
from synapflow_bio.bio03.kernel_gpu import Bio03Kernel, SlidingWindowLPTracker
from synapflow_bio.bio03.minigrid_world import BioWorldMiniGrid
from synapflow_bio.bio03.sleep_consolidator import run_bio03_consolidation_cycle


def test_rc1_zero_hardcoded_semantics_all_src() -> None:
    """Enforce zero hardcoded semantic literals across ALL src/synapflow_bio/ files."""
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src" / "synapflow_bio"
    forbidden = ["是什么", "高于", "喜欢吃", "比谁高", "属于什么", "红色", "三角形", "圆形", "蓝色"]
    hits = []
    for p in src_root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        for term in forbidden:
            if term in txt:
                hits.append((str(p), term))
    assert not hits, f"Forbidden semantic literals in src/synapflow_bio/: {hits}"


def test_p0_1_newborn_coldstart_escapes_deadlock() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    k_dead = Bio03Kernel(Bio03Config(device=dev, n_e=64, n_i=16, seed=7))
    k_live = Bio03Kernel(Bio03Config(device=dev, n_e=64, n_i=16, seed=7))
    k_dead.spawn_newborn_neurons([0, 1], reset_weights=True)
    k_live.spawn_newborn_neurons([0, 1], reset_weights=True)

    vis = torch.rand(64, device=k_dead.device)
    lang = torch.rand(64, device=k_dead.device)

    # Without subthreshold surrogate: newborn stays silent -> tiny/zero eligibility -> zero update
    k_dead.run_neural_ticks(vis, lang, use_subthreshold_coldstart=False, source="REAL_ENV")
    dw_dead = k_dead.apply_feedback_to_newborn(1.0, source="REAL_ENV")

    # With subthreshold surrogate (P0-1): escapes deadlock and receives nonzero update!
    res_live = k_live.run_neural_ticks(vis, lang, use_subthreshold_coldstart=True, source="REAL_ENV")
    dw_live = k_live.apply_feedback_to_newborn(1.0, source="REAL_ENV")
    assert res_live["sub_elig_nonzero"] > 0
    assert dw_live > dw_dead and dw_live > 0.01


def test_p0_4_imagined_zero_slow_state_contamination() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    k = Bio03Kernel(Bio03Config(device=dev, n_e=64, n_i=16, seed=11))
    vis = torch.rand(64, device=k.device)
    lang = torch.rand(64, device=k.device)

    slow_before = k.slow_state_updates
    theta_before = k.theta_e.clone()
    k.run_neural_ticks(vis, lang, source="IMAGINED")
    assert k.slow_state_updates == slow_before
    assert torch.allclose(k.theta_e, theta_before)
    assert k.record_episodic(vis, lang, event_id="img_1", source="IMAGINED") is None
    assert k.blocked_indirect_writes >= 2


def test_p0_5_bounded_decay_protection_and_consolidation() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    k = Bio03Kernel(Bio03Config(device=dev, n_e=64, n_i=16, lambda_p=0.5, p_max=5.0, p_floor_critical=2.0))
    v = torch.ones(64, device=k.device) / 8.0
    k.record_episodic(v, v, "ev1", source="REAL_ENV", is_critical=False)
    k.record_episodic(v, v, "ev2", source="REAL_ENV", is_critical=True)
    # Run consolidation cycle on GPU 1 (or fallback)
    rep = run_bio03_consolidation_cycle(k, [(v, v)], device="cuda:1" if torch.cuda.device_count() >= 2 else "cpu")
    assert rep["ok"] is True
    assert rep["promoted_to_mature"] >= 1
    # Verify critical entry respects p_floor_critical even under aggressive decay
    for _ in range(10):
        k.consolidation_decay_and_reclaim(reclaim_below_p=0.5)
    crit = [e for e in k.mature_store if e.is_critical]
    assert all(e.p >= 2.0 - 1e-6 for e in crit)


def test_p0_6_sliding_window_lp_noise_vs_real_learning() -> None:
    rng = np.random.default_rng(42)
    t_noise = SlidingWindowLPTracker(window=32, kappa=1.5, cost_lambda=0.0)
    t_learn = SlidingWindowLPTracker(window=32, kappa=1.5, cost_lambda=0.0)
    for _ in range(40):
        # Pure noise: zero mean paired diff
        e1, e2 = float(rng.uniform(0.5, 1.0)), float(rng.uniform(0.5, 1.0))
        t_noise.push_paired(e1, e2)
        # Real learning: steady improvement
        t_learn.push_paired(0.8, 0.4 + float(rng.normal(0.0, 0.03)))
    assert t_noise.score()["r_int"] == 0.0
    assert t_learn.score()["r_int"] > 0.25


def test_p0_3_minigrid_entangled_vision_and_strict_2x2() -> None:
    w, tgt = BioWorldMiniGrid.make_stage3_strict_2x2(seed=7)
    obs = w.observe_entangled_vector()
    assert obs.shape == (64,)
    assert np.all((obs >= 0.0) & (obs <= 1.0))
    fovea = w.action_fixate(tgt)
    assert fovea.shape == (8,)
    absent = BioWorldMiniGrid.make_stage3_absent_target(seed=8)
    assert len(absent.objects) == 3
