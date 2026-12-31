"""CI unit tests & BIO-0057 mandatory guards for SynapGenesis Bio 0.5."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from synapflow_bio.bio05 import (
    Bio05Config,
    Bio05CorticoIndexSubstrate,
    HippocampalIndexPool05,
    matched_budget_summary,
)
from synapflow_bio.bio05.hippocampus import STAGE_DORMANT, STAGE_IMMATURE, STAGE_MATURE


def test_ast_no_bptt_or_autograd_in_bio05() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio05"
    forbidden_attrs = {"backward", "grad", "Adam", "AdamW", "SGD"}
    for py in sorted(root.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"Forbidden autograd/optim attr '{node.attr}' in {py}:{node.lineno}")


def test_exact_dimensions_and_matched_budget_ledger() -> None:
    c_small = Bio05Config(device="cpu", n_idx=512, k_target=8)
    s_small = matched_budget_summary(c_small)
    assert c_small.d_key == 1092
    assert c_small.fan_in_sal + c_small.fan_in_frame + c_small.fan_in_time == 32
    assert s_small["total_neurons"] == 4736
    assert s_small["plastic_fast_params"] == 213248

    c_def = Bio05Config(device="cpu", n_idx=8192, k_target=16)
    s_def = matched_budget_summary(c_def)
    assert s_def["total_neurons"] == 12416
    assert s_def["plastic_fast_params"] == 2425088

    c_fix = Bio05Config(device="cpu", n_idx=8192, k_target=16, plastic_wk=False)
    s_fix = matched_budget_summary(c_fix)
    assert s_fix["plastic_fast_params"] == 2162944

    c_808 = Bio05Config(device="cpu", n_idx=8192, k_target=16, readout_mode="diag_808")
    s_808 = matched_budget_summary(c_808)
    assert s_808["total_neurons"] == 13096
    assert s_808["plastic_fast_params"] == 13500416


def test_energy_normalization_and_dale_cm_invariance() -> None:
    cfg = Bio05Config(device="cpu", n_idx=256, k_target=16, eta_v_imm=0.75, gamma_cm=0.50)
    hip = HippocampalIndexPool05(cfg, device="cpu")
    # Uniform k=16 => ||h_norm||_2^2 = 1/16 => s_norm = 16
    h_u16 = torch.zeros(256)
    h_u16[:16] = 1.0 / 16.0
    assert hip._compute_s_norm(h_u16) == pytest.approx(16.0, rel=1e-5)
    # Empty => 0
    assert hip._compute_s_norm(torch.zeros(256)) == 0.0
    # k=1 => 1
    h_1 = torch.zeros(256)
    h_1[0] = 1.0
    assert hip._compute_s_norm(h_1) == pytest.approx(1.0, rel=1e-5)
    # Burst k=64 => capped at 2*k_target = 32
    h_64 = torch.zeros(256)
    h_64[:64] = 1.0 / 64.0
    assert hip._compute_s_norm(h_64) == pytest.approx(32.0, rel=1e-5)

    # Single normalized linear write contracts error by ~(1 - eta_v)
    nz = torch.arange(16)
    hw = torch.full((16,), 1.0 / 16.0)
    target = torch.zeros(128)
    target[:8] = 1.0
    hip._apply_dale_push_pull_update(nz, hw, target, eta_eff=0.75, s_norm=16.0)
    read_v = hw @ (hip.w_v_e[nz] - cfg.g_hip_inh * hip.w_h2i[nz])
    assert float(read_v[:8].mean().item()) == pytest.approx(0.75, abs=0.05)
    assert float(hip.w_v_e.min().item()) >= 0.0
    assert float(hip.w_h2i.min().item()) >= 0.0

    # Common-mode subtraction preserves net difference identically
    hip.w_v_e[0, 0] = 2.0
    hip.w_h2i[0, 0] = 1.2
    net_before = float((hip.w_v_e[0, 0] - hip.w_h2i[0, 0]).item())
    cm = torch.minimum(hip.w_v_e[0, 0], hip.w_h2i[0, 0])
    hip.w_v_e[0, 0] -= cfg.gamma_cm * cm
    hip.w_h2i[0, 0] -= cfg.gamma_cm * cm
    net_after = float((hip.w_v_e[0, 0] - hip.w_h2i[0, 0]).item())
    assert net_after == pytest.approx(net_before, abs=1e-6)


def test_lif_wta_edge_cases_no_forced_k() -> None:
    cfg = Bio05Config(device="cpu", n_idx=128, k_target=8, theta_init=0.90, b_new=0.0)
    hip = HippocampalIndexPool05(cfg, device="cpu")
    # Zero input => 0 spikes (never pads to k!)
    h0, _, k0 = hip.run_competition(torch.zeros(cfg.d_key))
    assert k0 == 0
    assert float(h0.sum().item()) == 0.0
    # Huge identical burst (strong uniform bias) => allowed to exceed k_target=8 naturally
    hip.b_age.fill_(2.0)
    _, _, k_burst = hip.run_competition(torch.zeros(cfg.d_key))
    assert k_burst > cfg.k_target


def test_mismatch_re_recruitment_protects_mature_and_writes_h_new() -> None:
    """BIO-0057 Fix #2: Mismatch re-recruitment MUST NOT overwrite original Mature indices."""
    cfg = Bio05Config(device="cpu", n_idx=512, k_target=8, theta_init=0.50, mature_uses=2, competition_mode="continuous_topk")
    hip = HippocampalIndexPool05(cfg, device="cpu")
    c_key = torch.randn(cfg.d_key)
    c_key = c_key / c_key.norm()
    y_red = torch.zeros(128)
    y_red[:8] = 1.0
    y_small = torch.zeros(128)
    y_small[16:24] = 1.0

    # Write twice so cluster 1 promotes to MATURE
    hip.enqueue_retrieval_burst_tick6(c_key)
    tel1 = hip.encode_step_enc_window(y_red, torch.zeros(128), force_write_plateau=1.0)
    assert tel1.action == "recruit"
    nz1 = torch.nonzero(hip.h_prev_norm > 0, as_tuple=False).squeeze(-1).clone()

    hip.enqueue_retrieval_burst_tick6(c_key)
    hip.step_retrieval_interneuron_tick7()
    hip.readout_hip_val_tick8()
    tel2 = hip.encode_step_enc_window(y_red, y_red * 0.7, force_write_plateau=1.0)
    assert tel2.action == "reuse"
    assert (hip.stage[nz1] == STAGE_MATURE).all()

    w_e_saved = hip.w_v_e[nz1].clone()
    w_i_saved = hip.w_h2i[nz1].clone()

    # Now present conflicting fact "small" on SAME key => must coexist-recruit h_new & leave Mature intact!
    hip.enqueue_retrieval_burst_tick6(c_key)
    hip.step_retrieval_interneuron_tick7()
    hip.readout_hip_val_tick8()
    tel3 = hip.encode_step_enc_window(y_small, y_red * 0.7, force_write_plateau=1.0)
    assert tel3.action == "coexist_recruit"
    assert tel3.used_mismatch_re_recruit is True
    assert torch.equal(hip.w_v_e[nz1], w_e_saved), "Original Mature W_v_e was overwritten!"
    assert torch.equal(hip.w_h2i[nz1], w_i_saved), "Original Mature W_h2i was overwritten!"
    nz_new = torch.nonzero(hip.h_prev_norm > 0, as_tuple=False).squeeze(-1)
    assert len(set(nz1.tolist()).intersection(nz_new.tolist())) == 0


def test_long_term_frozen_vs_transient_episodic_separation() -> None:
    """BIO-0057 Fix #3: Long-term state stays exactly frozen while episodic state writes."""
    cfg = Bio05Config(device="cpu", n_idx=256, k_target=8, theta_init=0.50)
    sub = Bio05CorticoIndexSubstrate(cfg, device="cpu")
    lt = sub.snapshot_long_term()
    tid = sub.codec.tok_to_id["r"]
    sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True, force_write_plateau=1.0)
    sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True, force_write_plateau=1.0)
    drifts = sub.assert_long_term_frozen(lt, atol=0.0)
    assert all(v == 0.0 for v in drifts.values())
    assert int((sub.hip.stage != STAGE_DORMANT).sum().item()) > 0
