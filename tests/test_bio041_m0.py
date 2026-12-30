"""Unit tests for Bio 0.4.1 Stage M0: single-path delay, E/I balance, anti-bypass, EVAL isolation."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from synapflow_bio.bio041 import Bio041Config, Provenance, SpikingSubstrate041

BIO041_DIR = Path(__file__).resolve().parents[1] / "src" / "synapflow_bio" / "bio041"


def test_ast_anti_bypass_scan() -> None:
    """Forbid all BIO-0025/0027 banned shortcuts anywhere inside bio041/."""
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
    )
    banned_calls = {"find", "upper"}
    py_files = sorted(BIO041_DIR.glob("*.py"))
    assert len(py_files) >= 4
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        for tok in banned_substrings:
            assert tok not in src, f"Banned token {tok!r} found in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in banned_calls, (
                    f"Banned call .{node.func.attr}() found in {path.name}:{node.lineno}"
                )


def test_exact_ei_profile_counts() -> None:
    cfg_leg = Bio041Config(device="cpu", ei_profile="legacy_91_9", seed=11)
    net_leg = SpikingSubstrate041(cfg_leg)
    assert net_leg.n_total == 4096
    assert net_leg.n_exc == 3744
    assert net_leg.n_inh == 352
    assert net_leg.n_syn == 131_072

    cfg_bal = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=11)
    net_bal = SpikingSubstrate041(cfg_bal)
    assert net_bal.n_total == 4096
    assert net_bal.n_exc == 3276
    assert net_bal.n_inh == 820
    assert net_bal.n_syn == 131_072


def test_single_spike_exact_delay_and_unique_delivery() -> None:
    """A single spike at t=0 on a d=3 synapse must arrive ONLY at t=3 (zero double delivery)."""
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=42, bg_noise_std=0.0, kappa_nmda=0.0)
    net = SpikingSubstrate041(cfg)
    net.reset_dynamics(reset_wm=True)

    # Isolate exactly 1 excitatory synapse (src=0 -> dst=1000, delay=3, w=2.0)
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

    # Tick 0: drive neuron 0 above threshold
    ext0 = torch.zeros(net.n_total)
    ext0[0] = 2.0
    delivered: list[float] = []
    elig_z: list[float] = []

    for t in range(7):
        sp = net.step_one_tick(ext_current=(ext0 if t == 0 else None), add_noise=False)
        if t == 0:
            assert sp[0].item() == 1.0
        delivered.append(float(net.last_i_exc[1000].item()))
        elig_z.append(float(net.syn_z_pre[0].item()))

    # Must be delivered strictly ONCE at t=3
    assert delivered == pytest.approx([0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0], abs=1e-6)
    # Presynaptic eligibility trace must remain 0 until delayed spike arrives at t=3
    assert elig_z[0] == 0.0 and elig_z[1] == 0.0 and elig_z[2] == 0.0
    assert elig_z[3] == pytest.approx(1.0, abs=1e-6)
    assert elig_z[4] == pytest.approx(cfg.rho_z, abs=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CPU<->GPU check")
def test_cpu_gpu_exact_8tick_parity() -> None:
    """Identical tensors with noise=False must produce matching CPU and GPU spike trajectories."""
    cfg_cpu = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=7, bg_noise_std=0.0)
    net_cpu = SpikingSubstrate041(cfg_cpu)
    cfg_gpu = Bio041Config(device="cuda:0", ei_profile="balanced_80_20", seed=7, bg_noise_std=0.0)
    net_gpu = SpikingSubstrate041(cfg_gpu)

    # Copy exact CPU initial weights/constants to GPU so RNG device differences cannot interfere
    net_gpu.beta.copy_(net_cpu.beta.to("cuda:0"))
    net_gpu.syn_src.copy_(net_cpu.syn_src.to("cuda:0"))
    net_gpu.syn_dst.copy_(net_cpu.syn_dst.to("cuda:0"))
    net_gpu.syn_delay.copy_(net_cpu.syn_delay.to("cuda:0"))
    net_gpu.syn_sign.copy_(net_cpu.syn_sign.to("cuda:0"))
    net_gpu.syn_is_exc.copy_(net_cpu.syn_is_exc.to("cuda:0"))
    net_gpu.syn_w.copy_(net_cpu.syn_w.to("cuda:0"))

    tid = net_cpu.codec.encode_ids("A")[0]
    seal_cpu, mat_cpu = net_cpu.run_frame_char(tid, t_frame=8, add_noise=False, collect_spike_matrix=True)
    seal_gpu, mat_gpu = net_gpu.run_frame_char(tid, t_frame=8, add_noise=False, collect_spike_matrix=True)
    assert mat_cpu is not None and mat_gpu is not None
    assert np.array_equal(mat_cpu, mat_gpu), f"Spike mismatch count: {np.sum(mat_cpu != mat_gpu)}"
    assert torch.allclose(seal_cpu.out_counts, seal_gpu.out_counts.cpu(), atol=1e-5)


def test_full_tensor_eval_zero_drift() -> None:
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=13)
    net = SpikingSubstrate041(cfg)
    before = net.snapshot_full_state()
    tid_a = net.codec.encode_ids("a")[0]
    tid_b = net.codec.encode_ids("b")[0]

    with net.eval_context():
        seal, _ = net.run_frame_char(tid_a, add_noise=True)
        net.apply_eprop_update(seal, tid_b, mode="hybrid", provenance=Provenance.EVAL)
        net.apply_gate_reward(1.0)
        net.wm_latch.fill_(0.5)

    after = net.snapshot_full_state()
    for k, bv in before.items():
        av = after[k]
        if isinstance(bv, torch.Tensor):
            assert torch.equal(bv, av), f"Tensor drift in eval_context(): {k}"  # type: ignore[arg-type]
        else:
            assert bv == av, f"Scalar drift in eval_context(): {k}"


def test_dale_and_mature_inh_immutability() -> None:
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=19)
    net = SpikingSubstrate041(cfg)
    # Freeze half of E and half of I synapses
    freeze = torch.zeros(net.n_syn, dtype=torch.bool)
    freeze[::2] = True
    net.syn_m_plastic[freeze] = 0.0
    w_before = net.syn_w.clone()

    tid_a = net.codec.encode_ids("A")[0]
    tid_b = net.codec.encode_ids("B")[0]
    for _ in range(5):
        seal, _ = net.run_frame_char(tid_a, add_noise=False)
        net.apply_eprop_update(seal, tid_b, mode="hybrid", provenance=Provenance.REAL_ENV)

    assert torch.equal(net.syn_w[freeze], w_before[freeze]), "Mature frozen E/I synapse drifted!"
    assert bool((net.syn_w >= 0.0).all().item()), "Negative weight violated Dale sign!"
    # Verify both frozen E and frozen I existed in the test mask
    assert bool((freeze & net.syn_is_exc).any().item())
    assert bool((freeze & (~net.syn_is_exc)).any().item())


def test_no_input_non_saturation_and_separability() -> None:
    cfg = Bio041Config(device="cpu", ei_profile="balanced_80_20", seed=23, g_inh=4.5, bg_noise_std=0.05)
    net = SpikingSubstrate041(cfg)
    # Pure zero-input run (no noise, no stimulus)
    net.reset_dynamics(reset_wm=True)
    mats = []
    for _ in range(32):
        mats.append(net.step_one_tick(ext_current=None, add_noise=False).numpy())
    st = net.compute_dynamics_stats(np.stack(mats), n_exc=net.n_exc, ref_e=cfg.ref_e)
    assert float(st["e_saturated_frac"]) == 0.0  # type: ignore[arg-type]

    # Distinct inputs produce distinct ctx representations
    reps = []
    for ch in "abcdef":
        net.reset_dynamics(reset_wm=True)
        seal, _ = net.run_frame_char(net.codec.encode_ids(ch)[0], t_frame=16, add_noise=False)
        reps.append(seal.ctx_act.numpy())
    r = np.stack(reps)
    norms = np.linalg.norm(r, axis=1, keepdims=True) + 1e-8
    rn = r / norms
    cos_mat = rn @ rn.T
    off = cos_mat[~np.eye(len(reps), dtype=bool)]
    assert float(off.mean()) < 0.75, f"Input representations collapsed: mean cos={off.mean():.4f}"
