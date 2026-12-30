"""Bio 0.4.6 Stage 4 (dev [201..205]): 5x2 orthogonal ablation of region-adaptive slow excitability b_R vs theta homeostasis (BIO-0043 §1.2)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio046 import (
    Provenance,
    REGION_NAMES,
    SynapGenesis046Config,
    SynapGenesis046Substrate,
    build_disjoint_prefix_suffix_templates,
    eval_ridge_probe,
    extract_entity_states,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.6"

FOUR_SENTS = [
    ("a cat", " is red."),
    ("a dog", " is blue."),
    ("a bird", " is yellow."),
    ("a fish", " is pink."),
]
LEVEL_C = [("a cat", " is red."), ("a dog", " is blue.")]
ENTITIES_4 = ["cat", "dog", "bird", "fish"]


def eval_arm_seed(
    region_bg_mode: str,
    adapt_out_bg: bool,
    use_theta_homeo: bool,
    seed: int,
    device: str,
) -> dict[str, object]:
    cfg = SynapGenesis046Config(
        seed=seed, device=device, t_frame=12, bg_drive=0.0,
        region_bg_mode=region_bg_mode, adapt_char_out_bg=adapt_out_bg,
        use_theta_homeo=use_theta_homeo, theta_align_region_targets=True,
        eta_b=0.005, b_max=0.20, use_pre_centered_elig=True,
        wm_policy_mode="no_wm",
    )
    net = SynapGenesis046Substrate(cfg)
    rng = np.random.default_rng(seed + 42)
    b_traj = []
    ep_nonzero_steps = 0
    total_steps = 0

    for ep in range(90):
        for idx in rng.permutation(len(FOUR_SENTS)):
            pfx, sfx = FOUR_SENTS[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_policy_mode="no_wm", add_noise=True, explore=False, sample_idx=ep * 10 + int(idx), step_idx=pos)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, update_wm_gate=False)
                ep_nonzero_steps += int(seal.ep_active_count > 0)
                total_steps += 1
        if ep in (0, 15, 30, 60, 89):
            b_traj.append([float(x) for x in net.region_b.detach().cpu().tolist()])

    # 4-sentence TF & region diagnostics + verify EVAL state freeze!
    snap_before = net.snapshot_full_state()
    tf_h, tf_t = 0, 0
    last_reg_diag = {}
    with net.eval_context():
        for si, (pfx, sfx) in enumerate(FOUR_SENTS):
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=si, step_idx=pos)
                if pos >= start:
                    tf_t += 1
                    tf_h += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])
                last_reg_diag = net.region_diagnostics(seal.frame_act)
    snap_after = net.snapshot_full_state()
    eval_freeze_ok = bool(torch.equal(snap_before["region_b"], snap_after["region_b"]) and torch.equal(snap_before["theta"], snap_after["theta"]))  # type: ignore[arg-type]

    # Unseen disjoint prefix+suffix entity probe (+4/+8/+12/+16)
    tr_tpl, te_tpl = build_disjoint_prefix_suffix_templates(seed=2026)
    tr_x, tr_y = extract_entity_states(net, tr_tpl[:16], ENTITIES_4, offsets=[4, 8, 12, 16], add_noise=False, wm_policy_mode="no_wm")
    te_x, te_y = extract_entity_states(net, te_tpl[:16], ENTITIES_4, offsets=[4, 8, 12, 16], add_noise=False, wm_policy_mode="no_wm")
    probe_by_off = {str(o): eval_ridge_probe(tr_x[o], tr_y, te_x[o], te_y, n_classes=4)["test_acc"] for o in (4, 8, 12, 16)}

    # Oscillation measure: mean std of b_R across trajectory snapshots
    b_arr = np.asarray(b_traj, dtype=np.float64)
    b_osc = float(np.mean(np.abs(np.diff(b_arr, axis=0)))) if len(b_arr) > 1 else 0.0

    # Level_C exact generation on separate fresh network with identical config
    net_c = SynapGenesis046Substrate(cfg)
    rng_c = np.random.default_rng(seed + 42)
    for ep in range(160):
        for idx in rng_c.permutation(len(LEVEL_C)):
            pfx, sfx = LEVEL_C[int(idx)]
            ids = net_c.codec.encode_ids(pfx + sfx, add_eos=True)
            net_c.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net_c.step_frame_with_wm(ids[pos], wm_policy_mode="no_wm", add_noise=True, explore=False, sample_idx=ep * 10 + int(idx), step_idx=pos)
                net_c.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, update_wm_gate=False)
    lc_hits = 0
    for si, (pfx, sfx) in enumerate(LEVEL_C):
        g = net_c.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_policy_mode="no_wm", sample_idx=si)
        lc_hits += int(str(g["text"]) == sfx and g["stop_reason"] == "eos")

    return {
        "seed": seed,
        "tf_4sent": float(tf_h / max(1, tf_t)),
        "level_c_exact": float(lc_hits / len(LEVEL_C)),
        "ep_nonzero_step_frac": float(ep_nonzero_steps / max(1, total_steps)),
        "unseen_probe": probe_by_off,
        "b_final": [float(x) for x in net.region_b.detach().cpu().tolist()],
        "b_step_diff_mean": b_osc,
        "region_diag": last_reg_diag,
        "eval_freeze_ok": eval_freeze_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=str(OUT_DIR / "s4_region_bg_results.json"))
    args = parser.parse_args()

    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()
    seeds = [201, 202, 203, 204, 205]

    bg_arms = [
        ("global_zero", "global_zero", True),
        ("global_low_003", "global_low", True),
        ("region_fixed", "region_fixed", True),
        ("region_adaptive_all", "region_adaptive", True),
        ("region_adaptive_no_out", "region_adaptive", False),
    ]

    summary = {}
    raw = {}
    print("=== Stage 4: 5x2 Region-Adaptive Excitability b_R x theta Homeostasis ===")
    for arm_name, mode, adapt_out in bg_arms:
        for th_on in (False, True):
            key = f"{arm_name}__theta_{'ON' if th_on else 'OFF'}"
            rows = [eval_arm_seed(mode, adapt_out, th_on, s, dev) for s in seeds]
            raw[key] = rows
            b_mat = np.asarray([r["b_final"] for r in rows], dtype=np.float64)
            ep_rates = [r["region_diag"]["P_ep"]["firing_rate"] for r in rows]  # type: ignore[index]
            ep_sil = [r["region_diag"]["P_ep"]["silent_frac"] for r in rows]  # type: ignore[index]
            summary[key] = {
                "tf_4sent_mean": float(np.mean([r["tf_4sent"] for r in rows])),  # type: ignore[arg-type]
                "tf_4sent_std": float(np.std([r["tf_4sent"] for r in rows])),  # type: ignore[arg-type]
                "level_c_mean": float(np.mean([r["level_c_exact"] for r in rows])),  # type: ignore[arg-type]
                "ep_nonzero_frac_mean": float(np.mean([r["ep_nonzero_step_frac"] for r in rows])),  # type: ignore[arg-type]
                "ep_firing_rate_mean": float(np.mean(ep_rates)),
                "ep_silent_frac_mean": float(np.mean(ep_sil)),
                "unseen_probe_off4": float(np.mean([r["unseen_probe"]["4"] for r in rows])),  # type: ignore[index]
                "unseen_probe_off8": float(np.mean([r["unseen_probe"]["8"] for r in rows])),  # type: ignore[index]
                "b_final_mean": {name: float(b_mat[:, i].mean()) for i, name in enumerate(REGION_NAMES)},
                "b_osc_mean": float(np.mean([r["b_step_diff_mean"] for r in rows])),  # type: ignore[arg-type]
                "eval_freeze_all_ok": bool(all(bool(r["eval_freeze_ok"]) for r in rows)),
            }
            sm = summary[key]
            print(f"  {key:36s} | tf4={sm['tf_4sent_mean']:.3f} L_C={sm['level_c_mean']:.3f} ep_nz={sm['ep_nonzero_frac_mean']:.3f} p4={sm['unseen_probe_off4']:.3f} p8={sm['unseen_probe_off8']:.3f} b_ep={sm['b_final_mean']['P_ep']:.3f} ok={sm['eval_freeze_all_ok']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S4_region_adaptive_excitability",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "elapsed_s": float(time.perf_counter() - t0),
        "seeds": seeds,
        "summary": summary,
        "raw": raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
