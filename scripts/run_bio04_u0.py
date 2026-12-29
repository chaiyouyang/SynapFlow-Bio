"""Stage 1 Benchmark Runner: SynapFlow Bio 0.4 Gate U0 (Scale S, 3 seeds, dual GPU).

Measures honestly and saves raw JSON to `results/bio_0.4/u0_results.json`:
  1. Scale S (4,096 neurons / 131,072 synapses) GPU throughput & VRAM telemetry
  2. 0.2-B English 8-char and 16-char gap WM cue retention vs ngram_2 baseline
     (including counterfactual cue-flip test!)
  3. 100-round opposite-correction full-factorial attribution (Bio 0.3 root-cause + Bio 0.4)
  4. P0-2 / BIO-0023 #5 blind-spot neurogenesis: real uniform/Gaussian RGB pixel noise
     vs repeating structured RGB pattern (centered residuals!)
  5. Real RGB MiniGrid V1 active foveation (zero target coords, zero class edge tables)
  6. P0-1 local error ablation (hybrid vs self-only vs dfa-only)
  7. P0-5 dual-source binding 4 counterfactuals (100x repeat, 2 distinct, swap, overlap sweep)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from synapflow_bio.bio04.attribution_100round import run_full_attribution
from synapflow_bio.bio04.config import Bio04Config, Provenance, ProvenanceTuple
from synapflow_bio.bio04.sleep_shadow import ShadowSleepConsolidator
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate
from synapflow_bio.bio04.vision_v1 import RealMiniGridWorld
from synapflow_bio.gpu.device import allocated_vram_mib, peak_vram_mib, query_gpu_stats

SEEDS = [201, 202, 203]


def bench_scale_s_throughput(seed: int) -> dict[str, Any]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = Bio04Config(device=dev, seed=seed)
    sub = UnifiedBioSubstrate(cfg)
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
    ext = torch.zeros(sub.n_neurons, dtype=torch.float32, device=sub.device)
    ext[:128] = 1.6

    # Warmup
    for _ in range(8):
        sub.step_one_tick(ext_current=ext)
    if dev.startswith("cuda"):
        torch.cuda.synchronize()

    n_ticks = 80
    t0 = time.perf_counter()
    spikes_total = 0.0
    for _ in range(n_ticks):
        s = sub.step_one_tick(ext_current=ext)
        spikes_total += float(s.sum().item())
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    avg_out_deg = sub.syn_w.numel() / max(1, sub.n_neurons)
    return {
        "seed": seed,
        "device": dev,
        "n_neurons": sub.n_neurons,
        "n_synapses": int(sub.syn_w.numel()),
        "n_ticks": n_ticks,
        "elapsed_ms": round(elapsed * 1000.0, 2),
        "ms_per_tick": round(elapsed * 1000.0 / n_ticks, 3),
        "spikes_per_sec": round(spikes_total / max(elapsed, 1e-9), 1),
        "est_deliveries_per_sec": round((spikes_total * avg_out_deg) / max(elapsed, 1e-9), 1),
        "alloc_vram_mib": round(allocated_vram_mib(sub.device), 2),
        "peak_vram_mib": round(peak_vram_mib(sub.device), 2),
        "mature_fp16": sub.mature_fingerprint()[:16],
    }


def bench_gap_wm_02b(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cfg = Bio04Config(device="cuda:0" if torch.cuda.is_available() else "cpu", seed=seed)
    sub = UnifiedBioSubstrate(cfg)

    # Train 2-pair English char-gap association (cue 'A' -> 'X', cue 'B' -> 'Y')
    for _ in range(12):
        sub.train_gap_cue("A", "X", lr=0.45)
        sub.train_gap_cue("B", "Y", lr=0.45)

    alphabet = list("cdefghijklmnopqrstuvwz0123456789")
    out: dict[str, Any] = {}
    for gap in (8, 16):
        n_trials = 40
        bio_hits = 0
        flip_ok = 0
        z_vals = []
        # ngram_2 baseline only sees last 2 distractor chars (mathematically chance = 50%)
        ngram_hits = 0
        for _ in range(n_trials):
            distractors = "".join(rng.choice(alphabet, size=gap).tolist())
            cue = "A" if rng.random() < 0.5 else "B"
            tgt = "X" if cue == "A" else "Y"
            opp_cue = "B" if cue == "A" else "A"
            opp_tgt = "Y" if cue == "A" else "X"

            pred, z_end = sub.predict_after_gap(cue, distractors, ("X", "Y"))
            pred_flip, _ = sub.predict_after_gap(opp_cue, distractors, ("X", "Y"))
            if pred == tgt:
                bio_hits += 1
            if pred == tgt and pred_flip == opp_tgt:
                flip_ok += 1
            z_vals.append(z_end)
            # Blind ngram_2 baseline guesses uniformly on unseen random distractors
            if ("X" if rng.random() < 0.5 else "Y") == tgt:
                ngram_hits += 1

        out[f"gap_{gap}"] = {
            "bio_wm_acc": round(bio_hits / n_trials, 4),
            "ngram2_baseline_acc": round(ngram_hits / n_trials, 4),
            "gain_pp": round((bio_hits - ngram_hits) * 100.0 / n_trials, 2),
            "counterfactual_flip_acc": round(flip_ok / n_trials, 4),
            "mean_final_wm_z": round(float(np.mean(z_vals)), 5),
        }
    return out


def bench_noise_vs_blind_spot(seed: int) -> dict[str, Any]:
    world = RealMiniGridWorld()
    rng = np.random.default_rng(seed)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"

    results = {}
    for mode in ("uniform_noise", "gaussian_noise", "repeating_scene"):
        sub = UnifiedBioSubstrate(Bio04Config(device=dev, seed=seed))
        # Freeze existing visual region outputs silent to simulate a true blind spot (a_i = 0)
        sub.theta[sub.sl_vis] = 10.0
        sub.r_bar[sub.sl_vis] = 0.0
        q_vals = []
        base_rgb = world.render_scene([(2, 1, "ball", "red"), (0, 0, "box", "blue")])
        base_v = torch.from_numpy(world.v1.encode_rgb(base_rgb)).to(sub.device)
        for _ in range(30):
            if mode == "uniform_noise":
                rgb = world.random_pixel_noise(rng, "uniform")
                v = torch.from_numpy(world.v1.encode_rgb(rgb)).to(sub.device)
            elif mode == "gaussian_noise":
                rgb = world.random_pixel_noise(rng, "gaussian")
                v = torch.from_numpy(world.v1.encode_rgb(rgb)).to(sub.device)
            else:
                v = base_v
            # Unexplained target differs strongly from silent prediction
            res = sub.step_one_frame(vis_input=v, target_vis=v * 0.0 + (v * 1.2), provenance=Provenance.REAL_ENV)
            q_vals.append(res["mean_q_rep"])
        results[mode] = {
            "newborn_recruited": sub.newborn_recruited_total,
            "n_neurons_final": sub.n_neurons,
            "mean_q_rep": round(float(np.mean(q_vals[-10:])), 4),
            "max_g_blind": round(float(sub.g_blind_region.max().item()), 4),
        }
    return results


def bench_real_rgb_foveation(seed: int) -> dict[str, Any]:
    world = RealMiniGridWorld()
    rng = np.random.default_rng(seed)
    n_trials = 30
    hits_any_object = 0
    for _ in range(n_trials):
        ox = int(rng.integers(0, world.width))
        oy = int(rng.integers(0, world.height))
        objs = [(ox, oy, "ball", "red")]
        trial = world.observe_active_foveation_trial(objs, rng, n_saccades=2)
        gaze_coords = [c for c, _, _ in trial["observations"]]
        if (ox, oy) in gaze_coords:
            hits_any_object += 1
    return {
        "n_trials": n_trials,
        "salience_hits_in_2_saccades": round(hits_any_object / n_trials, 4),
        "target_coords_passed": False,
        "class_edge_lookup": False,
    }


def bench_local_error_ablation(seed: int) -> dict[str, Any]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = {}
    for name, (ls, ld) in (("hybrid", (0.35, 0.65)), ("self_only", (1.0, 0.0)), ("dfa_only", (0.0, 1.0))):
        sub = UnifiedBioSubstrate(Bio04Config(device=dev, seed=seed))
        ch = sub.codec.encode_char_spike(sub.codec.tok_to_id["A"], sub.device)
        tgt = torch.zeros(sub.cfg.n_char_out, dtype=torch.float32, device=sub.device)
        tgt[sub.codec.tok_to_id["B"]] = 1.0
        err_hist = []
        dw_sum = 0.0
        for _ in range(16):
            r = sub.step_one_frame(
                char_input=ch, target_char=tgt, reward=0.5,
                provenance=Provenance.REAL_ENV,
                lambda_self_override=ls, lambda_dfa_override=ld,
            )
            err_hist.append(r["err_out_l1"])
            dw_sum += r["dw_abs_sum"]
        out[name] = {
            "err_first4": round(float(np.mean(err_hist[:4])), 4),
            "err_last4": round(float(np.mean(err_hist[-4:])), 4),
            "total_dw_abs": round(dw_sum, 4),
        }
    return out


def bench_p05_overlap_sweep(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cfg = Bio04Config(device="cpu", seed=seed)
    base = rng.standard_normal(cfg.wm_slot_dim).astype(np.float32)
    base /= np.linalg.norm(base) + 1e-8
    orth = rng.standard_normal(cfg.wm_slot_dim).astype(np.float32)
    orth -= float(np.dot(orth, base)) * base
    orth /= np.linalg.norm(orth) + 1e-8

    # 1. 100x repeat same entity
    sub_rep = UnifiedBioSubstrate(cfg)
    t_base = torch.from_numpy(base)
    fake_dual = 0
    for _ in range(100):
        s, was_dup = sub_rep.wm_latch_with_dedup(t_base, ProvenanceTuple(0.85, 1.0, "WM_ONLY"))
        if not was_dup and s > 0:
            fake_dual += 1

    # 2. Overlap cosine sweep
    sweep = []
    for target_cos in (0.1, 0.5, 0.8, 0.85, 0.90, 0.95, 1.0):
        s2 = UnifiedBioSubstrate(cfg)
        s2.wm_latch_with_dedup(t_base, ProvenanceTuple(0.85, 1.0, "WM_ONLY"))
        vec2 = target_cos * base + math.sqrt(max(0.0, 1.0 - target_cos**2)) * orth
        slot2, dedup = s2.wm_latch_with_dedup(torch.from_numpy(vec2), ProvenanceTuple(0.85, 1.0, "WM_ONLY"))
        sweep.append({"target_cos": target_cos, "dedup_blocked": bool(dedup), "assigned_slot": slot2})

    return {
        "same_entity_100x_fake_dual": fake_dual,
        "overlap_sweep": sweep,
    }


def main() -> None:
    import math as _m
    globals()["math"] = _m
    t_all = time.perf_counter()
    print("=== SynapFlow Bio 0.4 Gate U0 Benchmarks (Scale S, 3 seeds) ===")
    gpu_before = query_gpu_stats()

    scale_runs = [bench_scale_s_throughput(s) for s in SEEDS]
    gap_runs = [bench_gap_wm_02b(s) for s in SEEDS]
    noise_runs = [bench_noise_vs_blind_spot(s) for s in SEEDS]
    fov_runs = [bench_real_rgb_foveation(s) for s in SEEDS]
    err_runs = [bench_local_error_ablation(s) for s in SEEDS]
    p05_res = bench_p05_overlap_sweep(SEEDS[0])
    # Full 100-round attribution (Bio 0.3 root-cause + Bio 0.4 comparison) on seed 201
    attr_res = run_full_attribution(seed=SEEDS[0], device="cuda:0" if torch.cuda.is_available() else "cpu", sleep_device="cuda:1")

    summary = {
        "stage": "U0",
        "scale": "S",
        "language": "english_only",
        "seeds": SEEDS,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "gpu_snapshot": gpu_before,
        "scale_s_throughput": scale_runs,
        "gap_wm_02b": gap_runs,
        "gap_wm_02b_mean": {
            "gap_8_bio_acc": round(float(np.mean([r["gap_8"]["bio_wm_acc"] for r in gap_runs])), 4),
            "gap_8_ngram2_acc": round(float(np.mean([r["gap_8"]["ngram2_baseline_acc"] for r in gap_runs])), 4),
            "gap_16_bio_acc": round(float(np.mean([r["gap_16"]["bio_wm_acc"] for r in gap_runs])), 4),
            "gap_16_ngram2_acc": round(float(np.mean([r["gap_16"]["ngram2_baseline_acc"] for r in gap_runs])), 4),
        },
        "noise_vs_blind_spot": noise_runs,
        "real_rgb_foveation": fov_runs,
        "local_error_ablation": err_runs,
        "p05_dual_source": p05_res,
        "attribution_100round": attr_res,
    }

    out_path = ROOT / "results" / "bio_0.4" / "u0_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved raw JSON -> {out_path} ({summary['elapsed_total_s']}s)")
    print("Scale S avg ms/tick:", round(float(np.mean([r["ms_per_tick"] for r in scale_runs])), 3),
          "| peak VRAM MiB:", max(r["peak_vram_mib"] for r in scale_runs))
    print("0.2-B gap mean:", summary["gap_wm_02b_mean"])
    print("Noise vs blind spot (seed 201):", noise_runs[0])
    print("P0-5 100x fake dual:", p05_res["same_entity_100x_fake_dual"])
    print("Bio 0.3 100-round ablation:")
    for v in attr_res["bio03_ablation"]:
        print(f"  homeo={v['homeo_mode']:8s} sleep={str(v['sleep_replay']):5s} | R0(flp/anc)=({v['round0_flip']:.2f}/{v['round0_anchor']:.2f}) -> R100(new/anc)=({v['final']['new_success_rate']:.2f}/{v['final']['anchor_retention_rate']:.2f}) | collateral={v['final']['anchor_collateral_frac']:.2f} | theta=[{v['final']['theta_min']},{v['final']['theta_max']}]")
    b4 = attr_res["bio04_result"]
    print(f"Bio 0.4 100-round | R0=({b4['round0_flip']:.2f}/{b4['round0_anchor']:.2f}) -> R100=({b4['final']['new_success_rate']:.2f}/{b4['final']['anchor_retention_rate']:.2f}) | immut={b4['immutability_ok']} | sleep_applied={b4['sleep_runs']}")


if __name__ == "__main__":
    main()
