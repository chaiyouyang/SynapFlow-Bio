"""Bio 0.4.1 Stage M0 GPU paired E/I balance & dynamics ablation (BIO-0027)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio041 import Bio041Config, SpikingSubstrate041

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.1" / "m0_results.json"
SEEDS = [301, 302, 303]
CHARS_26 = "abcdefghijklmnopqrstuvwxyz"


def evaluate_config(
    ei_profile: str,
    brunel_calibrated: bool,
    g_inh: float,
    ext_gain: float,
    seed: int,
    bg_noise_std: float = 0.08,
    bg_drive: float = 0.12,
    stim_ticks: int = 80,
    spont_ticks: int = 80,
) -> dict[str, object]:
    cfg = Bio041Config(
        seed=seed,
        device="cuda:0",
        ei_profile=ei_profile,
        brunel_calibrated=brunel_calibrated,
        g_inh=g_inh,
        ext_gain=ext_gain,
        bg_noise_std=bg_noise_std,
        bg_drive=bg_drive,
        w_exc_base=0.32,
        w_inh_raw=0.32,
    )
    net = SpikingSubstrate041(cfg)

    # 1. Pure zero-input (I_ext=0, noise=0, bg_drive=0)
    net.cfg.bg_drive = 0.0
    net.reset_dynamics(reset_wm=True)
    z_mats = []
    for _ in range(40):
        z_mats.append(net.step_one_tick(ext_current=None, add_noise=False).cpu().numpy())
    zero_stats = SpikingSubstrate041.compute_dynamics_stats(np.stack(z_mats), n_exc=net.n_exc, ref_e=cfg.ref_e)

    # 2. Stimulus-driven run (cycling through English chars with real noise & bg drive)
    net.cfg.bg_drive = bg_drive
    net.reset_dynamics(reset_wm=True)
    s_mats = []
    ie_sum = np.zeros(net.n_total, dtype=np.float64)
    ii_sum = np.zeros(net.n_total, dtype=np.float64)
    t0 = time.perf_counter()
    for t in range(stim_ticks):
        ch = CHARS_26[(t // cfg.t_frame) % len(CHARS_26)]
        tid = net.codec.encode_ids(ch)[0]
        ext = torch.zeros(net.n_total, device=net.device, dtype=torch.float32)
        ext[net.sl_char_in] = net.codec.encode_char_spike(tid, net.device) * 1.65
        sp = net.step_one_tick(ext_current=ext, add_noise=True)
        s_mats.append(sp.cpu().numpy())
        ie_sum += net.last_i_exc.cpu().numpy()
        ii_sum += net.last_i_inh.cpu().numpy()
    torch.cuda.synchronize()
    dt_stim = time.perf_counter() - t0
    stim_stats = SpikingSubstrate041.compute_dynamics_stats(
        np.stack(s_mats),
        n_exc=net.n_exc,
        ref_e=cfg.ref_e,
        i_exc_mean=(ie_sum / stim_ticks).astype(np.float32),
        i_inh_mean=(ii_sum / stim_ticks).astype(np.float32),
    )

    # 3. Post-kick spontaneous reverberation (I_ext=0, noise only, NO bg_drive)
    net.cfg.bg_drive = 0.0
    p_mats = []
    for _ in range(spont_ticks):
        p_mats.append(net.step_one_tick(ext_current=None, add_noise=True).cpu().numpy())
    spont_stats = SpikingSubstrate041.compute_dynamics_stats(np.stack(p_mats), n_exc=net.n_exc, ref_e=cfg.ref_e)

    # 4. 26-char input cosine separability in P_ctx (clean reset per char)
    net.cfg.bg_drive = bg_drive
    reps = []
    for ch in CHARS_26:
        net.reset_dynamics(reset_wm=True)
        seal, _ = net.run_frame_char(net.codec.encode_ids(ch)[0], t_frame=cfg.t_frame, add_noise=False)
        reps.append(seal.ctx_act.cpu().numpy())
    mat_r = np.stack(reps)
    norms = np.linalg.norm(mat_r, axis=1, keepdims=True)
    nonzero_frac = float(np.mean(norms[:, 0] > 0.0))
    rn = mat_r / (norms + 1e-8)
    cos = rn @ rn.T
    off = cos[~np.eye(len(CHARS_26), dtype=bool)]
    sep = {
        "nonzero_ctx_frac": nonzero_frac,
        "cos_mean": float(off.mean()),
        "cos_p90": float(np.percentile(off, 90)),
        "cos_max": float(off.max()),
    }

    return {
        "ei_profile": ei_profile,
        "n_exc": net.n_exc,
        "n_inh": net.n_inh,
        "brunel_calibrated": brunel_calibrated,
        "g_inh": g_inh,
        "ext_gain": ext_gain,
        "seed": seed,
        "ms_per_tick": float(dt_stim * 1000.0 / stim_ticks),
        "zero_input": zero_stats,
        "stim_driven": stim_stats,
        "post_kick_spont": spont_stats,
        "separability_26char": sep,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for M0 GPU ablation"
    torch.cuda.set_device(0)
    t_start = time.perf_counter()

    # Exact BIO-0027 paired ablation grid
    configs: list[tuple[str, bool, float, float]] = [
        # Legacy raw uncalibrated bug baseline (both profiles)
        ("legacy_91_9", False, 1.0, 1.0),
        ("balanced_80_20", False, 1.0, 1.0),
        # Fan-in-calibrated Brunel sweep across both E/I profiles, g_inh, ext_gain
    ]
    for profile in ("legacy_91_9", "balanced_80_20"):
        for g_inh in (1.0, 2.5, 4.5, 6.0):
            for ext_gain in (1.0, 1.8):
                configs.append((profile, True, g_inh, ext_gain))

    raw_runs: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for profile, brunel, g_inh, ext_gain in configs:
        grp = []
        for s in SEEDS:
            r = evaluate_config(profile, brunel, g_inh, ext_gain, seed=s)
            raw_runs.append(r)
            grp.append(r)

        def avg(path: tuple[str, str]) -> float:
            vals = [float(x[path[0]][path[1]]) for x in grp]  # type: ignore[index]
            return float(np.mean(vals))

        summary = {
            "label": f"{profile}|cal={int(brunel)}|g={g_inh}|ext={ext_gain}",
            "ei_profile": profile,
            "brunel_calibrated": brunel,
            "g_inh": g_inh,
            "ext_gain": ext_gain,
            "e_rate_stim": avg(("stim_driven", "e_rate_mean")),
            "i_rate_stim": avg(("stim_driven", "i_rate_mean")),
            "e_silent_stim": avg(("stim_driven", "e_silent_frac")),
            "e_sat_stim": avg(("stim_driven", "e_saturated_frac")),
            "golomb_e_stim": avg(("stim_driven", "golomb_sync_e")),
            "isi_cv_stim": avg(("stim_driven", "isi_cv_e")),
            "ei_curr_ratio": avg(("stim_driven", "ei_current_ratio_on_e")),
            "e_rate_spont": avg(("post_kick_spont", "e_rate_mean")),
            "e_sat_spont": avg(("post_kick_spont", "e_saturated_frac")),
            "sep_cos_mean": avg(("separability_26char", "cos_mean")),
            "sep_cos_max": avg(("separability_26char", "cos_max")),
            "ms_per_tick": float(np.mean([float(x["ms_per_tick"]) for x in grp])),
        }
        # Strict non-saturated balanced criteria (BIO-0027)
        summary["meets_balance_gate"] = bool(
            0.02 <= summary["e_rate_stim"] <= 0.14
            and summary["e_sat_stim"] < 0.05
            and summary["e_sat_spont"] < 0.05
            and summary["sep_cos_mean"] < 0.75
            and summary["e_silent_stim"] < 0.75
        )
        summaries.append(summary)
        print(
            f"{summary['label']:36s} | E={summary['e_rate_stim']:.4f} I={summary['i_rate_stim']:.4f} "
            f"| sil={summary['e_silent_stim']:.3f} sat={summary['e_sat_stim']:.3f} "
            f"| chi={summary['golomb_e_stim']:.3f} cv={summary['isi_cv_stim']:.3f} "
            f"| cos={summary['sep_cos_mean']:.3f} | gate={summary['meets_balance_gate']}"
        )

    peak_vram_mib = float(torch.cuda.max_memory_allocated(0) / (1024 * 1024))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "M0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "peak_vram_mib": peak_vram_mib,
        "elapsed_s": float(time.perf_counter() - t_start),
        "summaries": summaries,
        "raw_runs": raw_runs,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s, peak VRAM {peak_vram_mib:.1f} MiB)")


if __name__ == "__main__":
    main()
