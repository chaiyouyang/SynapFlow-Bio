"""Bio 0.4.7 Stage 5: 3-seed full-chapter Alice (Ch. XI/XII) + cross-book transfer to Sherlock Holmes (#1661 Ch.1/2).

Strictly fits ALL n-gram baselines on Alice train split ONLY (never refit on Sherlock, BIO-0047 §5).
Strictly separates 3 BPC columns:
  1. Full-Pass Char-Weighted Online BPC
  2. Frozen Full-Chapter Eval BPC
  3. Short-Window Min BPC (1,000-char windows)
Tests 2x2 transfer on Sherlock: W_long frozen + fast_hebbian OFF/ON x per-chapter reset / cross-chapter continuous.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio047 import (
    Provenance,
    SynapGenesis047Config,
    SynapGenesis047Substrate,
    cluster_bootstrap_ci,
    cosine_lr_scale,
    ngram_baseline_bpc,
)

CORPORA_DIR = Path("/data/synapflow-bio/corpora")
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.7"


def _load_corpora() -> dict[str, str]:
    data = {
        "alice_train": (CORPORA_DIR / "alice_train.txt").read_text(encoding="utf-8"),
        "alice_val": (CORPORA_DIR / "alice_val.txt").read_text(encoding="utf-8"),
        "alice_heldout": (CORPORA_DIR / "alice_heldout.txt").read_text(encoding="utf-8"),
        "sherlock_ch1": (CORPORA_DIR / "sherlock_ch1.txt").read_text(encoding="utf-8"),
        "sherlock_ch2": (CORPORA_DIR / "sherlock_ch2.txt").read_text(encoding="utf-8"),
    }
    return data


def _run_pass_train(
    net: SynapGenesis047Substrate,
    text: str,
    pass_idx: int,
    total_passes: int,
    t_frame: int,
    use_cosine: bool,
    min_lr_ratio: float,
    seg_size: int = 20_000,
    win_size: int = 1_000,
) -> dict[str, object]:
    ids = net.codec.encode_ids(text)
    n = len(ids) - 1
    total_steps = total_passes * n
    net.reset_dynamics(reset_wm=True, reset_fast=True)

    bpc_sum = 0.0
    hits = 0
    win_bpcs: list[float] = []
    w_sum = 0.0
    w_cnt = 0
    seg_bpcs: list[dict[str, float | int]] = []
    s_sum = 0.0
    s_hits = 0
    s_cnt = 0

    for pos in range(n):
        g_step = pass_idx * n + pos
        lr_sc = cosine_lr_scale(g_step, total_steps, min_ratio=min_lr_ratio) if use_cosine else 1.0
        seal = net.step_frame_with_wm(
            ids[pos], wm_policy_mode="no_wm", t_frame=t_frame,
            add_noise=True, explore=False, sample_idx=g_step // 1000, step_idx=g_step % 1000,
            allow_fast_write=False, freeze_r_bar_fast=False,
        )
        b, h = net.score_next_char_bpc(seal, ids[pos + 1])
        net.apply_synapgenesis_update(
            seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV,
            wm_policy_mode="no_wm", update_wm_gate=False, lr_scale=lr_sc,
        )
        bpc_sum += b
        hits += h
        w_sum += b
        w_cnt += 1
        s_sum += b
        s_hits += h
        s_cnt += 1
        if w_cnt >= win_size:
            win_bpcs.append(float(w_sum / w_cnt))
            w_sum = 0.0
            w_cnt = 0
        if s_cnt >= seg_size:
            seg_bpcs.append({"start": pos + 1 - s_cnt, "end": pos + 1, "bpc": float(s_sum / s_cnt), "acc": float(s_hits / s_cnt)})
            s_sum = 0.0
            s_hits = 0
            s_cnt = 0
    if s_cnt > 0:
        seg_bpcs.append({"start": n - s_cnt, "end": n, "bpc": float(s_sum / s_cnt), "acc": float(s_hits / s_cnt)})
    if w_cnt > 0 and not win_bpcs:
        win_bpcs.append(float(w_sum / w_cnt))

    return {
        "n_chars": n,
        "full_pass_weighted_online_bpc": float(bpc_sum / n),
        "full_pass_weighted_online_acc": float(hits / n),
        "short_window_min_bpc": float(min(win_bpcs)),
        "short_window_max_bpc": float(max(win_bpcs)),
        "segments": seg_bpcs,
        "region_diag": net.region_diagnostics(),
    }


def _eval_sherlock_2x2(
    net: SynapGenesis047Substrate,
    ch1: str,
    ch2: str,
    t_frame: int,
) -> dict[str, object]:
    """2x2 cross-book transfer on Sherlock Ch.1 & Ch.2 with W_long strictly frozen:
       fast_hebbian: OFF vs ON (delayed, ctx_rec_plus_c2o)
       state_mode: per_chapter_reset vs cross_chapter_continuous
    """
    out: dict[str, object] = {}
    base_snap = net.snapshot_full_state()
    w_ref = net.syn_w.clone()

    # Keep r_bar_fast aligned with trained Alice r_bar
    net.r_bar_fast.copy_(net.r_bar)
    base_scope = str(net.cfg.fast_hebbian_scope)
    base_snap = net.snapshot_full_state()

    for fh_on in (False, True):
        for cont in (False, True):
            key = f"fast_{'ON' if fh_on else 'OFF'}__state_{'continuous' if cont else 'reset'}"
            if net.cfg.fast_hebbian_scope != base_scope:
                net.set_fast_hebbian_mode("off", scope=base_scope)
            net.restore_full_state(base_snap)
            if fh_on:
                net.set_fast_hebbian_mode("delayed", scope="ctx_rec_plus_c2o", write_phase="input_only")
                net.reset_fast_memory()
            else:
                net.set_fast_hebbian_mode("off")
            r1 = net.eval_stream_bpc_full(ch1, t_frame=t_frame, reset_before=True, allow_fast_update=fh_on)
            r2 = net.eval_stream_bpc_full(ch2, t_frame=t_frame, reset_before=(not cont), allow_fast_update=fh_on)
            # Verify W_long strictly untouched
            w_drift = float(torch.linalg.vector_norm(net.syn_w - w_ref).item())
            assert w_drift == 0.0, f"W_long drifted during frozen transfer: {w_drift}"
            n_tot = int(r1["n_chars"]) + int(r2["n_chars"])  # type: ignore[arg-type]
            w_bpc = (float(r1["bpc"]) * int(r1["n_chars"]) + float(r2["bpc"]) * int(r2["n_chars"])) / max(1, n_tot)  # type: ignore[arg-type]
            w_acc = (float(r1["acc"]) * int(r1["n_chars"]) + float(r2["acc"]) * int(r2["n_chars"])) / max(1, n_tot)  # type: ignore[arg-type]
            out[key] = {
                "ch1": {"n_chars": r1["n_chars"], "frozen_full_bpc": r1["bpc"], "acc": r1["acc"], "window_min_bpc": r1["window_min_bpc"]},
                "ch2": {"n_chars": r2["n_chars"], "frozen_full_bpc": r2["bpc"], "acc": r2["acc"], "window_min_bpc": r2["window_min_bpc"]},
                "combined_weighted_bpc": float(w_bpc),
                "combined_weighted_acc": float(w_acc),
                "w_long_drift_l2": w_drift,
                "fast_write_count": int(r2["fast_write_count"]),  # type: ignore[arg-type]
            }
    if net.cfg.fast_hebbian_scope != base_scope:
        net.set_fast_hebbian_mode("off", scope=base_scope)
    net.restore_full_state(base_snap)
    return out


def run_arm_seed(
    arm_name: str,
    seed: int,
    device: str,
    corpora: dict[str, str],
    t_frame: int = 8,
    n_passes: int = 2,
    run_sherlock_2x2: bool = True,
) -> dict[str, object]:
    if arm_name == "const_low_lr":
        eta_ro, eta_hd, use_cos, min_rat, reg_bg = 0.05, 0.010, False, 1.0, "global_zero"
    elif arm_name == "cosine_lr":
        eta_ro, eta_hd, use_cos, min_rat, reg_bg = 0.08, 0.016, True, 0.1875, "global_zero"
    elif arm_name == "region_adapt_cosine":
        eta_ro, eta_hd, use_cos, min_rat, reg_bg = 0.08, 0.016, True, 0.1875, "region_adaptive"
    else:
        raise ValueError(f"Unknown arm: {arm_name}")

    t0 = time.time()
    cfg = SynapGenesis047Config(
        seed=seed, device=device, t_frame=t_frame, bg_drive=0.0,
        use_pre_centered_elig=True, wm_policy_mode="no_wm",
        eta_readout=eta_ro, eta_hidden=eta_hd, eta_inh=0.004, eta_decorr=0.002,
        region_bg_mode=reg_bg, adapt_char_out_bg=False,
        eta_h=0.20, lam_z_fast=0.88, rho_h=0.95,
    )
    net = SynapGenesis047Substrate(cfg)
    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.reset_peak_memory_stats(device)

    passes: list[dict[str, object]] = []
    for p_i in range(n_passes):
        p_res = _run_pass_train(net, corpora["alice_train"], p_i, n_passes, t_frame, use_cos, min_rat)
        with net.eval_context():
            val_ev = net.eval_stream_bpc_full(corpora["alice_val"], t_frame=t_frame, reset_before=True, allow_fast_update=False)
            hld_ev = net.eval_stream_bpc_full(corpora["alice_heldout"], t_frame=t_frame, reset_before=True, allow_fast_update=False)
        p_res["alice_val_frozen_full"] = {"n_chars": val_ev["n_chars"], "bpc": val_ev["bpc"], "acc": val_ev["acc"], "window_min_bpc": val_ev["window_min_bpc"]}
        p_res["alice_heldout_frozen_full"] = {"n_chars": hld_ev["n_chars"], "bpc": hld_ev["bpc"], "acc": hld_ev["acc"], "window_min_bpc": hld_ev["window_min_bpc"]}
        passes.append(p_res)
        print(
            f"[{arm_name:20s} s={seed} P{p_i+1}] "
            f"online_w={p_res['full_pass_weighted_online_bpc']:.4f}({p_res['full_pass_weighted_online_acc']*100:.2f}%) "
            f"win_min={p_res['short_window_min_bpc']:.4f} "
            f"val_full={val_ev['bpc']:.4f} held_full={hld_ev['bpc']:.4f}",
            flush=True,
        )

    sherlock = _eval_sherlock_2x2(net, corpora["sherlock_ch1"], corpora["sherlock_ch2"], t_frame=t_frame) if run_sherlock_2x2 else None
    if sherlock is not None:
        s0 = sherlock["fast_OFF__state_reset"]["combined_weighted_bpc"]  # type: ignore[index]
        s1 = sherlock["fast_ON__state_reset"]["combined_weighted_bpc"]  # type: ignore[index]
        s2 = sherlock["fast_OFF__state_continuous"]["combined_weighted_bpc"]  # type: ignore[index]
        s3 = sherlock["fast_ON__state_continuous"]["combined_weighted_bpc"]  # type: ignore[index]
        print(f"  [Sherlock 2x2 s={seed}] off/rst={s0:.4f} on/rst={s1:.4f} off/cnt={s2:.4f} on/cnt={s3:.4f}", flush=True)

    peak_vram = int(torch.cuda.max_memory_allocated(device)) if (torch.cuda.is_available() and "cuda" in device) else 0
    return {
        "arm": arm_name, "seed": seed, "t_frame": t_frame, "n_passes": n_passes,
        "elapsed_sec": float(time.time() - t0),
        "peak_vram_bytes": peak_vram,
        "passes": passes,
        "sherlock_2x2": sherlock,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, nargs="+", default=["const_low_lr", "cosine_lr", "region_adapt_cosine"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[601, 602, 603])
    ap.add_argument("--t-frame", type=int, default=8)
    ap.add_argument("--n-passes", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda:1")
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "s5_natural_text_3seed.json"))
    args = ap.parse_args()

    corpora = _load_corpora()
    # Fit ALL n-gram baselines STRICTLY on alice_train ONLY (BIO-0047 §5)
    baselines = {
        "alice_val": ngram_baseline_bpc(corpora["alice_train"], corpora["alice_val"]),
        "alice_heldout": ngram_baseline_bpc(corpora["alice_train"], corpora["alice_heldout"]),
        "sherlock_ch1": ngram_baseline_bpc(corpora["alice_train"], corpora["sherlock_ch1"]),
        "sherlock_ch2": ngram_baseline_bpc(corpora["alice_train"], corpora["sherlock_ch2"]),
    }
    print("Alice-train-only n-gram baselines:", json.dumps({k: {m: round(v["bpc"], 4) for m, v in d.items()} for k, d in baselines.items()}), flush=True)

    t0 = time.time()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for arm in args.arms:
        for seed in args.seeds:
            rows.append(run_arm_seed(arm, seed, args.device, corpora, t_frame=args.t_frame, n_passes=args.n_passes))
            # Save partial progress after every completed seed
            partial = {
                "corpus_lens": {k: len(v) for k, v in corpora.items()},
                "baseline_fit_split": "alice_train_ONLY",
                "ngram_baselines": baselines,
                "seeds": args.seeds,
                "arms": args.arms,
                "elapsed_sec": float(time.time() - t0),
                "rows": rows,
                "complete": False,
            }
            out_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")

    summary: dict[str, object] = {}
    for arm in args.arms:
        arows = [r for r in rows if r["arm"] == arm]
        p2_on = [float(r["passes"][-1]["full_pass_weighted_online_bpc"]) for r in arows]  # type: ignore[index]
        p2_min = [float(r["passes"][-1]["short_window_min_bpc"]) for r in arows]  # type: ignore[index]
        p2_val = [float(r["passes"][-1]["alice_val_frozen_full"]["bpc"]) for r in arows]  # type: ignore[index]
        p2_hld = [float(r["passes"][-1]["alice_heldout_frozen_full"]["bpc"]) for r in arows]  # type: ignore[index]
        s_entry: dict[str, object] = {
            "n_seeds": len(arows),
            "p2_online_weighted_bpc_mean": float(np.mean(p2_on)),
            "p2_online_weighted_bpc_ci95": cluster_bootstrap_ci(p2_on, clamp_unit=False),
            "p2_window_min_bpc_mean": float(np.mean(p2_min)),
            "p2_alice_val_frozen_full_bpc_mean": float(np.mean(p2_val)),
            "p2_alice_heldout_frozen_full_bpc_mean": float(np.mean(p2_hld)),
            "p2_alice_heldout_frozen_full_bpc_ci95": cluster_bootstrap_ci(p2_hld, clamp_unit=False),
        }
        sh_keys = list(arows[0]["sherlock_2x2"].keys()) if arows[0]["sherlock_2x2"] else []  # type: ignore[union-attr]
        if sh_keys:
            s_entry["sherlock_2x2"] = {
                k: float(np.mean([float(r["sherlock_2x2"][k]["combined_weighted_bpc"]) for r in arows]))  # type: ignore[index]
                for k in sh_keys
            }
        summary[arm] = s_entry

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus_lens": {k: len(v) for k, v in corpora.items()},
        "baseline_fit_split": "alice_train_ONLY",
        "ngram_baselines": baselines,
        "seeds": args.seeds,
        "arms": args.arms,
        "elapsed_sec": float(time.time() - t0),
        "summary": summary,
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
