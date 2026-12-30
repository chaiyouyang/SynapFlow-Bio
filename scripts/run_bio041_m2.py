"""Bio 0.4.1 Stage M2: identifiable random-position autonomous PBWM (4-group ablation + counterfactual)."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio041 import Bio041Config, Provenance, SpikingSubstrate041

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.1" / "m2_results.json"
SEEDS = [301, 302, 303]
DISTRACTORS = list("cdefghjkmnpq")
GAPS = [4, 8, 16]


def sample_episode(rng: np.random.Generator, gap: int) -> tuple[str, str, int, str]:
    """Return (full_stream_before_query, cue_char, cue_pos, target_char)."""
    cue_pos = int(rng.integers(0, 4))
    cue = "A" if float(rng.random()) < 0.5 else "B"
    pre = rng.choice(DISTRACTORS, size=cue_pos, replace=True).tolist()
    post = rng.choice(DISTRACTORS, size=gap, replace=True).tolist()
    stream = "".join(pre) + cue + "".join(post) + "?"
    target = "X" if cue == "A" else "Y"
    return stream, cue, cue_pos, target


def run_pbwm_mode(
    mode: str,
    seed: int,
    n_train: int = 260,
    n_eval_per_gap: int = 24,
) -> dict[str, object]:
    cfg = Bio041Config(
        seed=seed,
        device="cuda:0",
        ei_profile="balanced_80_20",
        brunel_calibrated=True,
        t_frame=8,
        g_inh=1.0,
        bg_drive=0.22,
        bg_noise_std=0.04,
        eta_readout=0.22,
        eta_hidden=0.03,
        eta_gate=0.25 if mode != "frozen_gate" else 0.0,
        rho_hold=0.99,
        rho_neutral=0.80,
        wm_drive_gain=1.35,
        gate_eps=0.22 if mode != "frozen_gate" else 0.0,
        temp_sm=2.0,
    )
    net = SpikingSubstrate041(cfg)
    rng = np.random.default_rng(seed + 404)
    reward_pool: list[float] = []

    train_hist_acc: list[float] = []
    block_hits = 0
    block_n = 0
    for ep in range(n_train):
        gap = GAPS[ep % len(GAPS)]
        stream, _cue, _pos, target = sample_episode(rng, gap=gap)
        ids = net.codec.encode_ids(stream)
        tgt_id = net.codec.encode_ids(target)[0]

        net.reset_dynamics(reset_wm=True)
        seal = None
        for idx, tid in enumerate(ids):
            seal, _ = net.run_frame_char(tid, add_noise=True, reset_elig_on_start=False)
            # Autonomous gate step ONLY reads neural activity ctx_act (NO cue pos, NO cue label!)
            if idx < len(ids) - 1:
                net.autonomous_gate_step(tid, seal.ctx_act, explore=(mode != "frozen_gate"))
        assert seal is not None
        ok = (not seal.decode.is_zero) and (seal.decode.token_id == tgt_id)
        reward = 1.0 if ok else -1.0
        reward_pool.append(reward)

        # Update readout/network from sealed prediction at '?'
        net.apply_eprop_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV)
        # Update gate weights with real or shuffled delayed reward M
        if mode == "trained_PBWM":
            net.apply_gate_reward(reward)
        elif mode == "shuffled_reward_M":
            shuf_m = float(reward_pool[int(rng.integers(0, len(reward_pool)))])
            net.apply_gate_reward(shuf_m)
        else:
            net.e_gate.zero_()
            net.e_b_gate.zero_()

        block_hits += int(ok)
        block_n += 1
        if block_n == 30:
            train_hist_acc.append(block_hits / block_n)
            block_hits = 0
            block_n = 0

    # Evaluate across gaps 4, 8, 16 + cue-flip counterfactual
    acc_by_gap: dict[str, float] = {}
    cf_flip_ok = 0
    cf_total = 0
    zero_cnt = 0
    total_eval = 0
    gate_counts = {-1: 0, 0: 0, 1: 0, 2: 0}

    with net.eval_context():
        for gap in GAPS:
            hits = 0
            for _ in range(n_eval_per_gap):
                stream, cue, cue_pos, target = sample_episode(rng, gap=gap)
                ids = net.codec.encode_ids(stream)
                tgt_id = net.codec.encode_ids(target)[0]
                net.reset_dynamics(reset_wm=True)
                seal = None
                for idx, tid in enumerate(ids):
                    seal, _ = net.run_frame_char(tid, add_noise=False, reset_elig_on_start=False)
                    if idx < len(ids) - 1:
                        ginfo = net.autonomous_gate_step(tid, seal.ctx_act, explore=False)
                        gate_counts[int(ginfo["eff_action"])] += 1
                assert seal is not None
                if seal.decode.is_zero:
                    zero_cnt += 1
                total_eval += 1
                pred1 = seal.decode.token_id
                if (not seal.decode.is_zero) and pred1 == tgt_id:
                    hits += 1

                # Counterfactual: flip cue 'A' <-> 'B' at same stream position
                flipped_cue = "B" if cue == "A" else "A"
                flipped_stream = stream[:cue_pos] + flipped_cue + stream[cue_pos + 1 :]
                f_ids = net.codec.encode_ids(flipped_stream)
                f_tgt = net.codec.encode_ids("Y" if flipped_cue == "B" else "X")[0]
                net.reset_dynamics(reset_wm=True)
                f_seal = None
                for idx, tid in enumerate(f_ids):
                    f_seal, _ = net.run_frame_char(tid, add_noise=False, reset_elig_on_start=False)
                    if idx < len(f_ids) - 1:
                        net.autonomous_gate_step(tid, f_seal.ctx_act, explore=False)
                assert f_seal is not None
                if (
                    (not seal.decode.is_zero)
                    and (not f_seal.decode.is_zero)
                    and pred1 == tgt_id
                    and f_seal.decode.token_id == f_tgt
                ):
                    cf_flip_ok += 1
                cf_total += 1
            acc_by_gap[str(gap)] = hits / n_eval_per_gap

    g_tot = max(1, sum(gate_counts.values()))
    return {
        "mode": mode,
        "seed": seed,
        "train_curve_30ep": train_hist_acc,
        "acc_by_gap": acc_by_gap,
        "acc_mean": float(np.mean(list(acc_by_gap.values()))),
        "cue_flip_cf_rate": cf_flip_ok / max(1, cf_total),
        "zero_spike_rate": zero_cnt / max(1, total_eval),
        "gate_action_fracs": {
            "neutral": gate_counts[-1] / g_tot,
            "maintain": gate_counts[0] / g_tot,
            "write": gate_counts[1] / g_tot,
            "clear": gate_counts[2] / g_tot,
        },
    }


def run_ngram2(seed: int, n_train: int = 180, n_eval_per_gap: int = 24) -> dict[str, object]:
    rng = np.random.default_rng(seed + 404)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for ep in range(n_train):
        gap = GAPS[ep % len(GAPS)]
        stream, _cue, _pos, target = sample_episode(rng, gap=gap)
        counts[stream[-2:]][target] += 1
    acc_by_gap: dict[str, float] = {}
    for gap in GAPS:
        hits = 0
        for _ in range(n_eval_per_gap):
            stream, _cue, _pos, target = sample_episode(rng, gap=gap)
            c = counts.get(stream[-2:])
            pred = c.most_common(1)[0][0] if c else "X"
            hits += int(pred == target)
        acc_by_gap[str(gap)] = hits / n_eval_per_gap
    return {
        "mode": "ngram_2",
        "seed": seed,
        "acc_by_gap": acc_by_gap,
        "acc_mean": float(np.mean(list(acc_by_gap.values()))),
        "cue_flip_cf_rate": 0.0,
        "zero_spike_rate": 0.0,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for M2"
    torch.cuda.set_device(0)
    t0 = time.perf_counter()

    modes = ["trained_PBWM", "frozen_gate", "shuffled_reward_M", "ngram_2"]
    raw: dict[str, list[dict[str, object]]] = {m: [] for m in modes}
    summary: dict[str, dict[str, float]] = {}

    for mode in modes:
        print(f"\n=== M2 Mode: {mode} ===")
        for seed in SEEDS:
            if mode == "ngram_2":
                r = run_ngram2(seed)
            else:
                r = run_pbwm_mode(mode, seed)
            raw[mode].append(r)
            abg = r["acc_by_gap"]
            gf = r.get("gate_action_fracs", {})
            gstr = f" | g(N={gf['neutral']:.2f},M={gf['maintain']:.2f},W={gf['write']:.2f},C={gf['clear']:.2f})" if gf else ""
            print(
                f"  seed={seed} | gap4={abg['4']:.2f} gap8={abg['8']:.2f} gap16={abg['16']:.2f} "  # type: ignore[index]
                f"| mean={r['acc_mean']:.3f} | cf_flip={r['cue_flip_cf_rate']:.3f} | zero={r['zero_spike_rate']:.3f}{gstr}"
            )
        rows = raw[mode]
        summary[mode] = {
            "gap_4": float(np.mean([r["acc_by_gap"]["4"] for r in rows])),  # type: ignore[index]
            "gap_8": float(np.mean([r["acc_by_gap"]["8"] for r in rows])),  # type: ignore[index]
            "gap_16": float(np.mean([r["acc_by_gap"]["16"] for r in rows])),  # type: ignore[index]
            "acc_mean": float(np.mean([r["acc_mean"] for r in rows])),
            "cue_flip_cf_rate": float(np.mean([r["cue_flip_cf_rate"] for r in rows])),
            "zero_spike_rate": float(np.mean([r["zero_spike_rate"] for r in rows])),
        }

    peak_vram_mib = float(torch.cuda.max_memory_allocated(0) / (1024 * 1024))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "M2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "peak_vram_mib": peak_vram_mib,
        "elapsed_s": float(time.perf_counter() - t0),
        "summary": summary,
        "raw": raw,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s, peak VRAM {peak_vram_mib:.1f} MiB)")


if __name__ == "__main__":
    main()
