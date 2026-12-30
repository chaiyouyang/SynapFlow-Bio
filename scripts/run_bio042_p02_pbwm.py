"""Bio 0.4.2 Stage P0-2: fixed on-policy 4-action PBWM, low-dim bottleneck, TD-critic, and paired shuffle_rng."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio042 import Provenance, SynapGenesisConfig, SynapGenesisSubstrate

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.2" / "p02_pbwm_results.json"
SEEDS = [301, 302, 303]
DISTRACTORS = list("cdefghjkmnpq")
GAPS = [4, 8, 16]


def build_episodes(seed: int, n_train: int = 240, n_eval_per_gap: int = 24) -> tuple[list[tuple[str, str, int, str]], list[tuple[str, str, int, str, int]]]:
    """Build exact paired train & eval episode streams shared across ALL modes."""
    rng = np.random.default_rng(seed + 404)
    train_eps = []
    for ep in range(n_train):
        gap = GAPS[ep % len(GAPS)]
        cue_pos = int(rng.integers(0, 4))
        cue = "A" if float(rng.random()) < 0.5 else "B"
        stream = "".join(rng.choice(DISTRACTORS, size=cue_pos)) + cue + "".join(rng.choice(DISTRACTORS, size=gap)) + "?"
        train_eps.append((stream, cue, cue_pos, "X" if cue == "A" else "Y"))

    eval_eps = []
    for gap in GAPS:
        for _ in range(n_eval_per_gap):
            cue_pos = int(rng.integers(0, 4))
            cue = "A" if float(rng.random()) < 0.5 else "B"
            stream = "".join(rng.choice(DISTRACTORS, size=cue_pos)) + cue + "".join(rng.choice(DISTRACTORS, size=gap)) + "?"
            eval_eps.append((stream, cue, cue_pos, "X" if cue == "A" else "Y", gap))
    return train_eps, eval_eps


def run_mode(mode: str, seed: int, device: str = "cuda:0") -> dict[str, object]:
    train_eps, eval_eps = build_episodes(seed)
    # Dedicated independent shuffle RNG so train/eval streams stay 100% paired
    shuffle_rng = np.random.default_rng(seed + 808)

    gate_mode = "onpolicy_4act_full"
    if mode in ("onpolicy_4act_lowdim", "shuffled_reward_M", "frozen_gate"):
        gate_mode = "onpolicy_4act_lowdim"
    elif mode == "onpolicy_4act_lowdim_td":
        gate_mode = "onpolicy_4act_lowdim_td"

    cfg = SynapGenesisConfig(
        seed=seed,
        device=device,
        pop_k=1,
        t_frame=8,
        tau_min=2.0,
        tau_max=32.0,
        g_inh=1.0,
        bg_drive=0.22,
        bg_noise_std=0.04,
        eta_readout=0.22,
        eta_hidden=0.03,
        use_out_wta=False,
        use_out_homeo=False,
        gate_mode=gate_mode,
        eta_gate=0.10 if mode != "frozen_gate" else 0.0,
        eta_critic=0.06 if mode != "frozen_gate" else 0.0,
        rho_hold=0.995,
        rho_neutral=0.80,
        wm_drive_gain=1.45,
        temp_sm=2.0,
    )
    net = SynapGenesisSubstrate(cfg)
    reward_hist: list[float] = []

    for stream, _cue, _pos, target in train_eps:
        ids = net.codec.encode_ids(stream)
        tgt_id = net.codec.encode_ids(target)[0]
        net.reset_dynamics(reset_wm=True)
        seal = None
        for idx, tid in enumerate(ids):
            seal = net.run_frame_char(tid, add_noise=True, tie_mode="ttfs_tie")
            if idx < len(ids) - 1:
                net.autonomous_gate_step(
                    tid,
                    seal.ctx_act,
                    explore=(mode != "frozen_gate"),
                    td_step_update=(mode == "onpolicy_4act_lowdim_td" and idx > 0),
                )
        assert seal is not None
        ok = (not seal.decode.is_zero) and (seal.decode.token_id == tgt_id)
        reward = 1.0 if ok else -1.0
        reward_hist.append(reward)
        net.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV)

        if mode == "frozen_gate":
            net.e_gate.zero_()
            net.e_b_gate.zero_()
            net.e_critic.zero_()
            net.e_b_critic.zero_()
        elif mode == "shuffled_reward_M":
            shuf_m = float(reward_hist[int(shuffle_rng.integers(0, len(reward_hist)))])
            net.apply_gate_reward(shuf_m)
        else:
            net.apply_gate_reward(reward)

    # Eval with separate cue-frame vs distractor-frame action distributions
    gap_hits: dict[int, list[int]] = defaultdict(list)
    cf_ok = zeros = 0
    cue_acts = Counter()
    dist_acts = Counter()
    tie_rng = np.random.default_rng(seed + 909)

    with net.eval_context():
        for stream, cue, cue_pos, target, gap in eval_eps:
            ids = net.codec.encode_ids(stream)
            tgt_id = net.codec.encode_ids(target)[0]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for idx, tid in enumerate(ids):
                seal = net.run_frame_char(tid, add_noise=False, tie_mode="ttfs_tie", tie_rng=tie_rng)
                if idx < len(ids) - 1:
                    gi = net.autonomous_gate_step(tid, seal.ctx_act, explore=False)
                    (cue_acts if idx == cue_pos else dist_acts)[int(gi["action"])] += 1
            assert seal is not None
            zeros += int(seal.decode.is_zero)
            p1 = seal.decode.token_id
            gap_hits[gap].append(int((not seal.decode.is_zero) and p1 == tgt_id))

            # Counterfactual cue flip
            fcue = "B" if cue == "A" else "A"
            f_ids = net.codec.encode_ids(stream[:cue_pos] + fcue + stream[cue_pos + 1 :])
            f_tgt = net.codec.encode_ids("Y" if fcue == "B" else "X")[0]
            net.reset_dynamics(reset_wm=True)
            f_seal = None
            for idx, tid in enumerate(f_ids):
                f_seal = net.run_frame_char(tid, add_noise=False, tie_mode="ttfs_tie", tie_rng=tie_rng)
                if idx < len(f_ids) - 1:
                    net.autonomous_gate_step(tid, f_seal.ctx_act, explore=False)
            assert f_seal is not None
            if (not seal.decode.is_zero) and (not f_seal.decode.is_zero) and p1 == tgt_id and f_seal.decode.token_id == f_tgt:
                cf_ok += 1

    def fracs(c: Counter) -> dict[str, float]:
        t = max(1, sum(c.values()))
        return {"M": c[0] / t, "W": c[1] / t, "C": c[2] / t, "N": c[3] / t}

    acc_by_gap = {str(g): float(np.mean(gap_hits[g])) for g in GAPS}
    return {
        "mode": mode,
        "seed": seed,
        "acc_by_gap": acc_by_gap,
        "acc_mean": float(np.mean(list(acc_by_gap.values()))),
        "cue_flip_cf_rate": cf_ok / len(eval_eps),
        "zero_spike_rate": zeros / len(eval_eps),
        "cue_gate_fracs": fracs(cue_acts),
        "dist_gate_fracs": fracs(dist_acts),
    }


def run_ngram2(seed: int) -> dict[str, object]:
    train_eps, eval_eps = build_episodes(seed)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for stream, _c, _p, target in train_eps:
        counts[stream[-2:]][target] += 1
    gap_hits: dict[int, list[int]] = defaultdict(list)
    for stream, _c, _p, target, gap in eval_eps:
        c = counts.get(stream[-2:])
        pred = c.most_common(1)[0][0] if c else "X"
        gap_hits[gap].append(int(pred == target))
    acc_by_gap = {str(g): float(np.mean(gap_hits[g])) for g in GAPS}
    return {
        "mode": "ngram_2",
        "seed": seed,
        "acc_by_gap": acc_by_gap,
        "acc_mean": float(np.mean(list(acc_by_gap.values()))),
        "cue_flip_cf_rate": 0.0,
        "zero_spike_rate": 0.0,
    }


def main() -> None:
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    dev_idx = 1 if device == "cuda:1" else 0
    torch.cuda.set_device(dev_idx)
    t0 = time.perf_counter()

    modes = [
        "onpolicy_4act_full",
        "onpolicy_4act_lowdim",
        "onpolicy_4act_lowdim_td",
        "frozen_gate",
        "shuffled_reward_M",
        "ngram_2",
    ]
    raw: dict[str, list[dict[str, object]]] = {m: [] for m in modes}
    summary: dict[str, dict[str, float]] = {}

    for mode in modes:
        print(f"\n=== P0-2 Mode: {mode} ({device}) ===")
        for seed in SEEDS:
            r = run_ngram2(seed) if mode == "ngram_2" else run_mode(mode, seed, device=device)
            raw[mode].append(r)
            abg = r["acc_by_gap"]
            extra = ""
            if "cue_gate_fracs" in r:
                cg, dg = r["cue_gate_fracs"], r["dist_gate_fracs"]
                extra = f" | cue(W={cg['W']:.2f},M={cg['M']:.2f}) dist(W={dg['W']:.2f},M={dg['M']:.2f},N={dg['N']:.2f})"  # type: ignore[index]
            print(
                f"  seed={seed} | g4={abg['4']:.2f} g8={abg['8']:.2f} g16={abg['16']:.2f} "  # type: ignore[index]
                f"| mean={r['acc_mean']:.3f} | cf={r['cue_flip_cf_rate']:.3f}{extra}"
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

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx),
        "seeds": SEEDS,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)),
        "summary": summary,
        "raw": raw,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
