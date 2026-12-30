"""Bio 0.4.4 Stage P0-3: Fixed-budget (131,072) pruning + rewiring with rare-anchor protection + capacity diagnostic."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio044 import Provenance, SynapGenesis044Config, SynapGenesis044Substrate

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.4"

# 12 frequent pairs + 4 rare anchor pairs (exposed 1/5 as often!)
FREQ_KEYS = list("abcdefghijkl")
FREQ_VALS = list("ABCDEFGHIJKL")
RARE_KEYS = list("wxyz")
RARE_VALS = list("WXYZ")

MAIN_GROUPS = [
    "fixed_131k",
    "rand_prune_rand_regrow",
    "low_contrib_prune_rand_regrow",
    "low_contrib_prune_local_err_regrow",
]
DIAG_GROUPS = [
    "grow_only_133760",
    "fixed_133760",
]


def eval_set(net: SynapGenesis044Substrate, keys: list[str], vals: list[str], seed: int) -> float:
    tie_rng = np.random.default_rng(seed + 888)
    hits = 0
    with net.eval_context():
        for k, v in zip(keys, vals):
            kid = net.codec.encode_ids(k)[0]
            vid = net.codec.encode_ids(v)[0]
            net.reset_dynamics(reset_wm=True)
            seal = net.run_frame_char(kid, add_noise=False, tie_rng=tie_rng)
            hits += int((not seal.decode.is_zero) and seal.decode.token_id == vid)
    return float(hits / len(keys))


def run_group(group: str, seed: int, device: str, epochs: int = 24) -> dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 321)
    init_syn = 133_760 if group == "fixed_133760" else 131_072
    cfg = SynapGenesis044Config(
        seed=seed,
        device=device,
        pop_k=8,
        t_frame=8,
        n_synapses_init=init_syn,
        use_out_homeo=True,
        eta_readout=0.26,
        eta_hidden=0.04,
        sprout_max_per_cycle=16,
        sprout_cap_syn=133_760,
        theta_sprout=0.02,
    )
    net = SynapGenesis044Substrate(cfg)
    step_idx = 0
    rare_mid = 0.0
    for ep in range(epochs):
        # All 12 frequent pairs every epoch; 4 rare pairs every 5th epoch (1/5 exposure)
        pairs = [(k, v, False) for k, v in zip(FREQ_KEYS, FREQ_VALS)]
        if ep % 5 == 0:
            pairs.extend([(k, v, True) for k, v in zip(RARE_KEYS, RARE_VALS)])
        order = rng.permutation(len(pairs))
        last_seal = None
        for idx in order:
            k, v, is_rare = pairs[int(idx)]
            kid = net.codec.encode_ids(k)[0]
            vid = net.codec.encode_ids(v)[0]
            net.reset_dynamics(reset_wm=True)
            seal = net.run_frame_char(kid, add_noise=True)
            net.apply_synapgenesis_update(seal, vid, mode="hybrid", provenance=Provenance.REAL_ENV, is_rare_event=is_rare)
            last_seal = seal
            step_idx += 1

        if last_seal is not None and ep >= 2:
            if group in ("rand_prune_rand_regrow", "low_contrib_prune_rand_regrow", "low_contrib_prune_local_err_regrow"):
                net.rewire_fixed_budget(last_seal, mode=group, n_rewire=128, step_idx=step_idx, provenance=Provenance.REAL_ENV)
            elif group == "grow_only_133760":
                for _ in range(10):
                    net.autonomous_sprout_synapses(last_seal, provenance=Provenance.REAL_ENV)

        if ep == 10:
            rare_mid = eval_set(net, RARE_KEYS, RARE_VALS, seed)

    freq_acc = eval_set(net, FREQ_KEYS, FREQ_VALS, seed)
    rare_acc = eval_set(net, RARE_KEYS, RARE_VALS, seed)
    all_acc = (freq_acc * len(FREQ_KEYS) + rare_acc * len(RARE_KEYS)) / (len(FREQ_KEYS) + len(RARE_KEYS))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    mean_lifetime = float(net.pruned_lifetime_sum / max(1, net.total_pruned)) if net.total_pruned > 0 else float(step_idx)
    turnover_rate = float(net.total_rewired / max(1, net.n_syn))
    return {
        "group": group,
        "seed": seed,
        "final_n_syn": int(net.n_syn),
        "freq_acc": freq_acc,
        "rare_mid_acc": rare_mid,
        "rare_final_acc": rare_acc,
        "rare_anchor_damage": float(max(0.0, rare_mid - rare_acc)),
        "all_acc": all_acc,
        "acc_per_1k_syn": float(all_acc / (net.n_syn / 1000.0)),
        "total_pruned": int(net.total_pruned),
        "total_rewired": int(net.total_rewired),
        "sprouted_count": int(net.sprouted_count),
        "mean_syn_lifetime": mean_lifetime,
        "turnover_rate": turnover_rate,
        "wall_ms": wall_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="301,302,303,304,305")
    parser.add_argument("--out", default=str(OUT_DIR / "p03_rewire_results.json"))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    summaries: dict[str, dict[str, float]] = {}
    raw: dict[str, list[dict[str, object]]] = {}
    for g in MAIN_GROUPS + DIAG_GROUPS:
        rows = [run_group(g, s, dev) for s in seeds]
        raw[g] = rows
        sm = {
            k: float(np.mean([float(r[k]) for r in rows]))
            for k in ("final_n_syn", "freq_acc", "rare_mid_acc", "rare_final_acc", "rare_anchor_damage",
                      "all_acc", "acc_per_1k_syn", "mean_syn_lifetime", "turnover_rate", "wall_ms")
        }
        sm["all_acc_std"] = float(np.std([float(r["all_acc"]) for r in rows]))
        sm["track"] = 0.0 if g in MAIN_GROUPS else 1.0
        summaries[g] = sm
        tag = "MAIN" if g in MAIN_GROUPS else "DIAG"
        print(
            f"  [{tag}] {g:36s} | syn={sm['final_n_syn']:.0f} | all={sm['all_acc']:.3f}±{sm['all_acc_std']:.3f} "
            f"(freq={sm['freq_acc']:.3f} rare={sm['rare_final_acc']:.3f} dmg={sm['rare_anchor_damage']:.3f}) "
            f"| turn={sm['turnover_rate']:.4f} life={sm['mean_syn_lifetime']:.1f} {sm['wall_ms']:.0f}ms"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "P0-3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "main_groups": MAIN_GROUPS,
        "capacity_diag_groups": DIAG_GROUPS,
        "summaries": summaries,
        "raw": raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
