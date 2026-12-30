"""Bio 0.4.2 Stage P0-1: <EOS> ID-bias controlled ablation on identical trained snapshots."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio042 import Provenance, SynapGenesisConfig, SynapGenesisSubstrate

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.2" / "p01_eos_results.json"
SEEDS = [301, 302, 303]

TRAIN_SENTENCES = [
    "dax is a fruit.",
    "wug is red.",
    "blick is a tool.",
    "zorp is green.",
]
SEEN_EVAL = [
    ("dax", " is a fruit."),
    ("wug", " is red."),
    ("blick", " is a tool."),
    ("zorp", " is green."),
]
UNSEEN_PREFIX_EVAL = [
    ("ax is ", "a fruit."),
    ("ug is ", "red."),
    ("ick is ", "a tool."),
    ("orp is ", "green."),
]
UNSEEN_ENTITY_EVAL = ["mip is ", "fep is ", "dax and wug "]


def char_prefix_match(pred: str, target: str) -> float:
    if not target:
        return 0.0
    return sum(1 for a, b in zip(pred, target) if a == b) / len(target)


def train_snapshot(seed: int, id_perm_seed: int | None, epochs: int = 90) -> tuple[SynapGenesisSubstrate, float, float]:
    cfg = SynapGenesisConfig(
        seed=seed,
        device="cuda:0",
        pop_k=1,
        expand_out_diag=False,
        t_frame=10,
        tau_min=2.0,
        tau_max=12.0,          # match Bio 0.4.1 M3 exactly for apples-to-apples P0-1 isolation
        g_inh=1.0,
        bg_drive=0.24,
        bg_noise_std=0.04,
        eta_readout=0.24,
        eta_hidden=0.045,
        eta_inh=0.012,
        temp_sm=1.8,
        use_out_wta=False,
        use_out_homeo=False,
        center_out_bias=False,
        id_perm_seed=id_perm_seed,
    )
    net = SynapGenesisSubstrate(cfg)
    rng = np.random.default_rng(seed + 77)
    losses: list[float] = []
    for _ in range(epochs):
        order = rng.permutation(len(TRAIN_SENTENCES))
        ep_loss = 0.0
        n_steps = 0
        for idx in order:
            ids = net.codec.encode_ids(TRAIN_SENTENCES[int(idx)], add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=True, tie_mode="lowest_id")
                st = net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)
                ep_loss += st["loss_ce"]
                n_steps += 1
        losses.append(ep_loss / max(1, n_steps))
    return net, losses[0], losses[-1]


def eval_snapshot(net: SynapGenesisSubstrate, tie_mode: str, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed + 505)
    rows = []
    for prompt, expected in SEEN_EVAL:
        g = net.generate_from_spikes(prompt, max_len=20, tie_mode=tie_mode, tie_rng=rng)
        rows.append({**g, "group": "seen", "expected": expected, "exact": g["text"] == expected, "char_acc": char_prefix_match(str(g["text"]), expected)})
    for prompt, expected in UNSEEN_PREFIX_EVAL:
        g = net.generate_from_spikes(prompt, max_len=20, tie_mode=tie_mode, tie_rng=rng)
        rows.append({**g, "group": "unseen_prefix", "expected": expected, "exact": g["text"] == expected, "char_acc": char_prefix_match(str(g["text"]), expected)})
    for prompt in UNSEEN_ENTITY_EVAL:
        g = net.generate_from_spikes(prompt, max_len=20, tie_mode=tie_mode, tie_rng=rng)
        rows.append({**g, "group": "unseen_entity", "expected": "", "exact": False, "char_acc": 0.0})

    # CI silence audit
    sil_ok = 0
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        for prompt, _ in SEEN_EVAL:
            gs = net.generate_from_spikes(prompt, max_len=20, tie_mode=tie_mode, tie_rng=rng)
            if gs["text"] == "" and gs["stop_reason"] == "silent":
                sil_ok += 1

    n = len(rows)
    tot_steps = sum(int(r["total_gen_steps"]) for r in rows)
    eos_sole = sum(int(r["eos_sole_wins"]) for r in rows)
    eos_in_tie = sum(int(r["eos_in_ties"]) for r in rows)
    eos_tie_sel = sum(int(r["eos_tie_selected"]) for r in rows)
    stop_counts = {"eos": 0, "silent": 0, "hard_cutoff": 0}
    for r in rows:
        stop_counts[str(r["stop_reason"])] += 1

    seen_rows = [r for r in rows if r["group"] == "seen"]
    return {
        "tie_mode": tie_mode,
        "eos_id": net.codec.eos_id,
        "seen_exact": float(np.mean([r["exact"] for r in seen_rows])),
        "seen_char_acc": float(np.mean([r["char_acc"] for r in seen_rows])),
        "mean_len": float(np.mean([r["len"] for r in rows])),
        "zero_len_frac": float(np.mean([r["len"] == 0 for r in rows])),
        "any_tie_frac": float(np.mean([r["tie_steps"] > 0 for r in rows])),
        "all_tie_frac": float(np.mean([(int(r["total_gen_steps"]) > 0 and r["tie_steps"] == r["total_gen_steps"]) for r in rows])),
        "eos_stop_frac": stop_counts["eos"] / n,
        "silent_stop_frac": stop_counts["silent"] / n,
        "hard_cutoff_frac": stop_counts["hard_cutoff"] / n,
        "eos_sole_win_rate": eos_sole / max(1, tot_steps),
        "eos_in_tie_rate": eos_in_tie / max(1, tot_steps),
        "eos_tie_selected_rate": eos_tie_sel / max(1, eos_in_tie) if eos_in_tie > 0 else 0.0,
        "ci_silence_pass_frac": sil_ok / len(SEEN_EVAL),
        "seen_samples": [{"prompt": r["prompt"], "text": r["text"], "stop": r["stop_reason"]} for r in seen_rows],
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.set_device(0)
    t0 = time.perf_counter()

    conditions = ["std_lowest_id", "std_random_tie", "std_ttfs_tie", "perm_lowest_id", "perm_random_tie", "perm_ttfs_tie"]
    by_cond: dict[str, list[dict[str, object]]] = {c: [] for c in conditions}

    for seed in SEEDS:
        # 1. Standard ID order snapshot -> evaluate 3 tie-breakers on EXACT SAME trained snapshot
        net_std, lf, ll = train_snapshot(seed=seed, id_perm_seed=None)
        print(f"\n[seed={seed}] std snapshot trained: loss {lf:.3f}->{ll:.3f} (eos_id={net_std.codec.eos_id})")
        for tm in ("lowest_id", "random_tie", "ttfs_tie"):
            res = eval_snapshot(net_std, tie_mode=tm, seed=seed)
            res["seed"] = seed
            res["loss_first"] = lf
            res["loss_last"] = ll
            by_cond[f"std_{tm}"].append(res)
            print(
                f"  std_{tm:10s} | len={res['mean_len']:.2f} zero={res['zero_len_frac']:.2f} "
                f"| any_tie={res['any_tie_frac']:.2f} all_tie={res['all_tie_frac']:.2f} "
                f"| eos_stop={res['eos_stop_frac']:.2f} sole={res['eos_sole_win_rate']:.3f} "
                f"in_tie={res['eos_in_tie_rate']:.3f} tie_sel={res['eos_tie_selected_rate']:.3f}"
            )

        # 2. Fixed random ID permutation snapshot -> evaluate same 3 tie-breakers
        net_perm, lf_p, ll_p = train_snapshot(seed=seed, id_perm_seed=seed + 777)
        print(f"[seed={seed}] perm snapshot trained: loss {lf_p:.3f}->{ll_p:.3f} (eos_id={net_perm.codec.eos_id})")
        for tm in ("lowest_id", "random_tie", "ttfs_tie"):
            res = eval_snapshot(net_perm, tie_mode=tm, seed=seed)
            res["seed"] = seed
            res["loss_first"] = lf_p
            res["loss_last"] = ll_p
            by_cond[f"perm_{tm}"].append(res)
            print(
                f"  perm_{tm:9s} | len={res['mean_len']:.2f} zero={res['zero_len_frac']:.2f} "
                f"| any_tie={res['any_tie_frac']:.2f} all_tie={res['all_tie_frac']:.2f} "
                f"| eos_stop={res['eos_stop_frac']:.2f} sole={res['eos_sole_win_rate']:.3f} "
                f"in_tie={res['eos_in_tie_rate']:.3f} tie_sel={res['eos_tie_selected_rate']:.3f}"
            )

    summary = {}
    for c, rows in by_cond.items():
        summary[c] = {
            k: float(np.mean([float(r[k]) for r in rows]))  # type: ignore[arg-type]
            for k in (
                "seen_exact",
                "seen_char_acc",
                "mean_len",
                "zero_len_frac",
                "any_tie_frac",
                "all_tie_frac",
                "eos_stop_frac",
                "hard_cutoff_frac",
                "eos_sole_win_rate",
                "eos_in_tie_rate",
                "eos_tie_selected_rate",
                "ci_silence_pass_frac",
            )
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(0) / (1024 * 1024)),
        "summary": summary,
        "raw_by_condition": by_cond,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
