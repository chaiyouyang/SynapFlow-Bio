"""Bio 0.4.2 Stage P0-5: progressive English sequence curriculum (Level 1 -> Level 7, zero shortcuts)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio042 import Provenance, SynapGenesisConfig, SynapGenesisSubstrate

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.2" / "p05_seq_results.json"
SEEDS = [301, 302, 303]

LEVELS: list[dict[str, object]] = [
    {"id": "L1", "name": "ab", "train": ["ab"], "eval": [("a", "b")], "epochs": 80, "max_len": 8},
    {"id": "L2", "name": "abc", "train": ["abc"], "eval": [("a", "bc")], "epochs": 100, "max_len": 8},
    {"id": "L3", "name": "cat", "train": ["cat"], "eval": [("c", "at")], "epochs": 100, "max_len": 8},
    {"id": "L4", "name": "cats", "train": ["cats"], "eval": [("c", "ats")], "epochs": 120, "max_len": 10},
    {"id": "L5", "name": "a_cat", "train": ["a cat"], "eval": [("a", " cat")], "epochs": 200, "max_len": 12},
    {"id": "L6", "name": "a_cat_is_red", "train": ["a cat is red."], "eval": [("a cat", " is red.")], "epochs": 420, "max_len": 18},
    {
        "id": "L7",
        "name": "multi_entity_4",
        "train": ["a cat is red.", "a dog is blue.", "a bird is green.", "a fish is gray."],
        "eval": [
            ("a cat", " is red."),
            ("a dog", " is blue."),
            ("a bird", " is green."),
            ("a fish", " is gray."),
        ],
        "epochs": 480,
        "max_len": 18,
    },
]


def correct_prefix_len(pred: str, target: str) -> int:
    k = 0
    for a, b in zip(pred, target):
        if a == b:
            k += 1
        else:
            break
    return k


def run_level(
    lvl: dict[str, object],
    seed: int,
    pop_k: int,
    use_wta: bool,
    use_homeo: bool,
    eta_readout: float,
    eta_hidden: float,
    t_frame: int,
    device: str = "cuda:0",
) -> dict[str, object]:
    cfg = SynapGenesisConfig(
        seed=seed,
        device=device,
        pop_k=pop_k,
        expand_out_diag=False,
        t_frame=t_frame,
        tau_min=2.0,
        tau_max=48.0,
        g_inh=1.0,
        bg_drive=0.24,
        bg_noise_std=0.015,
        eta_readout=eta_readout,
        eta_hidden=eta_hidden,
        eta_inh=0.014,
        temp_sm=2.4,
        use_out_wta=use_wta,
        w_out_wta=0.28,
        use_out_homeo=use_homeo,
        eta_out_homeo=0.012,
        center_out_bias=use_homeo,
    )
    net = SynapGenesisSubstrate(cfg)
    sents: list[str] = lvl["train"]  # type: ignore[assignment]
    eval_pairs: list[tuple[str, str]] = lvl["eval"]  # type: ignore[assignment]
    epochs = int(lvl["epochs"])  # type: ignore[arg-type]
    max_len = int(lvl["max_len"])  # type: ignore[arg-type]
    rng = np.random.default_rng(seed + 77)

    losses: list[float] = []
    for _ in range(epochs):
        ep_l = 0.0
        ns = 0
        for idx in rng.permutation(len(sents)):
            ids = net.codec.encode_ids(sents[int(idx)], add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=True, tie_mode="ttfs_tie")
                st = net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)
                ep_l += st["loss_ce"]
                ns += 1
        losses.append(ep_l / max(1, ns))

    # 1. Teacher-forced next-char acc & tie rate
    tf_hits = tf_ties = tf_tot = 0
    tie_rng = np.random.default_rng(seed + 505)
    with net.eval_context():
        for s in sents:
            ids = net.codec.encode_ids(s, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=False, tie_mode="ttfs_tie", tie_rng=tie_rng)
                tf_tot += 1
                tf_ties += int(seal.decode.is_tie)
                tf_hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])

    # 2. Free autoregressive generation (pure P_char_out spikes -> P_char_in)
    gen_rows = []
    stop_counts = {"eos": 0, "silent": 0, "hard_cutoff": 0}
    for prompt, expected in eval_pairs:
        g = net.generate_from_spikes(prompt, max_len=max_len, add_noise=False, tie_mode="ttfs_tie", tie_rng=tie_rng)
        stop_counts[str(g["stop_reason"])] += 1
        gen_rows.append({
            "prompt": prompt,
            "expected": expected,
            "text": g["text"],
            "stop_reason": g["stop_reason"],
            "exact": g["text"] == expected,
            "correct_prefix_len": correct_prefix_len(str(g["text"]), expected),
            "target_len": len(expected),
            "eos_timing_ok": (g["text"] == expected and g["stop_reason"] == "eos"),
            "tie_steps": g["tie_steps"],
            "total_gen_steps": g["total_gen_steps"],
        })

    # 3. Context representation separability across distinct eval prompts
    sep_cos = 0.0
    if len(eval_pairs) >= 2:
        reps = []
        with net.eval_context():
            for prompt, _ in eval_pairs:
                net.reset_dynamics(reset_wm=True)
                seal = None
                for tid in net.codec.encode_ids(prompt):
                    seal = net.run_frame_char(tid, add_noise=False, tie_mode="ttfs_tie")
                assert seal is not None
                reps.append(seal.ctx_act.cpu().numpy())
        m = np.stack(reps)
        mn = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)
        cm = mn @ mn.T
        sep_cos = float(cm[~np.eye(len(reps), dtype=bool)].mean())

    # 4. CI silence audit
    sil_ok = 0
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        for prompt, _ in eval_pairs:
            gs = net.generate_from_spikes(prompt, max_len=max_len, add_noise=False, tie_mode="ttfs_tie")
            if gs["text"] == "" and gs["stop_reason"] == "silent":
                sil_ok += 1

    return {
        "level": lvl["id"],
        "name": lvl["name"],
        "seed": seed,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "tf_acc": tf_hits / max(1, tf_tot),
        "tf_tie_rate": tf_ties / max(1, tf_tot),
        "free_gen_exact": float(np.mean([r["exact"] for r in gen_rows])),
        "mean_correct_prefix_len": float(np.mean([r["correct_prefix_len"] for r in gen_rows])),
        "target_len": float(np.mean([r["target_len"] for r in gen_rows])),
        "eos_timing_ok_rate": float(np.mean([r["eos_timing_ok"] for r in gen_rows])),
        "gen_tie_rate": sum(int(r["tie_steps"]) for r in gen_rows) / max(1, sum(int(r["total_gen_steps"]) for r in gen_rows)),
        "ctx_sep_cos": sep_cos,
        "stop_counts": stop_counts,
        "ci_silence_pass_frac": sil_ok / len(eval_pairs),
        "samples": [{"prompt": r["prompt"], "text": r["text"], "expected": r["expected"], "stop": r["stop_reason"]} for r in gen_rows],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop-k", type=int, default=4)
    parser.add_argument("--use-wta", action="store_true")
    parser.add_argument("--use-homeo", action="store_true")
    parser.add_argument("--eta-readout", type=float, default=0.26)
    parser.add_argument("--eta-hidden", type=float, default=0.05)
    parser.add_argument("--t-frame", type=int, default=12)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    dev_idx = int(args.device.split(":")[1]) if ":" in args.device else 0
    torch.cuda.set_device(dev_idx)
    t0 = time.perf_counter()

    summaries = []
    raw: dict[str, list[dict[str, object]]] = {}
    for lvl in LEVELS:
        lid = str(lvl["id"])
        print(f"\n=== P0-5 {lid}: {lvl['name']} ({args.device}, k={args.pop_k}, wta={args.use_wta}, homeo={args.use_homeo}) ===")
        rows = []
        for s in SEEDS:
            r = run_level(lvl, s, args.pop_k, args.use_wta, args.use_homeo, args.eta_readout, args.eta_hidden, args.t_frame, device=args.device)
            rows.append(r)
            s0 = r["samples"][0]  # type: ignore[index]
            print(
                f"  seed={s} | l={r['loss_first']:.2f}->{r['loss_last']:.2f} | tf={r['tf_acc']:.2f} "
                f"| exact={r['free_gen_exact']:.2f} pfx={r['mean_correct_prefix_len']:.1f}/{r['target_len']:.1f} "
                f"| eos_ok={r['eos_timing_ok_rate']:.2f} tie={r['gen_tie_rate']:.2f} "
                f"| ex={s0['prompt']!r}->{s0['text']!r}({s0['stop']})"
            )
        raw[lid] = rows
        summaries.append({
            "level": lid,
            "name": lvl["name"],
            "loss_last": float(np.mean([float(r["loss_last"]) for r in rows])),
            "tf_acc": float(np.mean([float(r["tf_acc"]) for r in rows])),
            "tf_tie_rate": float(np.mean([float(r["tf_tie_rate"]) for r in rows])),
            "free_gen_exact": float(np.mean([float(r["free_gen_exact"]) for r in rows])),
            "mean_correct_prefix_len": float(np.mean([float(r["mean_correct_prefix_len"]) for r in rows])),
            "target_len": float(rows[0]["target_len"]),
            "eos_timing_ok_rate": float(np.mean([float(r["eos_timing_ok_rate"]) for r in rows])),
            "gen_tie_rate": float(np.mean([float(r["gen_tie_rate"]) for r in rows])),
            "ctx_sep_cos": float(np.mean([float(r["ctx_sep_cos"]) for r in rows])),
            "ci_silence_pass_frac": float(np.mean([float(r["ci_silence_pass_frac"]) for r in rows])),
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-5",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx),
        "config": {
            "pop_k": args.pop_k,
            "use_wta": args.use_wta,
            "use_homeo": args.use_homeo,
            "eta_readout": args.eta_readout,
            "eta_hidden": args.eta_hidden,
            "t_frame": args.t_frame,
        },
        "seeds": SEEDS,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)),
        "summaries": summaries,
        "raw": raw,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
