"""Bio 0.4.6 Stage 1 (Highest Priority, P0-5 + P0-1): strictly paired pre_centered_elig x train_wm baseline.

Dev screening on [201..205], then full 20-seed paired validation on historical cohorts [401..410] + [301..310].
Leaves [501..510] strictly untouched for Stage 5 final independent verification!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio046 import (
    Provenance,
    SynapGenesis046Config,
    SynapGenesis046Substrate,
    cluster_bootstrap_ci,
    wilson_ci,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.6"

LEVELS = {
    "Level_A": [("cat ", "red"), ("dog ", "blue")],
    "Level_B": [("cat ", "is red."), ("dog ", "is blue.")],
    "Level_C": [("a cat", " is red."), ("a dog", " is blue.")],
    "Level_D_diagnostic": [
        ("a cat", " is red."),
        ("a dog", " is blue."),
        ("a bird", " is yellow."),
        ("a fish", " is pink."),
    ],
}


def train_items(net: SynapGenesis046Substrate, items: list[tuple[str, str]], epochs: int, seed: int, wm_pol: str) -> None:
    rng = np.random.default_rng(seed + 42)
    for ep in range(epochs):
        for idx in rng.permutation(len(items)):
            pfx, sfx = items[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_policy_mode=wm_pol, add_noise=True, explore=True, sample_idx=ep * 10 + int(idx), step_idx=pos)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, wm_policy_mode=wm_pol, update_wm_gate=(wm_pol != "no_wm"), reset_wm_traces=(pos == len(ids) - 2))


def eval_items(net: SynapGenesis046Substrate, items: list[tuple[str, str]], wm_pol: str) -> dict[str, object]:
    exact_hits = 0
    tf_hits = 0
    tf_tot = 0
    eos_stops = 0
    tie_steps = 0
    gen_steps = 0
    outs = []
    with net.eval_context():
        for si, (pfx, sfx) in enumerate(items):
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_policy_mode=wm_pol, add_noise=False, explore=False, sample_idx=si, step_idx=pos)
                if pos >= start:
                    tf_tot += 1
                    tf_hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])

            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_policy_mode=wm_pol, sample_idx=si)
            txt = str(g["text"])
            exact = (txt == sfx and g["stop_reason"] == "eos")
            exact_hits += int(exact)
            eos_stops += int(g["stop_reason"] == "eos")
            tie_steps += int(g["tie_steps"])  # type: ignore[arg-type]
            gen_steps += int(g["total_gen_steps"])  # type: ignore[arg-type]
            outs.append({"prompt": pfx, "target": sfx, "pred": txt, "stop": g["stop_reason"], "exact": bool(exact)})

    def _ab(kind: str) -> float:
        hits = 0
        with net.eval_context():
            if kind == "cut_ctx":
                net.syn_w[net.mask_src_ctx & net.mask_dst_out] = 0.0
            for si, (pfx, sfx) in enumerate(items):
                use_pol = "no_wm" if kind == "disable_wm" else wm_pol
                g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_policy_mode=use_pol, sample_idx=si)
                hits += int(str(g["text"]) == sfx and g["stop_reason"] == "eos")
        return float(hits / len(items))

    return {
        "exact_rate": float(exact_hits / len(items)),
        "exact_hits": int(exact_hits),
        "n_items": len(items),
        "all_exact": bool(exact_hits == len(items)),
        "tf_acc": float(tf_hits / max(1, tf_tot)),
        "eos_rate": float(eos_stops / len(items)),
        "tie_rate": float(tie_steps / max(1, gen_steps)),
        "disable_wm_exact": _ab("disable_wm"),
        "cut_ctx_exact": _ab("cut_ctx"),
        "outputs": outs,
    }


def summarize_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    ex = [float(r["exact_rate"]) for r in rows]  # type: ignore[arg-type]
    tfs = [float(r["tf_acc"]) for r in rows]  # type: ignore[arg-type]
    dwm = [float(r["disable_wm_exact"]) for r in rows]  # type: ignore[arg-type]
    tot_h = sum(int(r["exact_hits"]) for r in rows)  # type: ignore[arg-type]
    tot_n = sum(int(r["n_items"]) for r in rows)  # type: ignore[arg-type]
    return {
        "n_seeds": len(rows),
        "exact_mean": float(np.mean(ex)),
        "exact_std": float(np.std(ex)),
        "wilson_ci95": wilson_ci(tot_h, tot_n),
        "cluster_boot_ci95": cluster_bootstrap_ci(ex, clamp_unit=True),
        "all_exact_count": int(sum(bool(r["all_exact"]) for r in rows)),
        "tf_mean": float(np.mean(tfs)),
        "disable_wm_mean": float(np.mean(dwm)),
        "cut_ctx_mean": float(np.mean([float(r["cut_ctx_exact"]) for r in rows])),  # type: ignore[arg-type]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--phase", choices=["all", "dev", "hist"], default="all")
    parser.add_argument("--arm", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--out", default=str(OUT_DIR / "s1_baseline_results.json"))
    args = parser.parse_args()

    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    dev_seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if (args.seeds and args.phase == "dev") else [201, 202, 203, 204, 205]
    hist_20_seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if (args.seeds and args.phase == "hist") else (list(range(401, 411)) + list(range(301, 311)))
    arms = [
        ("preF_no_wm", False, "no_wm"),
        ("preT_no_wm", True, "no_wm"),
        ("preF_soft_wm", False, "soft_gated_decay"),
        ("preT_soft_wm", True, "soft_gated_decay"),
    ]
    hist_arms = [
        ("preF_no_wm", False, "no_wm"),
        ("preT_no_wm", True, "no_wm"),
        ("preT_soft_wm", True, "soft_gated_decay"),
    ]
    if args.arm:
        arms = [a for a in arms if a[0] == args.arm]
        hist_arms = [a for a in hist_arms if a[0] == args.arm]
    epochs_map = {"Level_A": 120, "Level_B": 150, "Level_C": 160, "Level_D_diagnostic": 180}

    dev_results: dict[str, dict[str, object]] = {}
    dev_raw: dict[str, dict[str, list[dict[str, object]]]] = {}
    if args.phase in ("all", "dev"):
        print(f"=== Stage 1A: Dev Screening {dev_seeds} ({dev}) ===")
        for arm_name, use_pre, wm_pol in arms:
            dev_results[arm_name] = {}
            dev_raw[arm_name] = {}
            for lvl, items in LEVELS.items():
                rows = []
                for s in dev_seeds:
                    cfg = SynapGenesis046Config(
                        seed=s, device=dev, t_frame=12, bg_drive=0.0,
                        region_bg_mode="global_zero", use_pre_centered_elig=use_pre,
                        wm_policy_mode=wm_pol, wm_gain_mode="fixed", wm_alpha_init=1.50,
                    )
                    net = SynapGenesis046Substrate(cfg)
                    train_items(net, items, epochs_map[lvl], s, wm_pol)
                    ev = eval_items(net, items, wm_pol)
                    ev["seed"] = s
                    rows.append(ev)
                sm = summarize_rows(rows)
                dev_results[arm_name][lvl] = sm
                dev_raw[arm_name][lvl] = rows
                print(f"  [{arm_name:12s}] {lvl:18s} | ex={sm['exact_mean']:.3f} all={sm['all_exact_count']}/{len(rows)} tf={sm['tf_mean']:.3f} dwm={sm['disable_wm_mean']:.3f}")

    hist_results: dict[str, dict[str, object]] = {}
    hist_raw: dict[str, dict[str, list[dict[str, object]]]] = {}
    if args.phase in ("all", "hist"):
        print(f"\n=== Stage 1B: Hist Paired Validation {hist_20_seeds} ({dev}) ===")
        for arm_name, use_pre, wm_pol in hist_arms:
            hist_results[arm_name] = {}
            hist_raw[arm_name] = {}
            for lvl, items in LEVELS.items():
                rows = []
                for s in hist_20_seeds:
                    cfg = SynapGenesis046Config(
                        seed=s, device=dev, t_frame=12, bg_drive=0.0,
                        region_bg_mode="global_zero", use_pre_centered_elig=use_pre,
                        wm_policy_mode=wm_pol, wm_gain_mode="fixed", wm_alpha_init=1.50,
                    )
                    net = SynapGenesis046Substrate(cfg)
                    train_items(net, items, epochs_map[lvl], s, wm_pol)
                    ev = eval_items(net, items, wm_pol)
                    ev["seed"] = s
                    rows.append(ev)
                sm = summarize_rows(rows)
                hist_results[arm_name][lvl] = sm
                hist_raw[arm_name][lvl] = rows
                print(f"  [{arm_name:12s}] {lvl:18s} | ex={sm['exact_mean']:.3f} all={sm['all_exact_count']}/{len(rows)} tf={sm['tf_mean']:.3f} dwm={sm['disable_wm_mean']:.3f} ci={sm['wilson_ci95']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S1_paired_baseline",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "elapsed_s": float(time.perf_counter() - t0),
        "dev_seeds": dev_seeds,
        "hist_20_seeds": hist_20_seeds,
        "dev_summary": dev_results,
        "hist_20_summary": hist_results,
        "dev_raw": dev_raw,
        "hist_20_raw": hist_raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
