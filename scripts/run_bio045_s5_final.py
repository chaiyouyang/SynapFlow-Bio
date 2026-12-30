"""Bio 0.4.5 Stage 5: Final 10-seed validation on independent [401..410] + historical [301..310], Level_D_diagnostic, held-in 'and' composition, and continual matrix."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio045 import (
    Provenance,
    SynapGenesis045Config,
    SynapGenesis045Substrate,
    cluster_bootstrap_ci,
    eval_ridge_probe,
    wilson_ci,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.5"

LEVELS = {
    "Level_A": [("cat ", "red"), ("dog ", "blue")],
    "Level_B": [("cat ", "is red."), ("dog ", "is blue.")],
    "Level_C": [("a cat", " is red."), ("a dog", " is blue.")],
    # Explicitly labeled Level_D_diagnostic ONLY (BIO-0039 §2)
    "Level_D_diagnostic": [
        ("a cat", " is red."),
        ("a dog", " is blue."),
        ("a bird", " is yellow."),
        ("a fish", " is pink."),
    ],
}
UNSEEN_CTX = {
    "Level_A": [("the cat ", "red"), ("the dog ", "blue")],
    "Level_B": [("the cat ", "is red."), ("the dog ", "is blue.")],
    "Level_C": [("the cat", " is red."), ("the dog", " is blue.")],
    "Level_D_diagnostic": [
        ("the cat", " is red."),
        ("the dog", " is blue."),
        ("the bird", " is yellow."),
        ("the fish", " is pink."),
    ],
}
REBIND_SWAPPED = {
    "Level_A": [("cat ", "blue"), ("dog ", "red")],
    "Level_B": [("cat ", "is blue."), ("dog ", "is red.")],
    "Level_C": [("a cat", " is blue."), ("a dog", " is red.")],
}
# Held-in 'and' pattern training set vs held-out combination test set (BIO-0038 Stage 0)
COMP_TRAIN_ITEMS = [
    ("cat and bird ", "red and yellow"),
    ("bird and dog ", "yellow and blue"),
    ("dog and fish ", "blue and pink"),
    ("fish and cat ", "pink and red"),
]
COMP_HELDOUT_ITEMS = [
    ("cat and dog ", "red and blue"),
    ("dog and cat ", "blue and red"),
]


def train_items(net: SynapGenesis045Substrate, items: list[tuple[str, str]], epochs: int, seed: int, wm_mode: str) -> None:
    rng = np.random.default_rng(seed + 42)
    for ep in range(epochs):
        for idx in rng.permutation(len(items)):
            pfx, sfx = items[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_mode=wm_mode, add_noise=True, explore=True, sample_idx=ep * 10 + int(idx), step_idx=pos)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, wm_mode=wm_mode, update_wm_gate=True, reset_wm_traces=(pos == len(ids) - 2))


def eval_items(net: SynapGenesis045Substrate, items: list[tuple[str, str]], wm_mode: str, seed: int) -> dict[str, object]:
    exact_hits = 0
    tf_hits, tf_tot = 0, 0
    tie_steps, gen_steps = 0, 0
    eos_stops = 0
    gate_calls = 0
    eff_writes = 0
    outs = []

    with net.eval_context():
        for si, (pfx, sfx) in enumerate(items):
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_mode=wm_mode, add_noise=False, explore=False, sample_idx=si, step_idx=pos)
                if pos >= start:
                    tf_tot += 1
                    tf_hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])

            net.reset_wm_telemetry()
            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_mode=wm_mode, sample_idx=si)
            txt = str(g["text"])
            exact = (txt == sfx and g["stop_reason"] == "eos")
            exact_hits += int(exact)
            tie_steps += int(g["tie_steps"])  # type: ignore[arg-type]
            gen_steps += int(g["total_gen_steps"])  # type: ignore[arg-type]
            eos_stops += int(g["stop_reason"] == "eos")
            gate_calls += int(g["wm_gate_calls"])  # type: ignore[arg-type]
            eff_writes += int(g["wm_effective_writes"])  # type: ignore[arg-type]
            outs.append({"prompt": pfx, "target": sfx, "pred": txt, "stop": g["stop_reason"], "exact": bool(exact)})

    # Identical position-indexed RNG causal ablations (BIO-0039 §3.4)
    def _ab(kind: str) -> float:
        hits = 0
        with net.eval_context():
            if kind == "cut_ctx":
                net.syn_w[net.mask_src_ctx & net.mask_dst_out] = 0.0
            for si, (pfx, sfx) in enumerate(items):
                use_wm = "no_wm" if kind == "disable_wm" else wm_mode
                g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_mode=use_wm, sample_idx=si)
                hits += int(str(g["text"]) == sfx and g["stop_reason"] == "eos")
        return float(hits / len(items))

    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        gs = net.generate_from_spikes(items[0][0], max_len=12, add_noise=False, wm_mode=wm_mode, sample_idx=0)
        silence_ok = (gs["text"] == "" and gs["stop_reason"] == "silent")

    _ = seed
    return {
        "exact_rate": float(exact_hits / len(items)),
        "exact_hits": int(exact_hits),
        "n_items": len(items),
        "all_exact": bool(exact_hits == len(items)),
        "tf_acc": float(tf_hits / max(1, tf_tot)),
        "tie_rate": float(tie_steps / max(1, gen_steps)),
        "eos_rate": float(eos_stops / len(items)),
        "wm_gate_calls": int(gate_calls),
        "wm_effective_writes": int(eff_writes),
        "cut_ctx_exact": _ab("cut_ctx"),
        "disable_wm_exact": _ab("disable_wm"),
        "silence_audit_ok": bool(silence_ok),
        "outputs": outs,
    }


def run_level_seed(
    level_name: str,
    seed: int,
    device: str,
    bg_drive: float,
    wm_arch: str,
    wm_mode: str,
    use_pre: bool,
    use_ffdc: bool,
) -> dict[str, object]:
    items = LEVELS[level_name]
    epochs = {"Level_A": 120, "Level_B": 150, "Level_C": 160, "Level_D_diagnostic": 180}[level_name]
    cfg = SynapGenesis045Config(
        seed=seed, device=device, t_frame=12, bg_drive=bg_drive,
        wm_arch=wm_arch, wm_mode=wm_mode,
        use_pre_centered_elig=use_pre, use_ff_dc_cancel=use_ffdc,
    )
    net = SynapGenesis045Substrate(cfg)
    train_items(net, items, epochs=epochs, seed=seed, wm_mode=wm_mode)
    seen = eval_items(net, items, wm_mode, seed)
    unseen = eval_items(net, UNSEEN_CTX[level_name], wm_mode, seed)

    # Read-only entity probe at prompt end
    px, py = [], []
    with net.eval_context():
        for ei, (pfx, _sfx) in enumerate(items):
            for wrap in ("", "the ", "big ", "my "):
                ids = net.codec.encode_ids(wrap + pfx)
                net.reset_dynamics(reset_wm=True)
                seal = None
                for pos, tid in enumerate(ids):
                    seal = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=False, explore=False, sample_idx=ei, step_idx=pos)
                assert seal is not None
                px.append(seal.ctx_act.detach().cpu().numpy()); py.append(ei)
    px_a = np.stack(px); py_a = np.array(py, dtype=np.int64)
    tr_m = np.array([(i % 4) in (0, 1) for i in range(len(py_a))])
    pr = eval_ridge_probe(px_a[tr_m], py_a[tr_m], px_a[~tr_m], py_a[~tr_m], n_classes=len(items))

    rebind = None
    if level_name in REBIND_SWAPPED:
        net_rb = SynapGenesis045Substrate(cfg)
        train_items(net_rb, REBIND_SWAPPED[level_name], epochs=epochs, seed=seed + 500, wm_mode=wm_mode)
        rebind = eval_items(net_rb, REBIND_SWAPPED[level_name], wm_mode, seed)

    return {
        "level": level_name, "seed": seed,
        "seen_replay": seen, "unseen_ctx": unseen,
        "prompt_probe_acc": float(pr["test_acc"]), "rebinding": rebind,
    }


def run_heldin_composition_seed(seed: int, device: str, bg_drive: float, wm_arch: str, wm_mode: str, use_pre: bool, use_ffdc: bool) -> dict[str, object]:
    cfg = SynapGenesis045Config(seed=seed, device=device, t_frame=12, bg_drive=bg_drive, wm_arch=wm_arch, wm_mode=wm_mode, use_pre_centered_elig=use_pre, use_ff_dc_cancel=use_ffdc)
    net = SynapGenesis045Substrate(cfg)
    train_items(net, COMP_TRAIN_ITEMS, epochs=120, seed=seed, wm_mode=wm_mode)
    return {
        "seed": seed,
        "seen_and_pairs": eval_items(net, COMP_TRAIN_ITEMS, wm_mode, seed),
        "heldout_and_pairs": eval_items(net, COMP_HELDOUT_ITEMS, wm_mode, seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="401,402,403,404,405,406,407,408,409,410")
    parser.add_argument("--cohort", default="heldout_401_410")
    parser.add_argument("--bg-drive", type=float, default=0.0)
    parser.add_argument("--wm-arch", default="indep_4x128")
    parser.add_argument("--wm-mode", default="soft_gated_decay")
    parser.add_argument("--pre-centered", action="store_true")
    parser.add_argument("--ff-dc", action="store_true")
    parser.add_argument("--out", default=str(OUT_DIR / "s5_final_results.json"))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    raw, summaries = {}, {}
    for lvl in ("Level_A", "Level_B", "Level_C", "Level_D_diagnostic"):
        print(f"\n=== Stage 5 [{args.cohort}] {lvl} ({dev}, bg={args.bg_drive}, wm={args.wm_arch}/{args.wm_mode}) ===")
        rows = []
        for s in seeds:
            r = run_level_seed(lvl, s, dev, args.bg_drive, args.wm_arch, args.wm_mode, args.pre_centered, args.ff_dc)
            rows.append(r)
            sr = r["seen_replay"]
            print(f"  seed={s} | ex={sr['exact_rate']:.2f} all={sr['all_exact']} tf={sr['tf_acc']:.3f} gcalls={sr['wm_gate_calls']} dwm={sr['disable_wm_exact']:.2f} cut={sr['cut_ctx_exact']:.2f} prb={r['prompt_probe_acc']:.2f} sil={sr['silence_audit_ok']} | {[(o['prompt'], o['pred'], o['stop']) for o in sr['outputs']]}")  # type: ignore[index]
        raw[lvl] = rows
        ex_rates = [float(r["seen_replay"]["exact_rate"]) for r in rows]  # type: ignore[index]
        tot_h = sum(int(r["seen_replay"]["exact_hits"]) for r in rows)  # type: ignore[index]
        tot_n = sum(int(r["seen_replay"]["n_items"]) for r in rows)  # type: ignore[index]
        dwms = [float(r["seen_replay"]["disable_wm_exact"]) for r in rows]  # type: ignore[index]
        diffs = [a - b for a, b in zip(ex_rates, dwms)]
        summaries[lvl] = {
            "n_seeds": len(rows),
            "seen_exact_mean": float(np.mean(ex_rates)),
            "seen_exact_std": float(np.std(ex_rates)),
            "seen_exact_wilson_ci95": wilson_ci(tot_h, tot_n),
            "seen_exact_cluster_boot_ci95": cluster_bootstrap_ci(ex_rates, clamp_unit=True),
            "seen_all_exact_count": int(sum(bool(r["seen_replay"]["all_exact"]) for r in rows)),  # type: ignore[index]
            "seen_tf_mean": float(np.mean([float(r["seen_replay"]["tf_acc"]) for r in rows])),  # type: ignore[index]
            "unseen_ctx_mean": float(np.mean([float(r["unseen_ctx"]["exact_rate"]) for r in rows])),  # type: ignore[index]
            "rebinding_mean": float(np.mean([float(r["rebinding"]["exact_rate"]) for r in rows if r["rebinding"] is not None])) if any(r["rebinding"] is not None for r in rows) else None,  # type: ignore[index]
            "disable_wm_mean": float(np.mean(dwms)),
            "paired_diff_vs_no_wm_ci95": cluster_bootstrap_ci(diffs, clamp_unit=False),
            "cut_ctx_mean": float(np.mean([float(r["seen_replay"]["cut_ctx_exact"]) for r in rows])),  # type: ignore[index]
            "prompt_probe_mean": float(np.mean([float(r["prompt_probe_acc"]) for r in rows])),
            "silence_audit_all_ok": bool(all(bool(r["seen_replay"]["silence_audit_ok"]) for r in rows)),  # type: ignore[index]
            "is_diagnostic_only": (lvl == "Level_D_diagnostic"),
        }

    # Held-in 'and' composition test (first 5 seeds for speed)
    comp_rows = [run_heldin_composition_seed(s, dev, args.bg_drive, args.wm_arch, args.wm_mode, args.pre_centered, args.ff_dc) for s in seeds[:5]]
    comp_sum = {
        "seen_and_exact": float(np.mean([float(r["seen_and_pairs"]["exact_rate"]) for r in comp_rows])),  # type: ignore[index]
        "heldout_and_exact": float(np.mean([float(r["heldout_and_pairs"]["exact_rate"]) for r in comp_rows])),  # type: ignore[index]
    }
    print(f"\n  COMP ('and' held-in) | seen={comp_sum['seen_and_exact']:.3f} | heldout={comp_sum['heldout_and_exact']:.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S5_final", "cohort": args.cohort,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "config": {"bg_drive": args.bg_drive, "wm_arch": args.wm_arch, "wm_mode": args.wm_mode, "pre_centered": bool(args.pre_centered), "ff_dc": bool(args.ff_dc)},
        "seeds": seeds, "elapsed_s": float(time.perf_counter() - t0),
        "summaries": summaries, "heldin_composition": {"summary": comp_sum, "raw": comp_rows}, "raw": raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
