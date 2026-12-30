"""Bio 0.4.6 Stage 5 final verification: brand-new independent cohort [501..510] (primary verdict per BIO-0043 §2) + P0-4 seen-first 'and' composition + fast knowledge binding under frozen weights."""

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
    eval_ridge_probe,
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
    tf_hits, tf_tot = 0, 0
    tie_steps, gen_steps = 0, 0
    eos_stops = 0
    gate_calls, eff_writes = 0, 0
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

            net.reset_wm_telemetry()
            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_policy_mode=wm_pol, sample_idx=si)
            txt = str(g["text"])
            exact = (txt == sfx and g["stop_reason"] == "eos")
            exact_hits += int(exact)
            tie_steps += int(g["tie_steps"])  # type: ignore[arg-type]
            gen_steps += int(g["total_gen_steps"])  # type: ignore[arg-type]
            eos_stops += int(g["stop_reason"] == "eos")
            gate_calls += int(g["wm_gate_calls"])  # type: ignore[arg-type]
            eff_writes += int(g["wm_effective_writes"])  # type: ignore[arg-type]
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

    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        gs = net.generate_from_spikes(items[0][0], max_len=12, add_noise=False, wm_policy_mode=wm_pol, sample_idx=0)
        silence_ok = (gs["text"] == "" and gs["stop_reason"] == "silent")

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


def run_fast_binding_frozen(net: SynapGenesis046Substrate, wm_pol: str) -> dict[str, float]:
    """Frozen long-term weights: present 'Dax is red. Niv is blue.' and test query recall (WM vs no_wm)."""
    scenarios = [
        ("Dax is red. Niv is blue. Dax is ", "r"),
        ("Dax is red. Niv is blue. Niv is ", "b"),
        ("Niv is blue. Dax is red. Dax is ", "r"),
        ("Niv is blue. Dax is red. Niv is ", "b"),
        ("Dax is blue. Niv is red. Dax is ", "b"),
        ("Dax is blue. Niv is red. Niv is ", "r"),
    ]
    def _run(pol: str) -> float:
        hits = 0
        with net.eval_context():
            for i, (prompt, ans) in enumerate(scenarios):
                ids = net.codec.encode_ids(prompt)
                tgt = net.codec.encode_ids(ans)[0]
                net.reset_dynamics(reset_wm=True)
                seal = None
                for pos, tid in enumerate(ids):
                    seal = net.step_frame_with_wm(tid, wm_policy_mode=pol, add_noise=False, explore=False, sample_idx=700 + i, step_idx=pos)
                assert seal is not None
                hits += int((not seal.decode.is_zero) and seal.decode.token_id == tgt)
        return float(hits / len(scenarios))
    return {"active_acc": _run(wm_pol), "no_wm_acc": _run("no_wm"), "chance": 0.50}


def build_cfg(args: argparse.Namespace, seed: int) -> SynapGenesis046Config:
    return SynapGenesis046Config(
        seed=seed,
        device=args.device,
        t_frame=12,
        bg_drive=0.0,
        region_bg_mode=args.region_bg_mode,
        adapt_char_out_bg=(not args.no_adapt_out_bg),
        use_theta_homeo=(not args.no_theta_homeo),
        theta_align_region_targets=True,
        use_pre_centered_elig=(not args.no_pre_centered),
        wm_arch="indep_4x128",
        wm_policy_mode=args.wm_policy,
        wm_gain_mode=args.wm_gain_mode,
        wm_alpha_init=args.wm_alpha_init,
        eta_wm_alpha=0.06,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="501,502,503,504,505,506,507,508,509,510")
    parser.add_argument("--cohort", default="final_501_510")
    parser.add_argument("--wm-policy", default="no_wm")
    parser.add_argument("--wm-gain-mode", default="fixed")
    parser.add_argument("--wm-alpha-init", type=float, default=0.0)
    parser.add_argument("--region-bg-mode", default="global_zero")
    parser.add_argument("--no-adapt-out-bg", action="store_true")
    parser.add_argument("--no-theta-homeo", action="store_true")
    parser.add_argument("--no-pre-centered", action="store_true")
    parser.add_argument("--out", default=str(OUT_DIR / "s5_final_501_510.json"))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    epochs_map = {"Level_A": 120, "Level_B": 150, "Level_C": 160, "Level_D_diagnostic": 180}
    raw: dict[str, list[dict[str, object]]] = {}
    summaries: dict[str, dict[str, object]] = {}

    for lvl, items in LEVELS.items():
        print(f"\n=== Stage 5 [{args.cohort}] {lvl} ({dev}, pol={args.wm_policy}, gain={args.wm_gain_mode}/{args.wm_alpha_init}, bg={args.region_bg_mode}) ===")
        rows = []
        for s in seeds:
            cfg = build_cfg(args, s)
            net = SynapGenesis046Substrate(cfg)
            train_items(net, items, epochs_map[lvl], s, args.wm_policy)
            seen = eval_items(net, items, args.wm_policy)
            unseen = eval_items(net, UNSEEN_CTX[lvl], args.wm_policy)
            # Prompt-end entity probe
            px, py = [], []
            with net.eval_context():
                for ei, (pfx, _sfx) in enumerate(items):
                    for wrap in ("", "the ", "big ", "my "):
                        ids = net.codec.encode_ids(wrap + pfx)
                        net.reset_dynamics(reset_wm=True)
                        seal = None
                        for pos, tid in enumerate(ids):
                            seal = net.step_frame_with_wm(tid, wm_policy_mode=args.wm_policy, add_noise=False, explore=False, sample_idx=ei, step_idx=pos)
                        assert seal is not None
                        px.append(seal.ctx_act.detach().cpu().numpy()); py.append(ei)
            px_a = np.stack(px); py_a = np.array(py, dtype=np.int64)
            tr_m = np.array([(i % 4) in (0, 1) for i in range(len(py_a))])
            pr = eval_ridge_probe(px_a[tr_m], py_a[tr_m], px_a[~tr_m], py_a[~tr_m], n_classes=len(items))
            rebind = None
            if lvl in REBIND_SWAPPED:
                net_rb = SynapGenesis046Substrate(cfg)
                train_items(net_rb, REBIND_SWAPPED[lvl], epochs_map[lvl], s + 500, args.wm_policy)
                rebind = eval_items(net_rb, REBIND_SWAPPED[lvl], args.wm_policy)
            fb = run_fast_binding_frozen(net, args.wm_policy) if lvl == "Level_C" else None
            r = {
                "level": lvl, "seed": s,
                "seen_replay": seen, "unseen_ctx": unseen,
                "prompt_probe_acc": float(pr["test_acc"]), "rebinding": rebind,
                "fast_binding_frozen": fb,
                "wm_alpha_final": float(net._effective_wm_alpha()),
            }
            rows.append(r)
            print(f"  seed={s} | ex={seen['exact_rate']:.2f} all={seen['all_exact']} tf={seen['tf_acc']:.3f} dwm={seen['disable_wm_exact']:.2f} cut={seen['cut_ctx_exact']:.2f} sil={seen['silence_audit_ok']} | {[(o['prompt'], o['pred'], o['stop']) for o in seen['outputs']]}")  # type: ignore[index]
        raw[lvl] = rows
        ex_rates = [float(r["seen_replay"]["exact_rate"]) for r in rows]  # type: ignore[index]
        tot_h = sum(int(r["seen_replay"]["exact_hits"]) for r in rows)  # type: ignore[index]
        tot_n = sum(int(r["seen_replay"]["n_items"]) for r in rows)  # type: ignore[index]
        dwms = [float(r["seen_replay"]["disable_wm_exact"]) for r in rows]  # type: ignore[index]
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
            "cut_ctx_mean": float(np.mean([float(r["seen_replay"]["cut_ctx_exact"]) for r in rows])),  # type: ignore[index]
            "prompt_probe_mean": float(np.mean([float(r["prompt_probe_acc"]) for r in rows])),
            "silence_audit_all_ok": bool(all(bool(r["seen_replay"]["silence_audit_ok"]) for r in rows)),  # type: ignore[index]
            "is_diagnostic_only": (lvl == "Level_D_diagnostic"),
            "fast_binding_active_mean": float(np.mean([float(r["fast_binding_frozen"]["active_acc"]) for r in rows if r["fast_binding_frozen"] is not None])) if lvl == "Level_C" else None,  # type: ignore[index]
            "fast_binding_nowm_mean": float(np.mean([float(r["fast_binding_frozen"]["no_wm_acc"]) for r in rows if r["fast_binding_frozen"] is not None])) if lvl == "Level_C" else None,  # type: ignore[index]
        }

    # P0-4: Seen-first 'and' composition (180 epochs; report seen BEFORE heldout!)
    comp_rows = []
    for s in seeds[:5]:
        net_c = SynapGenesis046Substrate(build_cfg(args, s))
        train_items(net_c, COMP_TRAIN_ITEMS, epochs=180, seed=s, wm_pol=args.wm_policy)
        comp_rows.append({
            "seed": s,
            "seen_and_pairs": eval_items(net_c, COMP_TRAIN_ITEMS, args.wm_policy),
            "heldout_and_pairs": eval_items(net_c, COMP_HELDOUT_ITEMS, args.wm_policy),
        })
    comp_sum = {
        "seen_and_exact": float(np.mean([float(r["seen_and_pairs"]["exact_rate"]) for r in comp_rows])),  # type: ignore[index]
        "seen_and_tf": float(np.mean([float(r["seen_and_pairs"]["tf_acc"]) for r in comp_rows])),  # type: ignore[index]
        "heldout_and_exact": float(np.mean([float(r["heldout_and_pairs"]["exact_rate"]) for r in comp_rows])),  # type: ignore[index]
        "heldout_and_tf": float(np.mean([float(r["heldout_and_pairs"]["tf_acc"]) for r in comp_rows])),  # type: ignore[index]
    }
    print(f"\n  COMP P0-4 ('and', 180ep) | SEEN ex={comp_sum['seen_and_exact']:.3f} tf={comp_sum['seen_and_tf']:.3f} | HELDOUT ex={comp_sum['heldout_and_exact']:.3f} tf={comp_sum['heldout_and_tf']:.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S5_final", "cohort": args.cohort,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "config": {
            "wm_policy": args.wm_policy, "wm_gain_mode": args.wm_gain_mode, "wm_alpha_init": args.wm_alpha_init,
            "region_bg_mode": args.region_bg_mode, "adapt_out_bg": (not args.no_adapt_out_bg),
            "use_theta_homeo": (not args.no_theta_homeo), "pre_centered": (not args.no_pre_centered),
        },
        "seeds": seeds, "elapsed_s": float(time.perf_counter() - t0),
        "summaries": summaries, "heldin_composition": {"summary": comp_sum, "raw": comp_rows}, "raw": raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
