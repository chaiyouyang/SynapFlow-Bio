"""Bio 0.4.5 Stage 1: Strictly paired bg_drive sweep, random/shuffled controls, and 2x2 DC-cancel interaction (Dev Seeds [201..205])."""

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
    build_disjoint_prefix_suffix_templates,
    cluster_bootstrap_ci,
    eval_ridge_probe,
    extract_entity_states,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.5"
SENTENCES_4 = [("a cat", " is red."), ("a dog", " is blue."), ("a bird", " is yellow."), ("a fish", " is pink.")]
ENTITY_SETS = {"main_4": ["cat", "dog", "bird", "fish"], "equal_len_4": ["cat", "dog", "fox", "pig"]}
OFFSETS = [0, 4, 8, 12, 16]
LEVELS_AC = {
    "Level_A": [("cat ", "red"), ("dog ", "blue")],
    "Level_B": [("cat ", "is red."), ("dog ", "is blue.")],
    "Level_C": [("a cat", " is red."), ("a dog", " is blue.")],
}

CONDITIONS = [
    ("bg_0.00", dict(bg_drive=0.00, use_pre_centered_elig=False, use_ff_dc_cancel=False)),
    ("bg_0.03", dict(bg_drive=0.03, use_pre_centered_elig=False, use_ff_dc_cancel=False)),
    ("bg_0.06", dict(bg_drive=0.06, use_pre_centered_elig=False, use_ff_dc_cancel=False)),
    ("bg_0.12", dict(bg_drive=0.12, use_pre_centered_elig=False, use_ff_dc_cancel=False)),
    ("bg_0.24", dict(bg_drive=0.24, use_pre_centered_elig=False, use_ff_dc_cancel=False)),
    ("bg_0.00_pre", dict(bg_drive=0.00, use_pre_centered_elig=True, use_ff_dc_cancel=False)),
    ("bg_0.00_ffdc", dict(bg_drive=0.00, use_pre_centered_elig=False, use_ff_dc_cancel=True)),
    ("bg_0.00_both", dict(bg_drive=0.00, use_pre_centered_elig=True, use_ff_dc_cancel=True)),
    ("bg_0.24_pre", dict(bg_drive=0.24, use_pre_centered_elig=True, use_ff_dc_cancel=False)),
    ("bg_0.24_ffdc", dict(bg_drive=0.24, use_pre_centered_elig=False, use_ff_dc_cancel=True)),
    ("bg_0.24_both", dict(bg_drive=0.24, use_pre_centered_elig=True, use_ff_dc_cancel=True)),
    ("random_init_bg0", dict(bg_drive=0.00, use_pre_centered_elig=False, use_ff_dc_cancel=False)),
    ("shuffled_labels_bg0", dict(bg_drive=0.00, use_pre_centered_elig=False, use_ff_dc_cancel=False)),
]


def train_items(net: SynapGenesis045Substrate, items: list[tuple[str, str]], epochs: int, seed: int, wm_mode: str = "no_wm") -> None:
    rng = np.random.default_rng(seed + 55)
    for ep in range(epochs):
        for idx in rng.permutation(len(items)):
            pfx, sfx = items[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_mode=wm_mode, add_noise=True, sample_idx=ep * 10 + int(idx), step_idx=pos)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, wm_mode=wm_mode, reset_wm_traces=(pos == len(ids) - 2))


def run_one(name: str, kw: dict[str, object], seed: int, device: str) -> dict[str, object]:
    cfg = SynapGenesis045Config(seed=seed, device=device, t_frame=10, wm_mode="no_wm", **kw)  # type: ignore[arg-type]
    net = SynapGenesis045Substrate(cfg)
    init_snap = net.snapshot_full_state()

    # 1. 4-sentence TF & saturation
    if name != "random_init_bg0":
        train_items(net, SENTENCES_4, epochs=35, seed=seed, wm_mode="no_wm")
    hits, tot = 0, 0
    sat_max = 0.0
    e_rates = []
    with net.eval_context():
        for si, (pfx, sfx) in enumerate(SENTENCES_4):
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_mode="no_wm", add_noise=False, sample_idx=si, step_idx=pos)
                sat_max = max(sat_max, float((seal.frame_act[: net.n_exc] >= 0.30).float().mean().item()))
                e_rates.append(float(seal.frame_act[: net.n_exc].mean().item()))
                if pos >= start:
                    tot += 1
                    hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])
    tf_acc = float(hits / max(1, tot)) if name != "random_init_bg0" else 0.0

    # 2. Disjoint unseen-prefix AND unseen-suffix 4-entity delayed probe (32x8 subsample = 64 templates each for fast rigorous sweep)
    tr_all, te_all = build_disjoint_prefix_suffix_templates(seed=2026)
    tr_sub, te_sub = tr_all[::4], te_all[::4]  # 32 disjoint train & 32 disjoint test templates (zero pfx AND sfx overlap!)
    shuf_rng = np.random.default_rng(seed + 777)
    probes_res: dict[str, dict[str, float]] = {}
    for es_name, ents in ENTITY_SETS.items():
        tr_by, y_tr = extract_entity_states(net, tr_sub, ents, OFFSETS, add_noise=False, wm_mode="no_wm")
        te_by, y_te = extract_entity_states(net, te_sub, ents, OFFSETS, add_noise=False, wm_mode="no_wm")
        if name == "shuffled_labels_bg0":
            y_tr = shuf_rng.permutation(y_tr)
        probes_res[es_name] = {str(o): eval_ridge_probe(tr_by[o], y_tr, te_by[o], y_te, n_classes=4)["test_acc"] for o in OFFSETS}

    # 3. Free generation Level A-C from the exact same initial weights (skip for random_init/shuffled)
    gen_res: dict[str, float] = {}
    if name not in ("random_init_bg0", "shuffled_labels_bg0"):
        for lvl, items in LEVELS_AC.items():
            net_g = SynapGenesis045Substrate(SynapGenesis045Config(seed=seed, device=device, t_frame=12, wm_mode="no_wm", **kw))  # type: ignore[arg-type]
            net_g.restore_full_state(init_snap)
            train_items(net_g, items, epochs=(120 if lvl == "Level_A" else 150), seed=seed, wm_mode="no_wm")
            ex = 0
            with net_g.eval_context():
                for si, (pfx, sfx) in enumerate(items):
                    g = net_g.generate_from_spikes(pfx, max_len=len(sfx) + 5, add_noise=False, wm_mode="no_wm", sample_idx=si)
                    ex += int(str(g["text"]) == sfx and g["stop_reason"] == "eos")
            gen_res[lvl] = float(ex / len(items))

    return {
        "condition": name, "seed": seed, "tf_acc": tf_acc,
        "sat_max": sat_max, "e_rate_mean": float(np.mean(e_rates)),
        "probes": probes_res, "gen_ac": gen_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="201,202,203,204,205")
    parser.add_argument("--out", default=str(OUT_DIR / "s1_bgdrive_results.json"))
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    raw, summaries = {}, {}
    for name, kw in CONDITIONS:
        print(f"\n=== Stage 1: {name} ({dev}, seeds={seeds}) ===")
        rows = [run_one(name, kw, s, dev) for s in seeds]
        raw[name] = rows
        tfs = [float(r["tf_acc"]) for r in rows]
        m4 = [float(r["probes"]["main_4"]["4"]) for r in rows]  # type: ignore[index]
        m8 = [float(r["probes"]["main_4"]["8"]) for r in rows]  # type: ignore[index]
        m12 = [float(r["probes"]["main_4"]["12"]) for r in rows]  # type: ignore[index]
        e4 = [float(r["probes"]["equal_len_4"]["4"]) for r in rows]  # type: ignore[index]
        gen_sum = {lvl: float(np.mean([r["gen_ac"][lvl] for r in rows])) for lvl in LEVELS_AC if rows[0]["gen_ac"]}  # type: ignore[index]
        sm = {
            "tf_mean": float(np.mean(tfs)), "tf_std": float(np.std(tfs)), "tf_ci": cluster_bootstrap_ci(tfs),
            "sat_max": float(max(r["sat_max"] for r in rows)),
            "e_rate_mean": float(np.mean([r["e_rate_mean"] for r in rows])),
            "main_4_by_off": {str(o): float(np.mean([r["probes"]["main_4"][str(o)] for r in rows])) for o in OFFSETS},  # type: ignore[index]
            "equal_len_4_by_off": {str(o): float(np.mean([r["probes"]["equal_len_4"][str(o)] for r in rows])) for o in OFFSETS},  # type: ignore[index]
            "gen_ac": gen_sum,
        }
        summaries[name] = sm
        gs = " ".join(f"{k}={v:.2f}" for k, v in gen_sum.items())
        print(f"  tf={sm['tf_mean']:.3f}±{sm['tf_std']:.3f} sat={sm['sat_max']:.3f} E={sm['e_rate_mean']:.3f} | main[4/8/12]={np.mean(m4):.3f}/{np.mean(m8):.3f}/{np.mean(m12):.3f} eq[4]={np.mean(e4):.3f} | {gs}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S1_bg_drive",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds, "offsets": OFFSETS,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "summaries": summaries, "raw": raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
