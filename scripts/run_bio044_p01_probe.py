"""Bio 0.4.4 Stage P0-1: 64-template held-out entity probe, equal-length control, and DC-cancel ablations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio044 import (
    Provenance,
    SynapGenesis044Config,
    SynapGenesis044Substrate,
    build_64_entity_templates,
    eval_ridge_probe,
    extract_entity_states,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.4"
SENTENCES_4 = [
    ("a cat", " is red."),
    ("a dog", " is blue."),
    ("a bird", " is green."),
    ("a fish", " is gray."),
]
ENTITY_SETS = {
    "main_4": ["cat", "dog", "bird", "fish"],
    "equal_len_4": ["cat", "dog", "fox", "pig"],
}
OFFSETS = [0, 1, 2, 4, 6, 8, 12, 16]

CONDITIONS = [
    ("trained_base", dict(use_ctx_sparse_comp=True, use_ctx_decorr=True, use_ctx_fast_slow=True, use_pre_centered_elig=False, use_ff_dc_cancel=False, bg_drive=0.24)),
    ("pre_centered_elig", dict(use_ctx_sparse_comp=True, use_ctx_decorr=True, use_ctx_fast_slow=True, use_pre_centered_elig=True, use_ff_dc_cancel=False, bg_drive=0.24)),
    ("ff_dc_cancel", dict(use_ctx_sparse_comp=True, use_ctx_decorr=True, use_ctx_fast_slow=True, use_pre_centered_elig=False, use_ff_dc_cancel=True, bg_drive=0.24)),
    ("both_centered_ffdc", dict(use_ctx_sparse_comp=True, use_ctx_decorr=True, use_ctx_fast_slow=True, use_pre_centered_elig=True, use_ff_dc_cancel=True, bg_drive=0.24)),
    ("bg_drive_zero", dict(use_ctx_sparse_comp=True, use_ctx_decorr=True, use_ctx_fast_slow=True, use_pre_centered_elig=False, use_ff_dc_cancel=False, bg_drive=0.0)),
    ("random_init", dict(use_ctx_sparse_comp=True, use_ctx_decorr=True, use_ctx_fast_slow=True, use_pre_centered_elig=False, use_ff_dc_cancel=False, bg_drive=0.24)),
    ("shuffled_labels", dict(use_ctx_sparse_comp=True, use_ctx_decorr=True, use_ctx_fast_slow=True, use_pre_centered_elig=False, use_ff_dc_cancel=False, bg_drive=0.24)),
]


def train_4sent(net: SynapGenesis044Substrate, epochs: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed + 55)
    for _ep in range(epochs):
        order = rng.permutation(len(SENTENCES_4))
        for idx in order:
            pfx, sfx = SENTENCES_4[int(idx)]
            full = pfx + sfx
            ids = net.codec.encode_ids(full, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=True)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)

    # Evaluate teacher-forced accuracy on suffix positions + saturation check
    hits = 0
    tot = 0
    sat_vals: list[float] = []
    tie_rng = np.random.default_rng(seed + 999)
    with net.eval_context():
        for pfx, sfx in SENTENCES_4:
            full = pfx + sfx
            ids = net.codec.encode_ids(full, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=False, tie_rng=tie_rng)
                sat_vals.append(float((seal.frame_act[: net.n_exc] >= 0.30).float().mean().item()))
                if pos >= start:
                    tot += 1
                    hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])
    return {"tf_acc": float(hits / max(1, tot)), "sat_max": float(max(sat_vals) if sat_vals else 0.0)}


def run_condition(name: str, kw: dict[str, object], seed: int, device: str, epochs: int = 35) -> dict[str, object]:
    cfg = SynapGenesis044Config(seed=seed, device=device, pop_k=8, t_frame=10, **kw)  # type: ignore[arg-type]
    net = SynapGenesis044Substrate(cfg)
    if name == "random_init":
        train_stats = {"tf_acc": 0.0, "sat_max": 0.0}
    else:
        train_stats = train_4sent(net, epochs=epochs, seed=seed)

    train_t, test_t = build_64_entity_templates(seed=2026)
    probe_results: dict[str, dict[str, dict[str, float]]] = {}
    shuf_rng = np.random.default_rng(seed + 7777)

    for es_name, entities in ENTITY_SETS.items():
        tr_by_off, y_tr = extract_entity_states(net, train_t, entities, OFFSETS, add_noise=False)
        te_by_off, y_te = extract_entity_states(net, test_t, entities, OFFSETS, add_noise=False)
        if name == "shuffled_labels":
            y_tr = shuf_rng.permutation(y_tr)
        off_res: dict[str, dict[str, float]] = {}
        for o in OFFSETS:
            off_res[str(o)] = eval_ridge_probe(tr_by_off[o], y_tr, te_by_off[o], y_te, n_classes=4, l2=1.0)
        probe_results[es_name] = off_res

    return {"condition": name, "seed": seed, "train_stats": train_stats, "probes": probe_results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="301,302,303,304,305")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--out", default=str(OUT_DIR / "p01_probe_results.json"))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    raw: dict[str, list[dict[str, object]]] = {}
    summaries: dict[str, dict[str, object]] = {}
    for name, kw in CONDITIONS:
        print(f"\n=== P0-1 Condition: {name} ({dev}) ===")
        rows = [run_condition(name, kw, s, dev, epochs=args.epochs) for s in seeds]
        raw[name] = rows
        tf_accs = [float(r["train_stats"]["tf_acc"]) for r in rows]  # type: ignore[index]
        sat_max = max(float(r["train_stats"]["sat_max"]) for r in rows)  # type: ignore[index]
        es_sum = {}
        for es_name in ENTITY_SETS:
            es_sum[es_name] = {
                str(o): {
                    "test_acc_mean": float(np.mean([r["probes"][es_name][str(o)]["test_acc"] for r in rows])),  # type: ignore[index]
                    "test_acc_std": float(np.std([r["probes"][es_name][str(o)]["test_acc"] for r in rows])),  # type: ignore[index]
                }
                for o in OFFSETS
            }
        summaries[name] = {"tf_acc_mean": float(np.mean(tf_accs)), "tf_acc_std": float(np.std(tf_accs)), "sat_max": sat_max, "probes": es_sum}
        m0 = es_sum["main_4"]["0"]["test_acc_mean"]
        m4 = es_sum["main_4"]["4"]["test_acc_mean"]
        m8 = es_sum["main_4"]["8"]["test_acc_mean"]
        e4 = es_sum["equal_len_4"]["4"]["test_acc_mean"]
        print(f"  tf={np.mean(tf_accs):.3f}±{np.std(tf_accs):.3f} sat={sat_max:.3f} | main[0/4/8]={m0:.3f}/{m4:.3f}/{m8:.3f} | eqlen[4]={e4:.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "P0-1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "offsets": OFFSETS,
        "epochs": args.epochs,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "summaries": summaries,
        "raw": raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
