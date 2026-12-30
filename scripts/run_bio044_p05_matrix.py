"""Bio 0.4.4 Stage P0-5: Full Stage x Task retention matrix separating prefix conflict, overwrite, and unrelated forgetting."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio044 import Provenance, SynapGenesis044Config, SynapGenesis044Substrate

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.4"

# Strictly paired stages with zero artificial "a cat" prefix-EOS replay leak!
STAGES: list[tuple[str, list[tuple[str, str]], int]] = [
    ("S1_ab", [("a", "b")], 80),
    ("S2_cat", [("c", "at")], 100),
    ("S3_cats", [("c", "ats")], 100),          # legitimate_prefix_conflict with S2_cat ('c')
    ("S4_lvlA", [("cat ", "red"), ("dog ", "blue")], 140),
    ("S5_lvlB", [("cat ", "is red."), ("dog ", "is blue.")], 160),
    ("S6_overwrite", [("cat ", "is blue."), ("dog ", "is blue.")], 160),  # intended_overwrite on 'cat '
]

# Explicit delta taxonomy per BIO-0034 / BIO-0035
DELTA_TAXONOMY: dict[tuple[str, str], str] = {
    ("S3_cats", "S2_cat"): "legitimate_prefix_conflict",
    ("S5_lvlB", "S4_lvlA"): "legitimate_prefix_conflict",
    ("S6_overwrite", "S4_lvlA"): "legitimate_prefix_conflict",
    ("S6_overwrite", "S5_lvlB"): "intended_overwrite",
}


def train_stage(net: SynapGenesis044Substrate, items: list[tuple[str, str]], epochs: int, rng: np.random.Generator) -> None:
    for _ep in range(epochs):
        order = rng.permutation(len(items))
        for idx in order:
            pfx, sfx = items[int(idx)]
            full = pfx + sfx
            ids = net.codec.encode_ids(full, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=True)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)


def eval_stage(net: SynapGenesis044Substrate, items: list[tuple[str, str]], seed: int) -> dict[str, object]:
    tie_rng = np.random.default_rng(seed + 707)
    exact_hits = 0
    first_char_hits = 0
    suffix_hits = 0
    suffix_tot = 0
    outs = []
    with net.eval_context():
        for pfx, sfx in items:
            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 5, add_noise=False, tie_rng=tie_rng)
            txt = str(g["text"])
            ex = (txt == sfx) and (g["stop_reason"] == "eos")
            exact_hits += int(ex)
            if len(txt) >= 1 and len(sfx) >= 1:
                first_char_hits += int(txt[0] == sfx[0])
            for a, b in zip(txt[1:], sfx[1:]):
                suffix_hits += int(a == b)
            suffix_tot += max(0, len(sfx) - 1)
            outs.append({"prompt": pfx, "target": sfx, "pred": txt, "stop": g["stop_reason"], "exact": ex})
    return {
        "exact_rate": float(exact_hits / len(items)),
        "first_char_acc": float(first_char_hits / len(items)),
        "suffix_char_acc": float(suffix_hits / suffix_tot) if suffix_tot > 0 else 1.0,
        "outputs": outs,
    }


def run_seed(seed: int, device: str) -> dict[str, object]:
    cfg = SynapGenesis044Config(
        seed=seed,
        device=device,
        pop_k=8,
        t_frame=12,
        use_ctx_sparse_comp=True,
        use_ctx_decorr=True,
        use_ctx_fast_slow=True,
        use_out_homeo=True,
    )
    # Continual track
    net_c = SynapGenesis044Substrate(cfg)
    init_snap = net_c.snapshot_full_state()
    rng_c = np.random.default_rng(seed + 100)

    matrix_c: dict[str, dict[str, dict[str, object]]] = {}
    indp_scores: dict[str, dict[str, object]] = {}

    for st_name, st_items, st_epochs in STAGES:
        train_stage(net_c, st_items, st_epochs, rng_c)
        row: dict[str, dict[str, object]] = {}
        for eval_name, eval_items, _ in STAGES:
            row[eval_name] = eval_stage(net_c, eval_items, seed)
        matrix_c[st_name] = row

        # Strictly paired independent control: EXACT same initial weights + RNG seed!
        net_i = SynapGenesis044Substrate(cfg)
        net_i.restore_full_state(init_snap)
        rng_i = np.random.default_rng(seed + 100)
        train_stage(net_i, st_items, st_epochs, rng_i)
        indp_scores[st_name] = eval_stage(net_i, st_items, seed)

    return {"seed": seed, "cont_matrix": matrix_c, "indp_scores": indp_scores}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="301,302,303,304,305")
    parser.add_argument("--out", default=str(OUT_DIR / "p05_matrix_results.json"))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    rows = []
    for s in seeds:
        print(f"=== P0-5 Seed {s} ({dev}) ===")
        r = run_seed(s, dev)
        rows.append(r)
        for st_name, _, _ in STAGES:
            c_diag = r["cont_matrix"][st_name][st_name]["exact_rate"]  # type: ignore[index]
            i_diag = r["indp_scores"][st_name]["exact_rate"]  # type: ignore[index]
            print(f"  {st_name:14s} | CONT={c_diag:.2f} | INDP={i_diag:.2f}")

    # Mean retention matrix + categorized deltas relative to own peak/diagonal
    names = [s[0] for s in STAGES]
    mean_matrix: dict[str, dict[str, float]] = {}
    mean_indp: dict[str, float] = {}
    for sn in names:
        mean_indp[sn] = float(np.mean([r["indp_scores"][sn]["exact_rate"] for r in rows]))  # type: ignore[index]
        mean_matrix[sn] = {
            en: float(np.mean([r["cont_matrix"][sn][en]["exact_rate"] for r in rows]))  # type: ignore[index]
            for en in names
        }

    cat_deltas: dict[str, list[dict[str, object]]] = {
        "legitimate_prefix_conflict": [],
        "intended_overwrite": [],
        "unrelated_forgetting": [],
    }
    for si, sn in enumerate(names):
        for ei, en in enumerate(names):
            if ei >= si:
                continue
            delta = mean_matrix[sn][en] - mean_matrix[en][en]
            cat = DELTA_TAXONOMY.get((sn, en), "unrelated_forgetting")
            cat_deltas[cat].append({"after_stage": sn, "task": en, "baseline": mean_matrix[en][en], "current": mean_matrix[sn][en], "delta": delta})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "P0-5",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "mean_retention_matrix": mean_matrix,
        "mean_indp_scores": mean_indp,
        "categorized_deltas": cat_deltas,
        "raw": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
