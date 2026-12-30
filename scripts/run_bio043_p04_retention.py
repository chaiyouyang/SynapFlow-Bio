"""Bio 0.4.3 Stage P0-4: 3 disjoint knowledge sets + 2x2 independent mature-protection x replay ablation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio043 import Provenance, SynapGenesis043Config, SynapGenesis043Substrate

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.3" / "p04_retention_results.json"
SEEDS = [301, 302, 303, 304, 305]
CONDITIONS = [
    ("none", False, False),
    ("protect_only", True, False),
    ("replay_only", False, True),
    ("protect_and_replay", True, True),
]


def build_disjoint_sets(net: SynapGenesis043Substrate, seed: int) -> dict[str, list[tuple[list[int], int]]]:
    """30 strictly disjoint input keys: 10 anchor + 10 updated (old->new) + 10 added."""
    rng = np.random.default_rng(seed + 777)
    enc = net.codec.encode_ids
    keys = rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789"), size=30, replace=False).tolist()
    val_pool = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()")
    rng.shuffle(val_pool)

    anchor_10 = [(enc(keys[i]), enc(val_pool[i])[0]) for i in range(10)]
    upd_old_10 = [(enc(keys[10 + i]), enc(val_pool[10 + i])[0]) for i in range(10)]
    upd_new_10 = [(enc(keys[10 + i]), enc(val_pool[20 + i])[0]) for i in range(10)]
    added_10 = [(enc(keys[20 + i]), enc(val_pool[i])[0]) for i in range(10)]  # disjoint inputs from anchor
    return {
        "anchor_10": anchor_10,
        "upd_old_10": upd_old_10,
        "upd_new_10": upd_new_10,
        "added_10": added_10,
    }


def eval_set(net: SynapGenesis043Substrate, seqs: list[tuple[list[int], int]], tie_seed: int) -> float:
    rng = np.random.default_rng(tie_seed)
    hits = 0
    with net.eval_context():
        for inp_ids, tgt in seqs:
            net.reset_dynamics(reset_wm=True)
            seal = None
            for tid in inp_ids:
                seal = net.run_frame_char(tid, add_noise=False, tie_rng=rng)
            assert seal is not None
            hits += int((not seal.decode.is_zero) and seal.decode.token_id == tgt)
    return hits / max(1, len(seqs))


def train_batch(net: SynapGenesis043Substrate, seqs: list[tuple[list[int], int]], epochs: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for idx in rng.permutation(len(seqs)):
            inp_ids, tgt = seqs[int(idx)]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for tid in inp_ids:
                seal = net.run_frame_char(tid, add_noise=True)
            assert seal is not None
            net.apply_synapgenesis_update(seal, tgt, mode="hybrid", provenance=Provenance.REAL_ENV)


def run_cond(name: str, use_protect: bool, use_replay: bool, seed: int, device: str) -> dict[str, object]:
    net = SynapGenesis043Substrate(SynapGenesis043Config(seed=seed, device=device, pop_k=8))
    sets = build_disjoint_sets(net, seed)

    # Phase 1: learn anchor_10 + upd_old_10
    p1_data = sets["anchor_10"] + sets["upd_old_10"]
    train_batch(net, p1_data, epochs=50, seed=seed + 1)
    anchor_p1 = eval_set(net, sets["anchor_10"], seed + 10)
    upd_old_p1 = eval_set(net, sets["upd_old_10"], seed + 11)

    frozen_cnt = 0
    w_frozen_snap = None
    frozen_mask = None
    if use_protect:
        frozen_cnt = net.freeze_top_plastic_synapses(frac=0.35)
        frozen_mask = net.syn_m_plastic < 0.5
        w_frozen_snap = net.syn_w[frozen_mask].clone()

    # Phase 2: update upd_old_10 -> upd_new_10 (with or without anchor replay)
    p2_data = sets["upd_new_10"] + (sets["anchor_10"] if use_replay else [])
    train_batch(net, p2_data, epochs=45, seed=seed + 2)
    anchor_p2 = eval_set(net, sets["anchor_10"], seed + 20)
    upd_new_p2 = eval_set(net, sets["upd_new_10"], seed + 21)
    old_res_p2 = eval_set(net, sets["upd_old_10"], seed + 22)

    # Phase 3: add 10 brand-new disjoint facts
    p3_data = sets["added_10"] + (sets["anchor_10"] + sets["upd_new_10"] if use_replay else [])
    train_batch(net, p3_data, epochs=45, seed=seed + 3)
    anchor_p3 = eval_set(net, sets["anchor_10"], seed + 30)
    upd_new_p3 = eval_set(net, sets["upd_new_10"], seed + 31)
    old_res_p3 = eval_set(net, sets["upd_old_10"], seed + 32)
    added_p3 = eval_set(net, sets["added_10"], seed + 33)

    drift = 0.0
    if frozen_mask is not None and w_frozen_snap is not None:
        drift = float(torch.abs(net.syn_w[frozen_mask] - w_frozen_snap).max().item())

    return {
        "condition": name,
        "seed": seed,
        "use_protect": use_protect,
        "use_replay": use_replay,
        "frozen_syn_frac": frozen_cnt / net.n_syn,
        "frozen_weight_drift": drift,
        "anchor_p1": anchor_p1,
        "upd_old_p1": upd_old_p1,
        "anchor_p2": anchor_p2,
        "update_new_acc_p2": upd_new_p2,
        "old_answer_residual_p2": old_res_p2,
        "anchor_p3": anchor_p3,
        "update_new_acc_p3": upd_new_p3,
        "old_answer_residual_p3": old_res_p3,
        "added_new_acc_p3": added_p3,
    }


def main() -> None:
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    dev_idx = 1 if device == "cuda:1" else 0
    torch.cuda.set_device(dev_idx)
    t0 = time.perf_counter()

    summaries: dict[str, dict[str, float]] = {}
    raw: dict[str, list[dict[str, object]]] = {}
    for name, up, ur in CONDITIONS:
        print(f"\n=== P0-4 Retention: {name} ({device}) ===")
        rows = []
        for s in SEEDS:
            r = run_cond(name, up, ur, s, device)
            rows.append(r)
            print(
                f"  seed={s} | anc={r['anchor_p1']:.2f}->{r['anchor_p2']:.2f}->{r['anchor_p3']:.2f} "
                f"| upd_new={r['update_new_acc_p2']:.2f}->{r['update_new_acc_p3']:.2f} "
                f"| old_res={r['old_answer_residual_p2']:.2f}->{r['old_answer_residual_p3']:.2f} "
                f"| add={r['added_new_acc_p3']:.2f} | drift={r['frozen_weight_drift']:.1e}"
            )
        raw[name] = rows
        summaries[name] = {
            k: float(np.mean([float(r[k]) for r in rows]))  # type: ignore[arg-type]
            for k in (
                "frozen_syn_frac", "frozen_weight_drift",
                "anchor_p1", "anchor_p2", "anchor_p3",
                "update_new_acc_p2", "old_answer_residual_p2",
                "update_new_acc_p3", "old_answer_residual_p3", "added_new_acc_p3",
            )
        }
        summaries[name]["anchor_p3_std"] = float(np.std([float(r["anchor_p3"]) for r in rows]))  # type: ignore[arg-type]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-4",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx),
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
