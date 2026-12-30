"""Bio 0.4.5 Stage 4: Distinctive episodic coding separability & interleaved micro-sleep (bg_drive=0.0, Dev Seeds [201..205])."""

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
    effective_rank_np,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.5"

# Strictly disjoint input keys & output symbols
ANCHOR_KEYS = list("abcdefghij")
ANCHOR_VALS = list("ABCDEFGHIJ")
UPD_KEYS = list("klmnopqrst")
UPD_OLD_VALS = list("KLMNOPQRST")
UPD_NEW_VALS = list("0123456789")
ADDED_KEYS = list("uvwxyz!@#$")
ADDED_VALS = list("UVWXYZ%^&*")

ENCODE_MODES = ["raw_topk", "centered_topk", "local_comp_sparse"]
SLEEP_MODES = [
    "no_replay",
    "raw_text_replay",
    "endogenous_post_sleep",
    "endogenous_interleaved",
    "spontaneous_interleaved",
    "random_noise_interleaved",
]


def eval_pairs(net: SynapGenesis045Substrate, keys: list[str], vals: list[str]) -> float:
    hits = 0
    with net.eval_context():
        for i, (k, v) in enumerate(zip(keys, vals)):
            kid = net.codec.encode_ids(k)[0]
            vid = net.codec.encode_ids(v)[0]
            net.reset_dynamics(reset_wm=True)
            seal = net.step_frame_with_wm(kid, wm_mode="no_wm", add_noise=False, sample_idx=i, step_idx=0)
            hits += int((not seal.decode.is_zero) and seal.decode.token_id == vid)
    return float(hits / len(keys))


def train_pairs(net: SynapGenesis045Substrate, keys: list[str], vals: list[str], epochs: int, rng: np.random.Generator) -> int:
    upd = 0
    for ep in range(epochs):
        for idx in rng.permutation(len(keys)):
            kid = net.codec.encode_ids(keys[int(idx)])[0]
            vid = net.codec.encode_ids(vals[int(idx)])[0]
            net.reset_dynamics(reset_wm=True)
            seal = net.step_frame_with_wm(kid, wm_mode="no_wm", add_noise=True, sample_idx=ep * 20 + int(idx), step_idx=0)
            net.apply_synapgenesis_update(seal, vid, mode="hybrid", provenance=Provenance.REAL_ENV, wm_mode="no_wm")
            upd += 1
    return upd


def eval_cue_separability(net: SynapGenesis045Substrate, encode_mode: str) -> dict[str, float]:
    """Measure pairwise cue cosine, effective rank, same-item repeatability, and cross-item LOO separability."""
    net.clear_ep_cues()
    vecs = []
    labels = []
    with net.eval_context():
        for rep in range(2):
            for ci, k in enumerate(ANCHOR_KEYS):
                kid = net.codec.encode_ids(k)[0]
                net.reset_dynamics(reset_wm=True)
                seal = net.step_frame_with_wm(kid, wm_mode="no_wm", add_noise=(rep == 1), sample_idx=rep * 20 + ci, step_idx=0)
                rec = net.record_ep_cue(seal.ep_act, encode_mode=encode_mode)
                v = np.zeros(net.cfg.n_ep_pop, dtype=np.float32)
                v[rec.indices.astype(np.int64)] = rec.values.astype(np.float32) / 255.0
                vecs.append(v)
                labels.append(ci)
    x = np.stack(vecs)
    y = np.array(labels, dtype=np.int64)
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    xn = x / norms
    cm = xn @ xn.T

    same_c, diff_c = [], []
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if y[i] == y[j]:
                same_c.append(float(cm[i, j]))
            else:
                diff_c.append(float(cm[i, j]))

    # Leave-one-out nearest cosine neighbor across the 2 noisy views
    hits = 0
    for i in range(len(y)):
        sims = cm[i].copy()
        sims[i] = -1e9
        best_j = int(np.argmax(sims))
        hits += int(y[best_j] == y[i])
    return {
        "pairwise_cos_diff": float(np.mean(diff_c)),
        "same_item_repeat_cos": float(np.mean(same_c)),
        "effective_rank": effective_rank_np(x),
        "detached_loo_acc": float(hits / len(y)),
        "chance": 0.10,
        "bytes_per_cue": float(net.ep_cue_stats()["bytes_per_cue"]),
    }


def run_sleep_trial(sleep_mode: str, encode_mode: str, seed: int, device: str) -> dict[str, object]:
    rng = np.random.default_rng(seed + 555)
    cfg = SynapGenesis045Config(
        seed=seed, device=device, t_frame=8, bg_drive=0.0, wm_mode="no_wm",
        ep_encode_mode=encode_mode, eta_readout=0.30, eta_hidden=0.04,
        sleep_min_margin=1.5, eta_sleep_consolidate=0.08, ep_cue_drive_gain=2.2,
    )
    net = SynapGenesis045Substrate(cfg)
    p1_upd = train_pairs(net, ANCHOR_KEYS + UPD_KEYS, ANCHOR_VALS + UPD_OLD_VALS, epochs=12, rng=rng)

    # Record 20 sparse P_ep cues (strictly zero text/labels!)
    net.clear_ep_cues()
    for rep in range(2):
        for ci, k in enumerate(ANCHOR_KEYS):
            kid = net.codec.encode_ids(k)[0]
            net.reset_dynamics(reset_wm=True)
            with net.eval_context():
                seal = net.step_frame_with_wm(kid, wm_mode="no_wm", add_noise=(rep == 1), sample_idx=rep * 20 + ci, step_idx=0)
                ep_snap = seal.ep_act.clone()
            net.record_ep_cue(ep_snap, encode_mode=encode_mode)

    anc_p1 = eval_pairs(net, ANCHOR_KEYS, ANCHOR_VALS)
    anchor_ids = set(net.codec.encode_ids("".join(ANCHOR_VALS)))
    false_react = 0
    total_sleep = 0

    def run_phase(keys: list[str], vals: list[str]) -> int:
        nonlocal false_react, total_sleep
        eff = 0
        if sleep_mode == "endogenous_interleaved":
            for ep in range(10):
                eff += train_pairs(net, keys, vals, epochs=1, rng=rng)
                for si in range(6):
                    sr = net.run_sleep_step("endogenous_cued", cue_idx=(ep * 6 + si), consolidate=True, sample_idx=ep * 10 + si)
                    total_sleep += 1
                    if sr["consolidated"]:
                        eff += 1
                        false_react += int(int(sr["win_id"]) not in anchor_ids)
        elif sleep_mode == "spontaneous_interleaved":
            for ep in range(10):
                eff += train_pairs(net, keys, vals, epochs=1, rng=rng)
                for si in range(6):
                    sr = net.run_sleep_step("spontaneous", consolidate=True, sample_idx=ep * 10 + si)
                    total_sleep += 1
                    if sr["consolidated"]:
                        eff += 1
                        false_react += int(int(sr["win_id"]) not in anchor_ids)
        elif sleep_mode == "random_noise_interleaved":
            for ep in range(10):
                eff += train_pairs(net, keys, vals, epochs=1, rng=rng)
                for si in range(6):
                    sr = net.run_sleep_step("random_noise", consolidate=True, sample_idx=ep * 10 + si)
                    total_sleep += 1
                    if sr["consolidated"]:
                        eff += 1
                        false_react += int(int(sr["win_id"]) not in anchor_ids)
        elif sleep_mode == "endogenous_post_sleep":
            eff += train_pairs(net, keys, vals, epochs=10, rng=rng)
            for si in range(60):
                sr = net.run_sleep_step("endogenous_cued", cue_idx=si, consolidate=True, sample_idx=si)
                total_sleep += 1
                if sr["consolidated"]:
                    eff += 1
                    false_react += int(int(sr["win_id"]) not in anchor_ids)
        elif sleep_mode == "raw_text_replay":
            for ep in range(10):
                eff += train_pairs(net, keys, vals, epochs=1, rng=rng)
                if ep % 2 == 0:
                    eff += train_pairs(net, ANCHOR_KEYS, ANCHOR_VALS, epochs=1, rng=rng)
        else:
            eff += train_pairs(net, keys, vals, epochs=10, rng=rng)
        return eff

    p2_eff = run_phase(UPD_KEYS, UPD_NEW_VALS)
    anc_p2 = eval_pairs(net, ANCHOR_KEYS, ANCHOR_VALS)
    ures_p2 = eval_pairs(net, UPD_KEYS, UPD_OLD_VALS)
    unew_p2 = eval_pairs(net, UPD_KEYS, UPD_NEW_VALS)

    p3_eff = run_phase(ADDED_KEYS, ADDED_VALS)
    anc_p3 = eval_pairs(net, ANCHOR_KEYS, ANCHOR_VALS)
    unew_p3 = eval_pairs(net, UPD_KEYS, UPD_NEW_VALS)
    add_p3 = eval_pairs(net, ADDED_KEYS, ADDED_VALS)

    return {
        "sleep_mode": sleep_mode, "encode_mode": encode_mode, "seed": seed,
        "anc_p1": anc_p1, "anc_p2": anc_p2, "anc_p3": anc_p3,
        "ures_p2": ures_p2, "unew_p2": unew_p2, "unew_p3": unew_p3, "add_p3": add_p3,
        "false_reactivation_rate": float(false_react / max(1, total_sleep)),
        "effective_updates": int(p1_upd + p2_eff + p3_eff),
        "sleep_consolidations": int(net.sleep_consolidations),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seeds", default="201,202,203,204,205")
    parser.add_argument("--out", default=str(OUT_DIR / "s4_sleep_results.json"))
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    # 4A: Encoding separability audit
    sep_raw, sep_sum = {}, {}
    print(f"\n=== Stage 4A: Episodic Encoding Separability ({dev}) ===")
    for em in ENCODE_MODES:
        rows = []
        for s in seeds:
            cfg = SynapGenesis045Config(seed=s, device=dev, t_frame=8, bg_drive=0.0, wm_mode="no_wm", ep_encode_mode=em)
            net = SynapGenesis045Substrate(cfg)
            rng = np.random.default_rng(s + 555)
            train_pairs(net, ANCHOR_KEYS + UPD_KEYS, ANCHOR_VALS + UPD_OLD_VALS, epochs=12, rng=rng)
            rows.append(eval_cue_separability(net, em))
        sep_raw[em] = rows
        sm = {k: float(np.mean([float(r[k]) for r in rows])) for k in rows[0]}
        sep_sum[em] = sm
        print(f"  {em:20s} | cos_diff={sm['pairwise_cos_diff']:.3f} rep_cos={sm['same_item_repeat_cos']:.3f} rank={sm['effective_rank']:.2f} loo={sm['detached_loo_acc']:.3f}")

    best_enc = max(ENCODE_MODES, key=lambda e: (sep_sum[e]["detached_loo_acc"], -sep_sum[e]["pairwise_cos_diff"]))
    print(f"  -> Best encoding for Stage 4B: {best_enc}")

    # 4B: Sleep schedule comparison
    sleep_raw, sleep_sum = {}, {}
    print(f"\n=== Stage 4B: Interleaved Micro-Sleep vs Post-Task ({dev}, enc={best_enc}) ===")
    for smode in SLEEP_MODES:
        rows = [run_sleep_trial(smode, best_enc, s, dev) for s in seeds]
        sleep_raw[smode] = rows
        sm = {k: float(np.mean([float(r[k]) for r in rows])) for k in ("anc_p1", "anc_p2", "anc_p3", "ures_p2", "unew_p2", "unew_p3", "add_p3", "false_reactivation_rate", "effective_updates", "sleep_consolidations")}
        sleep_sum[smode] = sm
        print(f"  {smode:26s} | anc={sm['anc_p1']:.2f}->{sm['anc_p2']:.2f}->{sm['anc_p3']:.2f} | unew={sm['unew_p2']:.2f}->{sm['unew_p3']:.2f} add={sm['add_p3']:.2f} | false_r={sm['false_reactivation_rate']:.2f} cons={sm['sleep_consolidations']:.0f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S4_sleep",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds, "best_encode_mode": best_enc,
        "elapsed_s": float(time.perf_counter() - t0),
        "separability_summary": sep_sum, "sleep_summary": sleep_sum,
        "raw_separability": sep_raw, "raw_sleep": sleep_raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
