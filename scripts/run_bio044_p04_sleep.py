"""Bio 0.4.4 Stage P0-4: 5-way bionic sleep, sparse P_ep cue replay, anti-cache audits, disjoint keys/symbols."""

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
    eval_ridge_probe,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.4"

# Strictly disjoint input keys AND strictly disjoint output symbols (BIO-0035 §4.3)
ANCHOR_KEYS = list("abcdefghij")
ANCHOR_VALS = list("ABCDEFGHIJ")
UPD_KEYS = list("klmnopqrst")          # IDENTICAL keys across upd_old -> upd_new!
UPD_OLD_VALS = list("KLMNOPQRST")
UPD_NEW_VALS = list("0123456789")
ADDED_KEYS = list("uvwxyz!@#$")
ADDED_VALS = list("UVWXYZ%^&*")

assert len(set(ANCHOR_KEYS) & set(UPD_KEYS)) == 0
assert len(set(ANCHOR_KEYS) & set(ADDED_KEYS)) == 0
assert len(set(UPD_KEYS) & set(ADDED_KEYS)) == 0
assert len(set(ANCHOR_VALS) & set(UPD_OLD_VALS)) == 0
assert len(set(ANCHOR_VALS) & set(UPD_NEW_VALS)) == 0
assert len(set(ANCHOR_VALS) & set(ADDED_VALS)) == 0
assert len(set(UPD_OLD_VALS) & set(UPD_NEW_VALS)) == 0
assert len(set(UPD_NEW_VALS) & set(ADDED_VALS)) == 0

MAIN_MODES = [
    "no_replay",
    "raw_text_replay",
    "endogenous_cued_replay",
    "spontaneous_replay",
    "random_noise_replay",
]


def eval_pairs(net: SynapGenesis044Substrate, keys: list[str], vals: list[str], seed: int) -> float:
    tie_rng = np.random.default_rng(seed + 919)
    hits = 0
    with net.eval_context():
        for k, v in zip(keys, vals):
            kid = net.codec.encode_ids(k)[0]
            vid = net.codec.encode_ids(v)[0]
            net.reset_dynamics(reset_wm=True)
            seal = net.run_frame_char(kid, add_noise=False, tie_rng=tie_rng)
            hits += int((not seal.decode.is_zero) and seal.decode.token_id == vid)
    return float(hits / len(keys))


def train_pairs(
    net: SynapGenesis044Substrate,
    keys: list[str],
    vals: list[str],
    epochs: int,
    rng: np.random.Generator,
    record_cues: bool = False,
) -> tuple[int, int]:
    updates = 0
    ticks = 0
    for ep_i in range(epochs):
        order = rng.permutation(len(keys))
        for idx in order:
            k = keys[int(idx)]
            v = vals[int(idx)]
            kid = net.codec.encode_ids(k)[0]
            vid = net.codec.encode_ids(v)[0]
            net.reset_dynamics(reset_wm=True)
            seal = net.run_frame_char(kid, add_noise=True)
            net.apply_synapgenesis_update(seal, vid, mode="hybrid", provenance=Provenance.REAL_ENV)
            updates += 1
            ticks += net.cfg.t_frame
            # Record sparse P_ep cue once per anchor item in the final waking epoch
            if record_cues and ep_i == epochs - 1:
                net.record_ep_cue(seal.ep_act, span_frames=1)
    return updates, ticks


def run_detached_cue_probe(net: SynapGenesis044Substrate, cue_labels: list[int], seed: int) -> dict[str, float]:
    """Anti-cache audit: try decoding anchor class directly from stored sparse P_ep cues detached from SNN."""
    if len(net.ep_cues) < 4 or len(cue_labels) != len(net.ep_cues):
        return {"detached_probe_acc": 0.0, "chance": 0.1}
    d = net.cfg.n_ep_pop
    x = np.zeros((len(net.ep_cues), d), dtype=np.float32)
    for i, rec in enumerate(net.ep_cues):
        x[i, rec.indices.astype(np.int64)] = rec.values.astype(np.float32) / 255.0
    y = np.array(cue_labels, dtype=np.int64)
    # Build two noisy/perturbed views only if >=10 unique classes so probe can be evaluated without duplicating exact labels
    rng = np.random.default_rng(seed + 4444)
    # Leave-one-out cosine centroid similarity against remaining cues (chance = 1/10 if distinct classes)
    hits = 0
    for i in range(len(y)):
        # With 2 cues per class we get real held-out LOO; with 1 cue per class measure self-separability only
        same = [j for j in range(len(y)) if j != i and y[j] == y[i]]
        if not same:
            # No second cue for same class => genuine held-out acc is undefined/0
            continue
        best_c = -1
        best_d = 1e18
        for c in sorted(set(y.tolist())):
            mem = [j for j in range(len(y)) if j != i and y[j] == c]
            if not mem:
                continue
            cent = x[mem].mean(axis=0)
            dist = float(np.linalg.norm(x[i] - cent))
            if dist < best_d:
                best_d = dist
                best_c = c
        hits += int(best_c == int(y[i]))
    # Also compute mean pairwise cosine across the stored cues
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    xn = x / norms
    cm = xn @ xn.T
    off = ~np.eye(len(x), dtype=bool)
    mean_cos = float(cm[off].mean())
    n_with_pair = sum(1 for i in range(len(y)) if any(j != i and y[j] == y[i] for j in range(len(y))))
    _ = rng
    return {
        "detached_loo_acc": float(hits / n_with_pair) if n_with_pair > 0 else 0.0,
        "cue_pairwise_cos": mean_cos,
        "n_cues_checked": len(net.ep_cues),
        "chance": 0.10,
    }


def run_trial(
    mode: str,
    mature_freeze: bool,
    seed: int,
    device: str,
    cue_shuffle: bool = False,
    cue_delete_frac: float = 0.0,
    sleep_steps_override: int | None = None,
) -> dict[str, object]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 555)
    cfg = SynapGenesis044Config(
        seed=seed,
        device=device,
        pop_k=8,
        t_frame=8,
        use_out_homeo=True,
        eta_readout=0.30,
        eta_hidden=0.04,
        ep_cue_k=16,
        ep_cue_max=32,
        ep_cue_drive_gain=2.0,
        sleep_min_margin=2.0,
        eta_sleep_consolidate=0.05,
    )
    net = SynapGenesis044Substrate(cfg)

    # Phase 1: train anchor_10 + upd_old_10 (record 20 sparse P_ep cues: 10 anchor + 10 upd_old? Strictly anchor_10 for clean test)
    p1_upd, p1_ticks = 0, 0
    u, tk = train_pairs(net, ANCHOR_KEYS + UPD_KEYS, ANCHOR_VALS + UPD_OLD_VALS, epochs=12, rng=rng, record_cues=False)
    p1_upd += u; p1_ticks += tk

    # Record 2 sparse P_ep cues per anchor item (20 cues total, <= 32 cap, zero text/labels!)
    cue_labels: list[int] = []
    for _pass in range(2):
        for ci, (k, _v) in enumerate(zip(ANCHOR_KEYS, ANCHOR_VALS)):
            kid = net.codec.encode_ids(k)[0]
            net.reset_dynamics(reset_wm=True)
            with net.eval_context():
                seal = net.run_frame_char(kid, add_noise=(_pass == 1))
                ep_snap = seal.ep_act.clone()
            net.record_ep_cue(ep_snap, span_frames=1)
            cue_labels.append(ci)

    cue_stats = net.ep_cue_stats()
    detached_audit = run_detached_cue_probe(net, cue_labels, seed)

    anc_p1 = eval_pairs(net, ANCHOR_KEYS, ANCHOR_VALS, seed)
    uold_p1 = eval_pairs(net, UPD_KEYS, UPD_OLD_VALS, seed)

    if mature_freeze:
        net.freeze_top_plastic_synapses(frac=0.35)

    # Phase 2: overwrite upd_old_10 -> upd_new_10 (same keys, new values!) + replay/sleep
    # Main fairness: equal new-data exposure (epochs=10 => 100 updates) and fixed 60 sleep/replay steps
    n_sleep = 60 if sleep_steps_override is None else int(sleep_steps_override)
    p2_new_upd, p2_ticks = train_pairs(net, UPD_KEYS, UPD_NEW_VALS, epochs=10, rng=rng)
    p2_eff_upd = p2_new_upd
    p2_old_exp = 0
    if mode == "raw_text_replay":
        u_r, tk_r = train_pairs(net, ANCHOR_KEYS, ANCHOR_VALS, epochs=max(1, n_sleep // 10), rng=rng)
        p2_eff_upd += u_r; p2_ticks += tk_r; p2_old_exp += u_r
    elif mode in ("endogenous_cued_replay", "spontaneous_replay", "random_noise_replay"):
        for si in range(n_sleep):
            sr = net.run_sleep_step(mode=mode, cue_idx=si, shuffle_cue=cue_shuffle, delete_frac=cue_delete_frac, consolidate=True)
            p2_ticks += net.cfg.t_frame
            if sr["consolidated"]:
                p2_eff_upd += 1

    anc_p2 = eval_pairs(net, ANCHOR_KEYS, ANCHOR_VALS, seed)
    uold_res_p2 = eval_pairs(net, UPD_KEYS, UPD_OLD_VALS, seed)
    unew_p2 = eval_pairs(net, UPD_KEYS, UPD_NEW_VALS, seed)

    # Phase 3: add completely disjoint added_10 + replay/sleep
    p3_new_upd, p3_ticks = train_pairs(net, ADDED_KEYS, ADDED_VALS, epochs=10, rng=rng)
    p3_eff_upd = p3_new_upd
    p3_old_exp = 0
    if mode == "raw_text_replay":
        u_r, tk_r = train_pairs(net, ANCHOR_KEYS, ANCHOR_VALS, epochs=max(1, n_sleep // 10), rng=rng)
        p3_eff_upd += u_r; p3_ticks += tk_r; p3_old_exp += u_r
    elif mode in ("endogenous_cued_replay", "spontaneous_replay", "random_noise_replay"):
        for si in range(n_sleep):
            sr = net.run_sleep_step(mode=mode, cue_idx=si, shuffle_cue=cue_shuffle, delete_frac=cue_delete_frac, consolidate=True)
            p3_ticks += net.cfg.t_frame
            if sr["consolidated"]:
                p3_eff_upd += 1

    anc_p3 = eval_pairs(net, ANCHOR_KEYS, ANCHOR_VALS, seed)
    unew_p3 = eval_pairs(net, UPD_KEYS, UPD_NEW_VALS, seed)
    add_p3 = eval_pairs(net, ADDED_KEYS, ADDED_VALS, seed)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "mode": mode,
        "mature_freeze": mature_freeze,
        "cue_shuffle": cue_shuffle,
        "cue_delete_frac": cue_delete_frac,
        "seed": seed,
        "anc_p1": anc_p1,
        "uold_p1": uold_p1,
        "anc_p2": anc_p2,
        "uold_res_p2": uold_res_p2,
        "unew_p2": unew_p2,
        "anc_p3": anc_p3,
        "unew_p3": unew_p3,
        "add_p3": add_p3,
        "effective_updates": p1_upd + p2_eff_upd + p3_eff_upd,
        "old_text_exposure": p2_old_exp + p3_old_exp,
        "new_data_updates": p2_new_upd + p3_new_upd,
        "sleep_consolidations": int(net.sleep_consolidations),
        "total_ticks": p1_ticks + p2_ticks + p3_ticks,
        "wall_ms": wall_ms,
        "cue_stats": cue_stats,
        "detached_cue_audit": detached_audit,
    }


def agg(rows: list[dict[str, object]]) -> dict[str, float]:
    keys = ("anc_p1", "anc_p2", "anc_p3", "uold_res_p2", "unew_p2", "unew_p3", "add_p3",
            "effective_updates", "old_text_exposure", "sleep_consolidations", "total_ticks", "wall_ms")
    out = {k: float(np.mean([float(r[k]) for r in rows])) for k in keys}
    out["anc_p3_std"] = float(np.std([float(r["anc_p3"]) for r in rows]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="301,302,303,304,305")
    parser.add_argument("--out", default=str(OUT_DIR / "p04_sleep_results.json"))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    summaries: dict[str, dict[str, float]] = {}
    raw: dict[str, list[dict[str, object]]] = {}

    for mf in (False, True):
        tag_mf = "freeze" if mf else "nofreeze"
        for mode in MAIN_MODES:
            key = f"{mode}__{tag_mf}"
            rows = [run_trial(mode, mf, s, dev) for s in seeds]
            raw[key] = rows
            sm = agg(rows)
            summaries[key] = sm
            print(
                f"  {key:34s} | anc={sm['anc_p1']:.2f}->{sm['anc_p2']:.2f}->{sm['anc_p3']:.2f}±{sm['anc_p3_std']:.2f} "
                f"| ures={sm['uold_res_p2']:.2f} unew={sm['unew_p2']:.2f}->{sm['unew_p3']:.2f} add={sm['add_p3']:.2f} "
                f"| upd={sm['effective_updates']:.0f} cons={sm['sleep_consolidations']:.0f} {sm['wall_ms']:.0f}ms"
            )

    # Anti-cache cue audits on endogenous_cued_replay (nofreeze)
    audit_runs = {}
    for aname, shuf, delf in (
        ("cue_shuffle", True, 0.0),
        ("cue_delete_50", False, 0.5),
        ("cue_delete_100", False, 1.0),
    ):
        rows = [run_trial("endogenous_cued_replay", False, s, dev, cue_shuffle=shuf, cue_delete_frac=delf) for s in seeds]
        audit_runs[aname] = {"summary": agg(rows), "raw": rows}
        sm = audit_runs[aname]["summary"]
        print(f"  AUDIT {aname:20s} | anc={sm['anc_p1']:.2f}->{sm['anc_p2']:.2f}->{sm['anc_p3']:.2f} | cons={sm['sleep_consolidations']:.0f}")

    # Sample cue stats & detached probe from first endogenous run
    sample_cue_stats = raw["endogenous_cued_replay__nofreeze"][0]["cue_stats"]
    sample_detached = raw["endogenous_cued_replay__nofreeze"][0]["detached_cue_audit"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "P0-4",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "cue_stats_sample": sample_cue_stats,
        "detached_cue_audit_sample": sample_detached,
        "summaries": summaries,
        "audits": {k: v["summary"] for k, v in audit_runs.items()},
        "raw": raw,
        "raw_audits": {k: v["raw"] for k, v in audit_runs.items()},
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
