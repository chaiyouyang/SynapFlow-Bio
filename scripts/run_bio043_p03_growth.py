"""Bio 0.4.3 Stage P0-3: strict 5-group synaptic growth comparison (A/B/C/D/E, 5 paired seeds)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio043 import Provenance, SynapGenesis043Config, SynapGenesis043Substrate

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.3" / "p03_growth_results.json"
SEEDS = [301, 302, 303, 304, 305]
GROUPS = [
    "A_fixed_131072",
    "B_fixed_133760",
    "C_random_sprout",
    "D_supervised_sprout",
    "E_autonomous_sprout",
]


def build_tasks(net: SynapGenesis043Substrate, seed: int) -> dict[str, list[tuple[list[int], int]]]:
    enc = net.codec.encode_ids
    s12 = [(enc(a), enc(b)[0]) for a, b in [
        ("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"), ("i", "j"), ("k", "l"),
        ("m", "n"), ("o", "p"), ("q", "r"), ("s", "t"), ("u", "v"), ("w", "x"),
    ]]
    c6 = [
        (enc("AB"), enc("C")[0]), (enc("AD"), enc("E")[0]), (enc("XB"), enc("Y")[0]),
        (enc("XD"), enc("Z")[0]), (enc("GB"), enc("H")[0]), (enc("GD"), enc("J")[0]),
    ]
    sg = [
        (enc("mAB"), enc("C")[0]), (enc("rAD"), enc("E")[0]), (enc("qXB"), enc("Y")[0]),
        (enc("kXD"), enc("Z")[0]), (enc("pGB"), enc("H")[0]), (enc("tGD"), enc("J")[0]),
    ]
    e6 = [
        (enc("ca"), enc("t")[0]), (enc("do"), enc("g")[0]), (enc("cu"), enc("p")[0]),
        (enc("bo"), enc("x")[0]), (enc("ma"), enc("n")[0]), (enc("be"), enc("d")[0]),
    ]
    rng = np.random.default_rng(seed + 555)
    srcs = rng.choice(list("ghjklmnpqrstvwxz"), size=10, replace=False).tolist()
    dsts = rng.choice(list("abcdefuvwxy01234"), size=10, replace=False).tolist()
    r10 = [(enc(s), enc(d)[0]) for s, d in zip(srcs, dsts)]
    return {"joint": s12 + c6 + e6, "s12": s12, "c6": c6, "sg": sg, "e6": e6, "r10": r10}


def eval_seqs(net: SynapGenesis043Substrate, seqs: list[tuple[list[int], int]], tie_seed: int) -> float:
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


def run_group(group: str, seed: int, device: str = "cuda:0") -> dict[str, object]:
    n_init = 133_760 if group == "B_fixed_133760" else 131_072
    cfg = SynapGenesis043Config(
        seed=seed,
        device=device,
        pop_k=8,
        n_synapses_init=n_init,
        sprout_max_per_cycle=16,
        sprout_cap_syn=133_760,
        theta_sprout=0.015,
    )
    net = SynapGenesis043Substrate(cfg)
    tasks = build_tasks(net, seed)
    rng = np.random.default_rng(seed + 11)
    losses: list[float] = []
    for ep in range(55):
        ep_l = 0.0
        for idx in rng.permutation(len(tasks["joint"])):
            inp_ids, tgt = tasks["joint"][int(idx)]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for tid in inp_ids:
                seal = net.run_frame_char(tid, add_noise=True)
            assert seal is not None
            st = net.apply_synapgenesis_update(seal, tgt, mode="hybrid", provenance=Provenance.REAL_ENV)
            ep_l += st["loss_ce"]
            if ep % 8 == 0:
                if group == "C_random_sprout":
                    net.random_sprout_synapses(provenance=Provenance.REAL_ENV)
                elif group == "D_supervised_sprout":
                    net.supervised_sprout_synapses(seal, tgt, provenance=Provenance.REAL_ENV)
                elif group == "E_autonomous_sprout":
                    # Strictly ZERO target_token_id argument!
                    net.autonomous_sprout_synapses(seal, provenance=Provenance.REAL_ENV)
        losses.append(ep_l / len(tasks["joint"]))

    joint_acc = eval_seqs(net, tasks["joint"], seed + 1)
    s12_acc = eval_seqs(net, tasks["s12"], seed + 2)
    c6_acc = eval_seqs(net, tasks["c6"], seed + 3)
    sg_acc = eval_seqs(net, tasks["sg"], seed + 4)
    e6_acc = eval_seqs(net, tasks["e6"], seed + 5)

    # Independent 10-pair mapping check on same group config
    net_r = SynapGenesis043Substrate(SynapGenesis043Config(seed=seed + 1000, device=device, pop_k=8, n_synapses_init=n_init, sprout_cap_syn=133_760, theta_sprout=0.015))
    rng_r = np.random.default_rng(seed + 22)
    for ep in range(45):
        for idx in rng_r.permutation(len(tasks["r10"])):
            inp_ids, tgt = tasks["r10"][int(idx)]
            net_r.reset_dynamics(reset_wm=True)
            seal = None
            for tid in inp_ids:
                seal = net_r.run_frame_char(tid, add_noise=True)
            assert seal is not None
            net_r.apply_synapgenesis_update(seal, tgt, mode="hybrid", provenance=Provenance.REAL_ENV)
            if ep % 8 == 0:
                if group == "C_random_sprout":
                    net_r.random_sprout_synapses(provenance=Provenance.REAL_ENV)
                elif group == "D_supervised_sprout":
                    net_r.supervised_sprout_synapses(seal, tgt, provenance=Provenance.REAL_ENV)
                elif group == "E_autonomous_sprout":
                    net_r.autonomous_sprout_synapses(seal, provenance=Provenance.REAL_ENV)
    r10_acc = eval_seqs(net_r, tasks["r10"], seed + 6)

    return {
        "group": group,
        "seed": seed,
        "n_syn_init": n_init,
        "n_syn_final": net.n_syn,
        "sprouted": net.sprouted_count,
        "growth_events": net.growth_events,
        "loss_last": losses[-1],
        "joint_acc": joint_acc,
        "s12_acc": s12_acc,
        "c6_acc": c6_acc,
        "struct_gen_acc": sg_acc,
        "e6_acc": e6_acc,
        "r10_acc": r10_acc,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    dev_idx = int(args.device.split(":")[1]) if ":" in args.device else 0
    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.set_device(dev_idx)
    t0 = time.perf_counter()

    raw: dict[str, list[dict[str, object]]] = {}
    summaries: dict[str, dict[str, float]] = {}
    for g in GROUPS:
        print(f"\n=== P0-3 Group: {g} ({args.device}) ===")
        rows = []
        for s in SEEDS:
            r = run_group(g, s, device=args.device)
            rows.append(r)
            print(
                f"  seed={s} | syn={r['n_syn_init']}->{r['n_syn_final']}(+{r['sprouted']}) "
                f"| loss={r['loss_last']:.2f} | joint={r['joint_acc']:.3f} s12={r['s12_acc']:.2f} "
                f"c6={r['c6_acc']:.2f} sg={r['struct_gen_acc']:.2f} e6={r['e6_acc']:.2f} r10={r['r10_acc']:.2f}"
            )
        raw[g] = rows
        summaries[g] = {
            k: float(np.mean([float(r[k]) for r in rows]))  # type: ignore[arg-type]
            for k in ("n_syn_final", "sprouted", "loss_last", "joint_acc", "s12_acc", "c6_acc", "struct_gen_acc", "e6_acc", "r10_acc")
        }
        summaries[g]["joint_std"] = float(np.std([float(r["joint_acc"]) for r in rows]))  # type: ignore[arg-type]
        summaries[g]["r10_std"] = float(np.std([float(r["r10_acc"]) for r in rows]))  # type: ignore[arg-type]

    b_joint = summaries["B_fixed_133760"]["joint_acc"]
    for g in GROUPS:
        summaries[g]["delta_vs_B_joint"] = summaries[g]["joint_acc"] - b_joint

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-3",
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
