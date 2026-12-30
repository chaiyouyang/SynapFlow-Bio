"""Bio 0.4.3 Stage P0-5/P0-6: single persistent network continual learning vs independent control (10 paired seeds)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio043 import (
    Provenance,
    SynapGenesis043Config,
    SynapGenesis043Substrate,
    compute_repr_metrics,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.3"

STAGES = [
    ("L1", ["ab"], [("a", "b")], 70, 8),
    ("L2", ["abc"], [("a", "bc")], 85, 8),
    ("L3", ["cat"], [("c", "at")], 85, 8),
    ("L4", ["cats"], [("c", "ats")], 100, 10),
    ("L5", ["a cat"], [("a", " cat")], 150, 12),
    ("L6", ["a cat is red."], [("a cat", " is red.")], 320, 18),
    (
        "L7",
        ["a cat is red.", "a dog is blue.", "a bird is green.", "a fish is gray."],
        [("a cat", " is red."), ("a dog", " is blue."), ("a bird", " is green."), ("a fish", " is gray.")],
        380,
        18,
    ),
]
SHARED_PREFIX_VALID_NEXT = {"c", "d", "b", "f"}


def prefix_len(pred: str, tgt: str) -> int:
    k = 0
    for a, b in zip(pred, tgt):
        if a == b:
            k += 1
        else:
            break
    return k


def train_stage(net: SynapGenesis043Substrate, sents: list[str], epochs: int, seed: int, replay_sents: list[str] | None = None) -> float:
    rng = np.random.default_rng(seed)
    pool = list(sents) + (list(replay_sents) if replay_sents else [])
    last_l = 0.0
    for _ in range(epochs):
        ep_l = 0.0
        ns = 0
        for idx in rng.permutation(len(pool)):
            ids = net.codec.encode_ids(pool[int(idx)], add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=True)
                st = net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)
                ep_l += st["loss_ce"]
                ns += 1
        last_l = ep_l / max(1, ns)
    return last_l


def eval_stage(net: SynapGenesis043Substrate, eval_pairs: list[tuple[str, str]], max_len: int, tie_seed: int, check_shared_pfx: bool = False) -> dict[str, object]:
    rng = np.random.default_rng(tie_seed)
    samples = []
    for prompt, expected in eval_pairs:
        g = net.generate_from_spikes(prompt, max_len=max_len, add_noise=False, tie_rng=rng)
        samples.append({
            "prompt": prompt,
            "expected": expected,
            "text": g["text"],
            "stop": g["stop_reason"],
            "exact": g["text"] == expected,
            "pfx": prefix_len(str(g["text"]), expected),
            "target_len": len(expected),
            "tie_steps": g["tie_steps"],
            "total_steps": g["total_gen_steps"],
        })

    # Shared-prefix multi-valid check ("a " -> any of {'c', 'd', 'b', 'f'})
    shared_ok = None
    if check_shared_pfx:
        with net.eval_context():
            net.reset_dynamics(reset_wm=True)
            seal = None
            for tid in net.codec.encode_ids("a "):
                seal = net.run_frame_char(tid, add_noise=False, tie_rng=rng)
            assert seal is not None
            tok = net.codec.tokens[seal.decode.token_id] if not seal.decode.is_zero else ""
            shared_ok = tok in SHARED_PREFIX_VALID_NEXT

    # Repr metrics for multi-entity stage
    repr_m = None
    if len(eval_pairs) >= 2:
        vecs = []
        ents = [p.split()[-1] for p, _ in eval_pairs]
        with net.eval_context():
            for prompt, _ in eval_pairs:
                net.reset_dynamics(reset_wm=True)
                seal = None
                for tid in net.codec.encode_ids(prompt):
                    seal = net.run_frame_char(tid, add_noise=False)
                assert seal is not None
                vecs.append(seal.ctx_act.cpu().numpy())
        repr_m = compute_repr_metrics(np.stack(vecs), labels=ents)

    sil_ok = 0
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        for prompt, _ in eval_pairs:
            gs = net.generate_from_spikes(prompt, max_len=max_len, add_noise=False)
            if gs["text"] == "" and gs["stop_reason"] == "silent":
                sil_ok += 1

    return {
        "exact_rate": float(np.mean([r["exact"] for r in samples])),
        "mean_pfx": float(np.mean([r["pfx"] for r in samples])),
        "target_len": float(np.mean([r["target_len"] for r in samples])),
        "eos_ok_rate": float(np.mean([r["exact"] and r["stop"] == "eos" for r in samples])),
        "tie_rate": sum(int(r["tie_steps"]) for r in samples) / max(1, sum(int(r["total_steps"]) for r in samples)),
        "shared_prefix_valid_ok": shared_ok,
        "repr": repr_m,
        "ci_silence_ok": sil_ok / len(eval_pairs),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="301,302,303,304,305")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--decorr", action="store_true")
    parser.add_argument("--sparse-comp", action="store_true")
    parser.add_argument("--fast-slow", action="store_true")
    parser.add_argument("--out", type=str, default="p05_part.json")
    args = parser.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    dev_idx = int(args.device.split(":")[1]) if ":" in args.device else 0
    torch.cuda.set_device(dev_idx)
    t0 = time.perf_counter()

    def make_cfg(s: int) -> SynapGenesis043Config:
        return SynapGenesis043Config(
            seed=s,
            device=args.device,
            pop_k=8,
            t_frame=14,
            eta_readout=0.30,
            eta_hidden=0.06,
            bg_noise_std=0.015,
            use_out_homeo=True,
            use_ctx_decorr=args.decorr,
            use_ctx_sparse_comp=args.sparse_comp,
            use_ctx_fast_slow=args.fast_slow,
        )

    continual_runs: list[dict[str, object]] = []
    independent_runs: list[dict[str, object]] = []

    for seed in seeds:
        print(f"\n=== P0-5/6 seed={seed} ({args.device}) ===")
        # Track 1: SINGLE persistent network across ALL 7 stages (BIO-D18 #6)
        net_c = SynapGenesis043Substrate(make_cfg(seed))
        c_stages: dict[str, object] = {}
        seen_replay: list[str] = []
        for idx_s, (lid, sents, ev_p, ep, ml) in enumerate(STAGES):
            loss_last = train_stage(net_c, sents, epochs=ep, seed=seed + idx_s * 13, replay_sents=(seen_replay[-2:] if lid == "L7" else None))
            res = eval_stage(net_c, ev_p, max_len=ml, tie_seed=seed + 500 + idx_s, check_shared_pfx=(lid == "L7"))
            res["loss_last"] = loss_last
            c_stages[lid] = res
            seen_replay.extend(sents)
            s0 = res["samples"][0]  # type: ignore[index]
            print(f"  [CONT {lid}] exact={res['exact_rate']:.2f} pfx={res['mean_pfx']:.1f}/{res['target_len']:.1f} tie={res['tie_rate']:.2f} ex={s0['text']!r}({s0['stop']})")

        # Final recall of L1-L6 after finishing L7 on the SAME network
        final_l6 = eval_stage(net_c, [("a cat", " is red.")], max_len=18, tie_seed=seed + 999)
        continual_runs.append({"seed": seed, "stages": c_stages, "l6_after_l7": final_l6})

        # Track 2: Independent fresh network control for L6 & L7 on exact same seed
        ind_stages: dict[str, object] = {}
        for lid, sents, ev_p, ep, ml in STAGES[-2:]:
            net_i = SynapGenesis043Substrate(make_cfg(seed + (6000 if lid == "L6" else 7000)))
            loss_last = train_stage(net_i, sents, epochs=ep, seed=seed + 99)
            res = eval_stage(net_i, ev_p, max_len=ml, tie_seed=seed + 888, check_shared_pfx=(lid == "L7"))
            res["loss_last"] = loss_last
            ind_stages[lid] = res
            s0 = res["samples"][0]  # type: ignore[index]
            print(f"  [INDP {lid}] exact={res['exact_rate']:.2f} pfx={res['mean_pfx']:.1f}/{res['target_len']:.1f} tie={res['tie_rate']:.2f} ex={s0['text']!r}({s0['stop']})")
        independent_runs.append({"seed": seed, "stages": ind_stages})

    out_path = OUT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": torch.cuda.get_device_name(dev_idx),
        "flags": {"decorr": args.decorr, "sparse_comp": args.sparse_comp, "fast_slow": args.fast_slow},
        "seeds": seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "continual_runs": continual_runs,
        "independent_runs": independent_runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
