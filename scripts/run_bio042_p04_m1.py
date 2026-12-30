"""Bio 0.4.2 Stage P0-4: redefined M1 verification (balanced targets, splits, baselines, real growth ablation)."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio042 import Provenance, SynapGenesisConfig, SynapGenesisSubstrate

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.2" / "p04_m1_results.json"
SEEDS = [301, 302, 303, 304, 305]
MODES = ["frozen_random", "readout_only", "self_only", "dfa_only", "hybrid_no_growth", "hybrid_growth"]


def make_net(seed: int, mode: str, pop_k: int, use_wta: bool, use_homeo: bool) -> SynapGenesisSubstrate:
    cfg = SynapGenesisConfig(
        seed=seed,
        device="cuda:0",
        pop_k=pop_k,
        expand_out_diag=False,
        t_frame=12,
        tau_min=2.0,
        tau_max=32.0,
        g_inh=1.0,
        bg_drive=0.24,
        bg_noise_std=0.04,
        eta_readout=0.24,
        eta_hidden=0.045,
        eta_inh=0.012,
        temp_sm=2.0,
        use_out_wta=use_wta,
        w_out_wta=0.28,
        use_out_homeo=use_homeo,
        eta_out_homeo=0.015,
        center_out_bias=use_homeo,
        growth_enabled=(mode == "hybrid_growth"),
        sprout_max_per_cycle=16,
    )
    net = SynapGenesisSubstrate(cfg)
    if mode == "frozen_random":
        net.syn_m_plastic.zero_()
    return net


def eval_seqs(net: SynapGenesisSubstrate, seqs: list[tuple[list[int], int]], add_noise: bool, tie_seed: int) -> dict[str, float]:
    rng = np.random.default_rng(tie_seed)
    hits = zeros = ties = 0
    spikes = 0.0
    with net.eval_context():
        for inp_ids, tgt in seqs:
            net.reset_dynamics(reset_wm=True)
            seal = None
            for tid in inp_ids:
                seal = net.run_frame_char(tid, add_noise=add_noise, tie_mode="ttfs_tie", tie_rng=rng)
            assert seal is not None
            spikes += seal.decode.total_spikes
            if seal.decode.is_zero:
                zeros += 1
            elif seal.decode.is_tie:
                ties += 1
            if (not seal.decode.is_zero) and seal.decode.token_id == tgt:
                hits += 1
    n = max(1, len(seqs))
    return {"acc": hits / n, "zero_spike_rate": zeros / n, "tie_rate": ties / n, "mean_out_spikes": spikes / n}


def train_seqs(net: SynapGenesisSubstrate, seqs: list[tuple[list[int], int]], mode: str, epochs: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    base_mode = "hybrid" if mode.startswith("hybrid") else mode
    losses: list[float] = []
    for ep in range(epochs):
        ep_l = 0.0
        for idx in rng.permutation(len(seqs)):
            inp_ids, tgt = seqs[int(idx)]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for tid in inp_ids:
                seal = net.run_frame_char(tid, add_noise=True, tie_mode="ttfs_tie")
            assert seal is not None
            st = net.apply_synapgenesis_update(seal, tgt, mode=base_mode, provenance=Provenance.REAL_ENV)
            ep_l += st["loss_ce"]
            if mode == "hybrid_growth" and ep % 8 == 0:
                net.maybe_sprout_synapses(seal, tgt, provenance=Provenance.REAL_ENV)
        losses.append(ep_l / max(1, len(seqs)))
    return losses


def build_tasks(net: SynapGenesisSubstrate, seed: int) -> dict[str, list[tuple[list[int], int]]]:
    enc = net.codec.encode_ids
    single_bal_12 = [(enc(a), enc(b)[0]) for a, b in [
        ("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"),
        ("i", "j"), ("k", "l"), ("m", "n"), ("o", "p"),
        ("q", "r"), ("s", "t"), ("u", "v"), ("w", "x"),
    ]]
    context_dep_6 = [
        (enc("AB"), enc("C")[0]), (enc("AD"), enc("E")[0]),
        (enc("XB"), enc("Y")[0]), (enc("XD"), enc("Z")[0]),
        (enc("GB"), enc("H")[0]), (enc("GD"), enc("J")[0]),
    ]
    struct_gen_ctx = [
        (enc("mAB"), enc("C")[0]), (enc("rAD"), enc("E")[0]),
        (enc("qXB"), enc("Y")[0]), (enc("kXD"), enc("Z")[0]),
        (enc("pGB"), enc("H")[0]), (enc("tGD"), enc("J")[0]),
    ]
    english_bal_6 = [
        (enc("ca"), enc("t")[0]), (enc("do"), enc("g")[0]),
        (enc("cu"), enc("p")[0]), (enc("bo"), enc("x")[0]),
        (enc("ma"), enc("n")[0]), (enc("be"), enc("d")[0]),
    ]
    rng = np.random.default_rng(seed + 555)
    srcs = rng.choice(list("ghjklmnpqrstvwxz"), size=10, replace=False).tolist()
    dsts = rng.choice(list("abcdefuvwxy01234"), size=10, replace=False).tolist()
    rand10_p1 = [(enc(s), enc(d)[0]) for s, d in zip(srcs, dsts)]
    dsts_rev = dsts[1:] + dsts[:1]
    rand10_p2 = [(enc(s), enc(d)[0]) for s, d in zip(srcs, dsts_rev)]
    return {
        "single_bal_12": single_bal_12,
        "context_dep_6": context_dep_6,
        "struct_gen_ctx": struct_gen_ctx,
        "english_bal_6": english_bal_6,
        "rand10_p1": rand10_p1,
        "rand10_p2": rand10_p2,
    }


def majority_baseline(seqs: list[tuple[list[int], int]]) -> float:
    cnt = Counter(y for _, y in seqs)
    return cnt.most_common(1)[0][1] / max(1, len(seqs))


def run_causal_ablations(
    net: SynapGenesisSubstrate,
    eval_set: list[tuple[list[int], int]],
    train_set: list[tuple[list[int], int]],
    seed: int,
    pop_k: int,
    use_wta: bool,
    use_homeo: bool,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    out["intact_growth"] = eval_seqs(net, eval_set, add_noise=False, tie_seed=seed + 1)

    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        out["1_silence_char_out"] = eval_seqs(net, eval_set, add_noise=False, tie_seed=seed + 2)

    with net.eval_context():
        net.syn_w[net.mask_src_ctx & net.mask_dst_out] = 0.0
        out["2_cut_ctx_to_out"] = eval_seqs(net, eval_set, add_noise=False, tie_seed=seed + 3)

    with net.eval_context():
        idx = torch.nonzero(net.mask_src_ctx & net.mask_dst_ctx, as_tuple=False).squeeze(-1)
        g = torch.Generator(device=net.device)
        g.manual_seed(seed + 909)
        net.syn_w[idx] = net.syn_w[idx[torch.randperm(len(idx), generator=g, device=net.device)]]
        out["3_shuffle_ctx_rec"] = eval_seqs(net, eval_set, add_noise=False, tie_seed=seed + 4)

    fresh_ro = make_net(seed, "readout_only", pop_k, use_wta, use_homeo)
    train_seqs(fresh_ro, train_set, "readout_only", epochs=55, seed=seed + 77)
    out["4_freeze_hidden_retrain"] = eval_seqs(fresh_ro, eval_set, add_noise=False, tie_seed=seed + 5)

    with net.eval_context():
        net.wm_rec_enabled = False
        net.syn_w[net.mask_src_wm & (net.mask_dst_wm | net.mask_dst_out)] = 0.0
        out["5_disable_wm_rec"] = eval_seqs(net, eval_set, add_noise=False, tie_seed=seed + 6)

    # Real growth causal ablation: fresh matched seed with growth_enabled=False
    fresh_ng = make_net(seed, "hybrid_no_growth", pop_k, use_wta, use_homeo)
    train_seqs(fresh_ng, train_set, "hybrid_no_growth", epochs=55, seed=seed + 11)
    out["6_no_growth_matched"] = eval_seqs(fresh_ng, eval_set, add_noise=False, tie_seed=seed + 7)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop-k", type=int, default=4)
    parser.add_argument("--use-wta", action="store_true")
    parser.add_argument("--use-homeo", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.set_device(0)
    t0 = time.perf_counter()

    # Record simple honest baselines once
    tmp = make_net(301, "frozen_random", args.pop_k, args.use_wta, args.use_homeo)
    tmp_t = build_tasks(tmp, 301)
    baselines = {
        "random_uniform_101": 1.0 / tmp.vocab_size,
        "majority_single_bal_12": majority_baseline(tmp_t["single_bal_12"]),
        "majority_context_dep_6": majority_baseline(tmp_t["context_dep_6"]),
        "majority_english_bal_6": majority_baseline(tmp_t["english_bal_6"]),
        "majority_rand10": majority_baseline(tmp_t["rand10_p1"]),
    }

    raw: dict[str, list[dict[str, object]]] = {m: [] for m in MODES}
    summary: dict[str, dict[str, float]] = {}
    causal_runs: list[dict[str, dict[str, float]]] = []

    for mode in MODES:
        print(f"\n=== P0-4 Mode: {mode} (k={args.pop_k}, wta={args.use_wta}, homeo={args.use_homeo}) ===")
        for seed in SEEDS:
            net = make_net(seed, mode, args.pop_k, args.use_wta, args.use_homeo)
            tasks = build_tasks(net, seed)
            joint_tr = tasks["single_bal_12"] + tasks["context_dep_6"] + tasks["english_bal_6"]
            losses = train_seqs(net, joint_tr, mode=mode, epochs=55, seed=seed + 11)
            r_s = eval_seqs(net, tasks["single_bal_12"], add_noise=False, tie_seed=seed + 1)
            r_c = eval_seqs(net, tasks["context_dep_6"], add_noise=False, tie_seed=seed + 2)
            r_c_val = eval_seqs(net, tasks["context_dep_6"], add_noise=True, tie_seed=seed + 3)
            r_c_gen = eval_seqs(net, tasks["struct_gen_ctx"], add_noise=False, tie_seed=seed + 4)
            r_e = eval_seqs(net, tasks["english_bal_6"], add_noise=False, tie_seed=seed + 5)

            if mode == "hybrid_growth":
                causal_runs.append(
                    run_causal_ablations(net, joint_tr, joint_tr, seed, args.pop_k, args.use_wta, args.use_homeo)
                )

            # Separate mapping learn -> reversal -> old retention
            net_r = make_net(seed + 1000, mode, args.pop_k, args.use_wta, args.use_homeo)
            train_seqs(net_r, tasks["rand10_p1"], mode=mode, epochs=45, seed=seed + 22)
            rp1 = eval_seqs(net_r, tasks["rand10_p1"], add_noise=False, tie_seed=seed + 6)
            train_seqs(net_r, tasks["rand10_p2"], mode=mode, epochs=45, seed=seed + 33)
            rp2 = eval_seqs(net_r, tasks["rand10_p2"], add_noise=False, tie_seed=seed + 7)
            rold = eval_seqs(net_r, tasks["rand10_p1"], add_noise=False, tie_seed=seed + 8)

            row = {
                "seed": seed,
                "loss_first": losses[0],
                "loss_last": losses[-1],
                "sprouted_syn": net.sprouted_count,
                "single_bal_12": r_s["acc"],
                "context_dep_6": r_c["acc"],
                "context_val_noise": r_c_val["acc"],
                "struct_gen_ctx": r_c_gen["acc"],
                "english_bal_6": r_e["acc"],
                "tie_rate": r_s["tie_rate"],
                "rand10_p1": rp1["acc"],
                "rand10_rev": rp2["acc"],
                "rand10_old_ret": rold["acc"],
            }
            raw[mode].append(row)
            print(
                f"  seed={seed} | l={losses[0]:.2f}->{losses[-1]:.2f} | spr={net.sprouted_count:3d} "
                f"| s12={r_s['acc']:.2f} c6={r_c['acc']:.2f}(val={r_c_val['acc']:.2f},gen={r_c_gen['acc']:.2f}) "
                f"e6={r_e['acc']:.2f} | r10={rp1['acc']:.2f}/rev={rp2['acc']:.2f}/old={rold['acc']:.2f} | tie={r_s['tie_rate']:.2f}"
            )
        rows = raw[mode]
        summary[mode] = {
            k: float(np.mean([float(r[k]) for r in rows]))  # type: ignore[arg-type]
            for k in (
                "loss_first", "loss_last", "sprouted_syn", "single_bal_12",
                "context_dep_6", "context_val_noise", "struct_gen_ctx",
                "english_bal_6", "tie_rate", "rand10_p1", "rand10_rev", "rand10_old_ret",
            )
        }

    causal_summary = {
        k: {m: float(np.mean([cr[k][m] for cr in causal_runs])) for m in ("acc", "zero_spike_rate", "tie_rate", "mean_out_spikes")}
        for k in causal_runs[0].keys()
    }
    print("\n=== P0-4 6 Causal Ablations (hybrid_growth snapshot, 5-seed mean) ===")
    for k, v in causal_summary.items():
        print(f"  {k:26s} | acc={v['acc']:.3f} | zero={v['zero_spike_rate']:.3f} | tie={v['tie_rate']:.3f} | spikes={v['mean_out_spikes']:.2f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-4",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "config": {"pop_k": args.pop_k, "use_wta": args.use_wta, "use_homeo": args.use_homeo},
        "seeds": SEEDS,
        "baselines": baselines,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(0) / (1024 * 1024)),
        "summary": summary,
        "causal_ablation_summary": causal_summary,
        "raw": raw,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
