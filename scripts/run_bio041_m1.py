"""Bio 0.4.1 Stage M1: e-prop 5-group ablation + 6 causal ablations on GPU (BIO-0027)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio041 import Bio041Config, Provenance, SpikingSubstrate041

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.1" / "m1_results.json"
SEEDS = [301, 302, 303]
MODES = ["frozen_random", "readout_only", "self_only", "dfa_only", "hybrid"]


def make_net(seed: int, mode: str) -> SpikingSubstrate041:
    cfg = Bio041Config(
        seed=seed,
        device="cuda:0",
        ei_profile="balanced_80_20",
        brunel_calibrated=True,
        t_frame=12,
        g_inh=1.0,
        bg_drive=0.24,
        bg_noise_std=0.04,
        eta_readout=0.26,
        eta_hidden=0.06,
        eta_inh=0.015,
        temp_sm=1.6,
        w_max=4.0,
        gamma_pd=0.35,
    )
    net = SpikingSubstrate041(cfg)
    if mode == "frozen_random":
        net.syn_m_plastic.zero_()
    return net


def eval_pairs(
    net: SpikingSubstrate041,
    seqs: list[tuple[list[int], int]],
    tie_seed: int = 999,
) -> dict[str, float]:
    """Evaluate sequence->next-char strictly from discrete P_char_out spike counts."""
    rng = np.random.default_rng(tie_seed)
    hits = 0
    zeros = 0
    ties = 0
    total_spikes = 0.0
    ctx_rates: list[float] = []
    out_rates: list[float] = []
    with net.eval_context():
        for inp_ids, target_id in seqs:
            net.reset_dynamics(reset_wm=True)
            seal = None
            for tid in inp_ids:
                seal, _ = net.run_frame_char(tid, add_noise=False, reset_elig_on_start=False)
            assert seal is not None
            dec = net.codec.decode_from_output_spikes(seal.out_counts, tie_rng=rng)
            total_spikes += dec.total_spikes
            ctx_rates.append(float(seal.ctx_act.mean().item()))
            out_rates.append(float(seal.pred_rate.mean().item()))
            if dec.is_zero:
                zeros += 1
            elif dec.is_tie:
                ties += 1
            if (not dec.is_zero) and dec.token_id == target_id:
                hits += 1
    n = max(1, len(seqs))
    return {
        "acc": hits / n,
        "zero_spike_rate": zeros / n,
        "tie_rate": ties / n,
        "mean_out_spikes": total_spikes / n,
        "mean_ctx_rate": float(np.mean(ctx_rates)),
        "mean_out_rate": float(np.mean(out_rates)),
    }


def train_seqs(
    net: SpikingSubstrate041,
    seqs: list[tuple[list[int], int]],
    mode: str,
    epochs: int,
    seed: int,
    add_noise: bool = True,
) -> list[float]:
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    for _ in range(epochs):
        order = rng.permutation(len(seqs))
        ep_loss = 0.0
        for idx in order:
            inp_ids, target_id = seqs[int(idx)]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for tid in inp_ids:
                seal, _ = net.run_frame_char(tid, add_noise=add_noise, reset_elig_on_start=False)
            assert seal is not None
            stats = net.apply_eprop_update(seal, target_id, mode=mode, provenance=Provenance.REAL_ENV)
            ep_loss += stats["loss_ce"]
        losses.append(ep_loss / max(1, len(seqs)))
    return losses


def build_tasks(net: SpikingSubstrate041, seed: int) -> dict[str, object]:
    enc = lambda s: net.codec.encode_ids(s)
    single_char = [(enc("A"), enc("B")[0]), (enc("C"), enc("D")[0]), (enc("E"), enc("F")[0])]
    context_dep = [
        (enc("AB"), enc("C")[0]),
        (enc("AD"), enc("E")[0]),
        (enc("XB"), enc("Y")[0]),
        (enc("XD"), enc("Z")[0]),
    ]
    english_words = [
        (enc("cat"), enc("s")[0]),
        (enc("dog"), enc("s")[0]),
        (enc("box"), enc("e")[0]),
        (enc("cup"), enc("s")[0]),
    ]
    # Deterministic per-seed random 6-pair mapping + reversal
    rng = np.random.default_rng(seed + 555)
    src_pool = list("ghjklmnpqrst")
    dst_pool = list("abcdefuvwxy0")
    srcs = rng.choice(src_pool, size=6, replace=False).tolist()
    dsts = rng.choice(dst_pool, size=6, replace=False).tolist()
    rand_phase1 = [(enc(s), enc(d)[0]) for s, d in zip(srcs, dsts)]
    dsts_rev = dsts[1:] + dsts[:1]
    rand_phase2 = [(enc(s), enc(d)[0]) for s, d in zip(srcs, dsts_rev)]

    return {
        "single_char": single_char,
        "context_dep": context_dep,
        "english_words": english_words,
        "rand_phase1": rand_phase1,
        "rand_phase2": rand_phase2,
    }


def run_causal_ablations(
    net: SpikingSubstrate041,
    all_eval_seqs: list[tuple[list[int], int]],
    train_subset: list[tuple[list[int], int]],
    seed: int,
) -> dict[str, dict[str, float]]:
    """Run all 6 BIO-0027 causal ablations on the exact SAME trained snapshot."""
    results: dict[str, dict[str, float]] = {}
    results["intact"] = eval_pairs(net, all_eval_seqs)

    # 1. Silence output neurons (theta = 1e6) -> MUST emit 0% acc & 100% zero_spike_rate
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        results["1_silence_char_out"] = eval_pairs(net, all_eval_seqs)

    # 2. Cut P_ctx -> P_char_out main readout pathway
    with net.eval_context():
        mask = net.mask_src_ctx & net.mask_dst_out
        net.syn_w[mask] = 0.0
        results["2_cut_ctx_to_out"] = eval_pairs(net, all_eval_seqs)

    # 3. Shuffle P_ctx -> P_ctx recurrent connections
    with net.eval_context():
        mask_rec = net.mask_src_ctx & net.mask_dst_ctx
        idx = torch.nonzero(mask_rec, as_tuple=False).squeeze(-1)
        g = torch.Generator(device=net.device)
        g.manual_seed(seed + 909)
        perm = torch.randperm(len(idx), generator=g, device=net.device)
        net.syn_w[idx] = net.syn_w[idx[perm]]
        results["3_shuffle_ctx_rec"] = eval_pairs(net, all_eval_seqs)

    # 4. Freeze hidden plasticity and retrain fresh network (readout only)
    fresh = make_net(seed, mode="readout_only")
    train_seqs(fresh, train_subset, mode="readout_only", epochs=120, seed=seed + 77)
    results["4_freeze_hidden_retrain"] = eval_pairs(fresh, all_eval_seqs)

    # 5. Disable WM recurrent connections (P_wm -> P_wm and P_wm -> P_char_out)
    with net.eval_context():
        net.wm_rec_enabled = False
        mask_wm = net.mask_src_wm & (net.mask_dst_wm | net.mask_dst_out)
        net.syn_w[mask_wm] = 0.0
        results["5_disable_wm_rec"] = eval_pairs(net, all_eval_seqs)

    # 6. Growth disabled flag verification (bio041 keeps growth off during M1)
    with net.eval_context():
        net.growth_enabled = False
        results["6_disable_growth"] = eval_pairs(net, all_eval_seqs)

    return results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for M1"
    torch.cuda.set_device(0)
    t0 = time.perf_counter()

    raw_by_mode: dict[str, list[dict[str, object]]] = {m: [] for m in MODES}
    summary_by_mode: dict[str, dict[str, float]] = {}
    causal_runs: list[dict[str, dict[str, float]]] = []

    for mode in MODES:
        print(f"\n=== Mode: {mode} ===")
        for seed in SEEDS:
            net = make_net(seed, mode)
            tasks = build_tasks(net, seed)
            joint_train: list[tuple[list[int], int]] = (
                tasks["single_char"] + tasks["context_dep"] + tasks["english_words"]  # type: ignore[operator]
            )
            losses_joint = train_seqs(net, joint_train, mode=mode, epochs=120, seed=seed + 11, add_noise=True)
            r_single = eval_pairs(net, tasks["single_char"])  # type: ignore[arg-type]
            r_ctx = eval_pairs(net, tasks["context_dep"])  # type: ignore[arg-type]
            r_eng = eval_pairs(net, tasks["english_words"])  # type: ignore[arg-type]

            if mode == "hybrid":
                causal_runs.append(run_causal_ablations(net, joint_train, joint_train, seed=seed))

            # Random 6-pair + mapping reversal on a clean network of same mode
            net_r = make_net(seed + 1000, mode)
            train_seqs(net_r, tasks["rand_phase1"], mode=mode, epochs=100, seed=seed + 22, add_noise=True)  # type: ignore[arg-type]
            r_p1_before = eval_pairs(net_r, tasks["rand_phase1"])  # type: ignore[arg-type]
            train_seqs(net_r, tasks["rand_phase2"], mode=mode, epochs=100, seed=seed + 33, add_noise=True)  # type: ignore[arg-type]
            r_p2_after = eval_pairs(net_r, tasks["rand_phase2"])  # type: ignore[arg-type]
            r_p1_after = eval_pairs(net_r, tasks["rand_phase1"])  # type: ignore[arg-type]

            entry = {
                "seed": seed,
                "mode": mode,
                "loss_first": losses_joint[0],
                "loss_last": losses_joint[-1],
                "single_char": r_single,
                "context_dep": r_ctx,
                "english_words": r_eng,
                "rand6_p1_before": r_p1_before,
                "rand6_p2_after": r_p2_after,
                "rand6_p1_after": r_p1_after,
            }
            raw_by_mode[mode].append(entry)
            print(
                f"  seed={seed} | loss {losses_joint[0]:.3f}->{losses_joint[-1]:.3f} "
                f"| single={r_single['acc']:.2f} ctx={r_ctx['acc']:.2f} eng={r_eng['acc']:.2f} "
                f"| rand6={r_p1_before['acc']:.2f} rev={r_p2_after['acc']:.2f} old={r_p1_after['acc']:.2f} "
                f"| zero={r_single['zero_spike_rate']:.2f} tie={r_single['tie_rate']:.2f} "
                f"| r_ctx={r_ctx['mean_ctx_rate']:.3f}"
            )

        rows = raw_by_mode[mode]
        summary_by_mode[mode] = {
            "loss_first": float(np.mean([r["loss_first"] for r in rows])),
            "loss_last": float(np.mean([r["loss_last"] for r in rows])),
            "single_char_acc": float(np.mean([r["single_char"]["acc"] for r in rows])),  # type: ignore[index]
            "context_dep_acc": float(np.mean([r["context_dep"]["acc"] for r in rows])),  # type: ignore[index]
            "english_words_acc": float(np.mean([r["english_words"]["acc"] for r in rows])),  # type: ignore[index]
            "rand6_p1_acc": float(np.mean([r["rand6_p1_before"]["acc"] for r in rows])),  # type: ignore[index]
            "rand6_rev_acc": float(np.mean([r["rand6_p2_after"]["acc"] for r in rows])),  # type: ignore[index]
            "rand6_old_after_rev": float(np.mean([r["rand6_p1_after"]["acc"] for r in rows])),  # type: ignore[index]
            "zero_spike_rate": float(np.mean([r["context_dep"]["zero_spike_rate"] for r in rows])),  # type: ignore[index]
            "tie_rate": float(np.mean([r["context_dep"]["tie_rate"] for r in rows])),  # type: ignore[index]
            "mean_ctx_rate": float(np.mean([r["context_dep"]["mean_ctx_rate"] for r in rows])),  # type: ignore[index]
        }

    # Aggregate 6 causal ablations (hybrid snapshot)
    causal_summary: dict[str, dict[str, float]] = {}
    for k in causal_runs[0].keys():
        causal_summary[k] = {
            "acc": float(np.mean([cr[k]["acc"] for cr in causal_runs])),
            "zero_spike_rate": float(np.mean([cr[k]["zero_spike_rate"] for cr in causal_runs])),
            "tie_rate": float(np.mean([cr[k]["tie_rate"] for cr in causal_runs])),
            "mean_out_spikes": float(np.mean([cr[k]["mean_out_spikes"] for cr in causal_runs])),
        }
    print("\n=== 6 Causal Ablations (hybrid snapshot, 3-seed mean) ===")
    for k, v in causal_summary.items():
        print(f"  {k:26s} | acc={v['acc']:.3f} | zero={v['zero_spike_rate']:.3f} | tie={v['tie_rate']:.3f} | spikes={v['mean_out_spikes']:.2f}")

    peak_vram_mib = float(torch.cuda.max_memory_allocated(0) / (1024 * 1024))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "M1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "peak_vram_mib": peak_vram_mib,
        "elapsed_s": float(time.perf_counter() - t0),
        "summary_by_mode": summary_by_mode,
        "causal_ablation_summary": causal_summary,
        "causal_ablation_runs": causal_runs,
        "raw_by_mode": raw_by_mode,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s, peak VRAM {peak_vram_mib:.1f} MiB)")


if __name__ == "__main__":
    main()
