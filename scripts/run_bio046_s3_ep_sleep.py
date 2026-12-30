"""Bio 0.4.6 Stage 3 (dev [201..205]): P_ep silence repair natural-propagation ladder + hard validity gate + gated 5-way sleep."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio046 import Provenance, SynapGenesis046Config, SynapGenesis046Substrate, evaluate_ep_separability

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.6"

# Disjoint facts for sleep retention test
SET_A_ANCHOR = [("bax ", "red"), ("miv ", "blue"), ("tor ", "yellow"), ("kel ", "pink"), ("zan ", "green")]
SET_B_CORR = [("bax ", "white"), ("miv ", "gold"), ("tor ", "cyan"), ("kel ", "brown"), ("zan ", "lime")]
SET_C_ADD = [("fop ", "orange"), ("gub ", "violet"), ("hin ", "silver"), ("jop ", "amber"), ("lum ", "coral")]


def eval_ep_ladder_arm(arm_name: str, seed: int, device: str, t_frame: int, settle_frames: int, ep_extra_bg: float, ep_direct_synapses: int) -> dict[str, object]:
    cfg = SynapGenesis046Config(
        seed=seed, device=device, t_frame=t_frame, bg_drive=0.0,
        use_pre_centered_elig=True, wm_policy_mode="no_wm",
        ep_settle_frames=settle_frames, ep_extra_bg=ep_extra_bg,
        ep_direct_synapses=ep_direct_synapses,
        ep_encode_mode="centered_topk",
    )
    net = SynapGenesis046Substrate(cfg)
    # Warm up ep_bar mildly on background stream of facts (realistic awake baseline)
    for ep in range(4):
        for pfx, sfx in SET_A_ANCHOR:
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos, tid in enumerate(ids):
                net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=True, explore=False, sample_idx=ep, step_idx=pos)

    cues_raw, cues_ctr, cues_cmp = [], [], []
    labels = []
    first_ticks, latencies, active_cnts = [], [], []
    # 10 items x 2 repeats across distinct prefixes to test char-ID caching vs context coding!
    items = SET_A_ANCHOR + SET_C_ADD
    for rep in range(2):
        ctx_wrap = "the " if rep == 0 else "one "
        for li, (pfx, sfx) in enumerate(items):
            ids = net.codec.encode_ids(ctx_wrap + pfx + sfx)
            net.reset_dynamics(reset_wm=True)
            seal = None
            for pos, tid in enumerate(ids):
                seal = net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=rep * 20 + li, step_idx=pos)
            assert seal is not None
            if math.isfinite(seal.ep_first_spike_tick):
                first_ticks.append(seal.ep_first_spike_tick)
            if math.isfinite(seal.ep_path_latency):
                latencies.append(seal.ep_path_latency)
            active_cnts.append(seal.ep_active_count)
            r_raw, _ = net.record_ep_cue(seal.ep_act, encode_mode="raw_topk")
            r_ctr, _ = net.record_ep_cue(seal.ep_act, encode_mode="centered_topk")
            r_cmp, _ = net.record_ep_cue(seal.ep_act, encode_mode="local_comp_sparse")
            cues_raw.append(r_raw)
            cues_ctr.append(r_ctr)
            cues_cmp.append(r_cmp)
            labels.append(li)

    # Anti-char-ID-cache audit: same ending char 'e' across two distinct words ('orange' vs 'purple')
    def _same_last_char_cos() -> float:
        with net.eval_context():
            vecs = []
            for idx, txt in enumerate(("the bax is red", "the miv is red", "the bax is blue", "the miv is blue")):
                ids = net.codec.encode_ids(txt)
                net.reset_dynamics(reset_wm=True)
                seal = None
                for pos, tid in enumerate(ids):
                    seal = net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, sample_idx=500 + idx, step_idx=pos)
                assert seal is not None
                vecs.append(seal.ep_act.detach().cpu().numpy())
        # If pure last-char cache, cos('bax is red', 'miv is red') ≈ 1.0
        a, b = vecs[0], vecs[1]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            return -1.0  # silent
        return float(np.dot(a, b) / (na * nb))

    sep_raw = evaluate_ep_separability(cues_raw, labels, n_ep_pop=net.cfg.n_ep_pop)
    sep_ctr = evaluate_ep_separability(cues_ctr, labels, n_ep_pop=net.cfg.n_ep_pop)
    sep_cmp = evaluate_ep_separability(cues_cmp, labels, n_ep_pop=net.cfg.n_ep_pop)
    return {
        "arm": arm_name, "seed": seed,
        "mean_first_spike_tick": float(np.mean(first_ticks)) if first_ticks else None,
        "mean_path_latency": float(np.mean(latencies)) if latencies else None,
        "mean_ep_active_neurons": float(np.mean(active_cnts)),
        "ep_silent_rejects": int(net.ep_silent_rejects),
        "same_last_char_diff_ctx_cos": _same_last_char_cos(),
        "raw_topk": sep_raw,
        "centered_topk": sep_ctr,
        "local_comp_sparse": sep_cmp,
    }


def _train_fact_set(net: SynapGenesis046Substrate, items: list[tuple[str, str]], epochs: int, seed: int, record_cues: bool = False, sleep_mode: str = "no_replay", replay_items: list[tuple[str, str]] | None = None) -> None:
    rng = np.random.default_rng(seed + 77)
    for ep in range(epochs):
        for idx in rng.permutation(len(items)):
            pfx, sfx = items[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            last_seal = None
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_policy_mode="no_wm", add_noise=True, explore=False, sample_idx=ep * 10 + int(idx), step_idx=pos)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, update_wm_gate=False)
                last_seal = seal
            if record_cues and last_seal is not None and ep == epochs - 1:
                net.record_ep_cue(last_seal.ep_act, encode_mode="centered_topk")
        # Interleaved micro-sleep after each epoch
        if sleep_mode == "raw_text_replay" and replay_items:
            p2, s2 = replay_items[ep % len(replay_items)]
            ids2 = net.codec.encode_ids(p2 + s2, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids2) - 1):
                seal = net.step_frame_with_wm(ids2[pos], wm_policy_mode="no_wm", add_noise=True, explore=False, sample_idx=900 + ep, step_idx=pos)
                net.apply_synapgenesis_update(seal, ids2[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, update_wm_gate=False)
        elif sleep_mode in ("endogenous_interleaved", "spontaneous_interleaved", "random_noise_interleaved"):
            m = {"endogenous_interleaved": "endogenous_cued", "spontaneous_interleaved": "spontaneous", "random_noise_interleaved": "random_noise"}[sleep_mode]
            net.run_sleep_step(m, consolidate=True, sample_idx=800 + ep)


def _eval_first_char_acc(net: SynapGenesis046Substrate, items: list[tuple[str, str]]) -> float:
    hits = 0
    with net.eval_context():
        for i, (pfx, sfx) in enumerate(items):
            ids = net.codec.encode_ids(pfx)
            tgt = net.codec.encode_ids(sfx)[0]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for pos, tid in enumerate(ids):
                seal = net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=i, step_idx=pos)
            assert seal is not None
            hits += int((not seal.decode.is_zero) and seal.decode.token_id == tgt)
    return float(hits / len(items))


def run_gated_sleep_seed(seed: int, device: str, t_frame: int, settle_frames: int, ep_extra_bg: float, ep_direct_synapses: int, sleep_mode: str) -> dict[str, object]:
    cfg = SynapGenesis046Config(
        seed=seed, device=device, t_frame=t_frame, bg_drive=0.0,
        use_pre_centered_elig=True, wm_policy_mode="no_wm",
        ep_settle_frames=settle_frames, ep_extra_bg=ep_extra_bg,
        ep_direct_synapses=ep_direct_synapses, ep_encode_mode="centered_topk",
    )
    net = SynapGenesis046Substrate(cfg)
    _train_fact_set(net, SET_A_ANCHOR, epochs=30, seed=seed, record_cues=True, sleep_mode="no_replay")
    anc_p1 = _eval_first_char_acc(net, SET_A_ANCHOR)
    _train_fact_set(net, SET_B_CORR, epochs=25, seed=seed + 100, sleep_mode=sleep_mode, replay_items=SET_A_ANCHOR)
    anc_p2 = _eval_first_char_acc(net, SET_A_ANCHOR)
    new_p2 = _eval_first_char_acc(net, SET_B_CORR)
    _train_fact_set(net, SET_C_ADD, epochs=25, seed=seed + 200, sleep_mode=sleep_mode, replay_items=SET_A_ANCHOR)
    anc_p3 = _eval_first_char_acc(net, SET_A_ANCHOR)
    add_p3 = _eval_first_char_acc(net, SET_C_ADD)
    return {
        "seed": seed, "anc_p1": anc_p1, "anc_p2": anc_p2, "anc_p3": anc_p3,
        "new_p2": new_p2, "add_p3": add_p3,
        "sleep_consolidations": int(net.sleep_consolidations),
        "ep_valid_records": int(net.ep_valid_records),
        "ep_silent_rejects": int(net.ep_silent_rejects),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=str(OUT_DIR / "s3_ep_sleep_results.json"))
    args = parser.parse_args()

    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()
    seeds = [201, 202, 203, 204, 205]

    ladder = [
        ("ep_L1_8tick", 8, 0, 0.0, 0),
        ("ep_L2_16tick", 16, 0, 0.0, 0),
        ("ep_L2_24tick", 24, 0, 0.0, 0),
        ("ep_L2_32tick", 32, 0, 0.0, 0),
        ("ep_L3_settle1", 12, 1, 0.0, 0),
        ("ep_L4_lowbg_006", 12, 0, 0.06, 0),
        ("ep_L4_lowbg_010", 12, 0, 0.10, 0),
        ("ep_L4_lowbg_014", 12, 0, 0.14, 0),
        ("ep_L5_direct_2048_diag", 12, 0, 0.0, 2048),
    ]

    print("=== Stage 3A: P_ep Natural-Propagation Repair Ladder ===")
    ladder_summary = {}
    ladder_raw = {}
    best_gate_arm = None
    best_gate_score = -1.0

    for name, tf, sf, ebg, edir in ladder:
        rows = [eval_ep_ladder_arm(name, s, dev, tf, sf, ebg, edir) for s in seeds]
        ladder_raw[name] = rows
        ctr_cov = float(np.mean([r["centered_topk"]["non_zero_cue_coverage"] for r in rows]))  # type: ignore[index]
        ctr_valid = [r["centered_topk"] for r in rows if r["centered_topk"]["valid"]]  # type: ignore[index]
        if ctr_valid:
            p_diff = float(np.mean([v["pairwise_cos_diff"] for v in ctr_valid if v["pairwise_cos_diff"] is not None]))
            s_rep = float(np.mean([v["same_item_repeat_cos"] for v in ctr_valid if v["same_item_repeat_cos"] is not None]))
            eff_r = float(np.mean([v["effective_rank"] for v in ctr_valid if v["effective_rank"] is not None]))
            loo = float(np.mean([v["detached_loo_acc"] for v in ctr_valid if v["detached_loo_acc"] is not None]))
            gate_pass = bool(ctr_cov >= 0.95 and (s_rep > p_diff + 0.15) and eff_r >= 3.0)
        else:
            p_diff = s_rep = eff_r = loo = None
            gate_pass = False

        act_m = float(np.mean([r["mean_ep_active_neurons"] for r in rows]))  # type: ignore[arg-type]
        ft_vals = [r["mean_first_spike_tick"] for r in rows if r["mean_first_spike_tick"] is not None]
        lat_vals = [r["mean_path_latency"] for r in rows if r["mean_path_latency"] is not None]
        cache_cos_vals = [float(r["same_last_char_diff_ctx_cos"]) for r in rows if float(r["same_last_char_diff_ctx_cos"]) >= 0.0]  # type: ignore[arg-type]

        ladder_summary[name] = {
            "t_frame": tf, "settle_frames": sf, "ep_extra_bg": ebg, "ep_direct_synapses": edir,
            "mean_ep_active_neurons": act_m,
            "mean_first_spike_tick": float(np.mean(ft_vals)) if ft_vals else None,
            "mean_path_latency": float(np.mean(lat_vals)) if lat_vals else None,
            "centered_coverage": ctr_cov,
            "pairwise_cos_diff": p_diff,
            "same_item_repeat_cos": s_rep,
            "effective_rank": eff_r,
            "detached_loo_acc": loo,
            "same_last_char_diff_ctx_cos": float(np.mean(cache_cos_vals)) if cache_cos_vals else None,
            "hard_gate_pass": gate_pass,
        }
        print(f"  {name:24s} | act={act_m:5.1f} cov={ctr_cov:.2f} diff={p_diff} rep={s_rep} rank={eff_r} loo={loo} gate={'PASS' if gate_pass else 'FAIL'}")
        if gate_pass and name != "ep_L5_direct_2048_diag":
            score = (s_rep - p_diff) + 0.1 * eff_r
            if score > best_gate_score:
                best_gate_score = score
                best_gate_arm = (name, tf, sf, ebg, edir)

    # Hard gate: only run & interpret sleep on passing natural-propagation arm (or fallback diagnostic labeled UNGATED)
    sleep_summary = {}
    sleep_arm_used = None
    if best_gate_arm is not None:
        an, tf, sf, ebg, edir = best_gate_arm
        sleep_arm_used = {"arm": an, "gated": True, "t_frame": tf, "settle_frames": sf, "ep_extra_bg": ebg, "ep_direct_synapses": edir}
        print(f"\n=== Stage 3B: GATED 5-Way Interleaved Sleep on {an} ===")
        for sm in ("no_replay", "raw_text_replay", "endogenous_interleaved", "spontaneous_interleaved", "random_noise_interleaved"):
            srows = [run_gated_sleep_seed(s, dev, tf, sf, ebg, edir, sm) for s in seeds]
            sleep_summary[sm] = {
                "anc_p1": float(np.mean([r["anc_p1"] for r in srows])),  # type: ignore[arg-type]
                "anc_p2": float(np.mean([r["anc_p2"] for r in srows])),  # type: ignore[arg-type]
                "anc_p3": float(np.mean([r["anc_p3"] for r in srows])),  # type: ignore[arg-type]
                "new_p2": float(np.mean([r["new_p2"] for r in srows])),  # type: ignore[arg-type]
                "add_p3": float(np.mean([r["add_p3"] for r in srows])),  # type: ignore[arg-type]
                "sleep_consolidations_mean": float(np.mean([r["sleep_consolidations"] for r in srows])),  # type: ignore[arg-type]
                "ep_valid_records_mean": float(np.mean([r["ep_valid_records"] for r in srows])),  # type: ignore[arg-type]
                "ep_silent_rejects_mean": float(np.mean([r["ep_silent_rejects"] for r in srows])),  # type: ignore[arg-type]
            }
            ss = sleep_summary[sm]
            print(f"  {sm:26s} | p1={ss['anc_p1']:.2f} p2={ss['anc_p2']:.2f} p3={ss['anc_p3']:.2f} cons={ss['sleep_consolidations_mean']:.1f}")
    else:
        print("\n=== Stage 3B: SKIPPED (NO natural-propagation arm passed hard encoding separability gate!) ===")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S3_ep_silence_repair_and_gated_sleep",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "elapsed_s": float(time.perf_counter() - t0),
        "seeds": seeds,
        "ladder_summary": ladder_summary,
        "sleep_arm_used": sleep_arm_used,
        "sleep_summary": sleep_summary,
        "ladder_raw": ladder_raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
