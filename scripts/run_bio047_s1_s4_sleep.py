"""Bio 0.4.7 Stage 1 & Stage 4: Strict 4-set disjoint sleep protocol + multi-step attractor-chain sleep (k=1/3/6) on dev [201..205]."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio047 import (
    SET_ADDED,
    SET_ANCHOR,
    SET_UPD_NEW,
    SET_UPD_OLD,
    Provenance,
    SynapGenesis047Config,
    SynapGenesis047Substrate,
    cluster_bootstrap_ci,
    validate_four_set_disjointness,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.7"

ARMS: list[tuple[str, str, int]] = [
    ("no_replay", "none", 0),
    ("raw_text_replay", "raw_text", 1),
    ("cued_k1", "endogenous_cued", 1),
    ("cued_k3", "endogenous_cued", 3),
    ("cued_k6", "endogenous_cued", 6),
    ("spontaneous_k3", "spontaneous", 3),
    ("random_noise_k3", "random_noise", 3),
]


def _train_set(net: SynapGenesis047Substrate, items: list[tuple[str, str]], epochs: int, seed: int, offset: int = 0) -> None:
    rng = np.random.default_rng(seed + offset)
    for ep in range(epochs):
        for idx in rng.permutation(len(items)):
            pfx, sfx = items[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True, reset_fast=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(
                    ids[pos], wm_policy_mode="no_wm", add_noise=True, explore=True,
                    sample_idx=offset + ep * 20 + int(idx), step_idx=pos, allow_fast_write=False,
                )
                net.apply_synapgenesis_update(
                    seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV,
                    wm_policy_mode="no_wm", update_wm_gate=False,
                )


def _record_cues(net: SynapGenesis047Substrate, items: list[tuple[str, str]], base_idx: int) -> int:
    valid = 0
    for i, (pfx, sfx) in enumerate(items):
        ids = net.codec.encode_ids(pfx + sfx)
        net.reset_dynamics(reset_wm=True, reset_fast=True)
        seal = None
        for pos, tid in enumerate(ids):
            seal = net.step_frame_with_wm(
                tid, wm_policy_mode="no_wm", add_noise=False, explore=False,
                sample_idx=base_idx + i, step_idx=pos, allow_fast_write=False,
            )
        assert seal is not None
        _, ok = net.record_ep_cue(seal.ep_act, encode_mode="centered_topk")
        valid += int(ok)
    return valid


def _eval_set(net: SynapGenesis047Substrate, items: list[tuple[str, str]], sample_base: int = 0) -> dict[str, object]:
    fc_hits: list[int] = []
    seq_hits: list[int] = []
    tf_hits, tf_tot = 0, 0
    with net.eval_context():
        for i, (pfx, sfx) in enumerate(items):
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True, reset_fast=True)
            first_ok = 0
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(
                    ids[pos], wm_policy_mode="no_wm", add_noise=False, explore=False,
                    sample_idx=sample_base + i, step_idx=pos, allow_fast_write=False,
                )
                if pos >= start:
                    ok = int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])
                    tf_hits += ok
                    tf_tot += 1
                    if pos == start:
                        first_ok = ok
            fc_hits.append(first_ok)
            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 4, add_noise=False, wm_policy_mode="no_wm", sample_idx=sample_base + i, reset_fast=True, allow_fast_write=False)
            seq_hits.append(int(str(g["text"]) == sfx and g["stop_reason"] == "eos"))
    return {
        "fc_hits": fc_hits,
        "seq_hits": seq_hits,
        "fc_acc": float(np.mean(fc_hits)),
        "seq_acc": float(np.mean(seq_hits)),
        "tf_acc": float(tf_hits / max(1, tf_tot)),
    }


def _cond_ret(hits_now: list[int], hits_base: list[int]) -> float | None:
    learned = [i for i, b in enumerate(hits_base) if b == 1]
    if not learned:
        return None
    return float(np.mean([hits_now[i] for i in learned]))


def _run_sleep_phase(
    net: SynapGenesis047Substrate,
    arm_mode: str,
    k_steps: int,
    n_episodes: int,
    raw_items: list[tuple[str, str]],
    allowed_chars: set[str],
    seed: int,
    phase_tag: int,
) -> dict[str, object]:
    if arm_mode == "none":
        return {"episodes": 0, "consolidations": 0, "false_traj_rate": 0.0, "mean_actual_steps": 0.0, "w_drift_l2": 0.0}
    w_before = net.syn_w.clone()
    if arm_mode == "raw_text":
        _train_set(net, raw_items, epochs=max(1, n_episodes // max(1, len(raw_items))), seed=seed, offset=phase_tag * 1000)
        drift = float(torch.linalg.vector_norm(net.syn_w - w_before).item())
        return {"episodes": n_episodes, "consolidations": n_episodes, "false_traj_rate": 0.0, "mean_actual_steps": 1.0, "w_drift_l2": drift}

    cons_tot = 0
    false_tot = 0
    steps_list: list[int] = []
    for ei in range(n_episodes):
        ep = net.run_multistep_sleep_episode(
            mode=arm_mode, k_steps=k_steps,
            cue_idx=(ei if arm_mode == "endogenous_cued" else None),
            consolidate=True, sample_idx=phase_tag * 500 + ei,
            diagnostic_allowed_chars=allowed_chars,
        )
        cons_tot += int(ep["consolidations"])  # type: ignore[arg-type]
        false_tot += int(bool(ep["false_traj"]))
        steps_list.append(int(ep["actual_steps"]))  # type: ignore[arg-type]
    drift = float(torch.linalg.vector_norm(net.syn_w - w_before).item())
    return {
        "episodes": n_episodes,
        "consolidations": cons_tot,
        "false_traj_rate": float(false_tot / max(1, n_episodes)),
        "mean_actual_steps": float(np.mean(steps_list)) if steps_list else 0.0,
        "w_drift_l2": drift,
    }


def run_one(arm_name: str, arm_mode: str, k_steps: int, seed: int, device: str, epochs_p1: int, epochs_p2: int, epochs_p3: int, n_sleep: int) -> dict[str, object]:
    cfg = SynapGenesis047Config(
        seed=seed, device=device, t_frame=12, bg_drive=0.0,
        use_pre_centered_elig=True, wm_policy_mode="no_wm",
        ep_extra_bg=0.06, ep_encode_mode="centered_topk",
        sleep_min_margin=1.5, eta_sleep_consolidate=0.06, sleep_k_steps=max(1, k_steps),
    )
    net = SynapGenesis047Substrate(cfg)
    allowed_chars = set("".join(v for _, v in SET_ANCHOR + SET_UPD_OLD + SET_UPD_NEW + SET_ADDED))

    # Warm up ep_bar mildly
    for ep in range(2):
        for pfx, sfx in SET_ANCHOR + SET_UPD_OLD:
            ids = net.codec.encode_ids(pfx + sfx)
            net.reset_dynamics(reset_wm=True, reset_fast=True)
            for pos, tid in enumerate(ids):
                net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=True, explore=False, sample_idx=ep, step_idx=pos, allow_fast_write=False)

    # Phase 1: Learn SET_ANCHOR + SET_UPD_OLD
    _train_set(net, SET_ANCHOR + SET_UPD_OLD, epochs=epochs_p1, seed=seed, offset=100)
    cues_p1 = _record_cues(net, SET_ANCHOR + SET_UPD_OLD, base_idx=900)
    anc_p1 = _eval_set(net, SET_ANCHOR, sample_base=1100)
    old_p1 = _eval_set(net, SET_UPD_OLD, sample_base=1200)

    # Phase 2: Overwrite UPD_OLD -> UPD_NEW + Sleep
    _train_set(net, SET_UPD_NEW, epochs=epochs_p2, seed=seed, offset=200)
    _record_cues(net, SET_UPD_NEW, base_idx=950)
    sl_p2 = _run_sleep_phase(net, arm_mode, k_steps, n_sleep, SET_ANCHOR, allowed_chars, seed, phase_tag=2)
    anc_p2 = _eval_set(net, SET_ANCHOR, sample_base=2100)
    new_p2 = _eval_set(net, SET_UPD_NEW, sample_base=2200)
    old_p2 = _eval_set(net, SET_UPD_OLD, sample_base=2300)

    # Phase 3: Learn disjoint SET_ADDED + Sleep
    _train_set(net, SET_ADDED, epochs=epochs_p3, seed=seed, offset=300)
    _record_cues(net, SET_ADDED, base_idx=980)
    sl_p3 = _run_sleep_phase(net, arm_mode, k_steps, n_sleep, SET_ANCHOR + SET_UPD_NEW, allowed_chars, seed, phase_tag=3)
    anc_p3 = _eval_set(net, SET_ANCHOR, sample_base=3100)
    new_p3 = _eval_set(net, SET_UPD_NEW, sample_base=3200)
    old_p3 = _eval_set(net, SET_UPD_OLD, sample_base=3300)
    add_p3 = _eval_set(net, SET_ADDED, sample_base=3400)

    return {
        "arm": arm_name, "mode": arm_mode, "k_steps": k_steps, "seed": seed,
        "ep_cue_stats": net.ep_cue_stats(),
        "cues_p1_valid": cues_p1,
        "init_anchor_fc": anc_p1["fc_acc"], "init_anchor_seq": anc_p1["seq_acc"], "init_anchor_tf": anc_p1["tf_acc"],
        "init_upd_old_fc": old_p1["fc_acc"], "init_upd_old_seq": old_p1["seq_acc"],
        "p2_anchor_fc_abs": anc_p2["fc_acc"], "p2_anchor_fc_cond": _cond_ret(anc_p2["fc_hits"], anc_p1["fc_hits"]),  # type: ignore[arg-type]
        "p2_anchor_seq_abs": anc_p2["seq_acc"], "p2_anchor_seq_cond": _cond_ret(anc_p2["seq_hits"], anc_p1["seq_hits"]),  # type: ignore[arg-type]
        "p2_corr_succ_fc": new_p2["fc_acc"], "p2_corr_succ_seq": new_p2["seq_acc"], "p2_corr_succ_tf": new_p2["tf_acc"],
        "p2_old_res_fc": old_p2["fc_acc"], "p2_old_res_seq": old_p2["seq_acc"],
        "p3_anchor_fc_abs": anc_p3["fc_acc"], "p3_anchor_fc_cond": _cond_ret(anc_p3["fc_hits"], anc_p1["fc_hits"]),  # type: ignore[arg-type]
        "p3_anchor_seq_abs": anc_p3["seq_acc"], "p3_anchor_seq_cond": _cond_ret(anc_p3["seq_hits"], anc_p1["seq_hits"]),  # type: ignore[arg-type]
        "p3_anchor_tf": anc_p3["tf_acc"],
        "p3_upd_new_ret_fc": new_p3["fc_acc"], "p3_upd_new_ret_seq": new_p3["seq_acc"],
        "p3_upd_new_ret_fc_cond": _cond_ret(new_p3["fc_hits"], new_p2["fc_hits"]),  # type: ignore[arg-type]
        "p3_old_res_fc": old_p3["fc_acc"], "p3_old_res_seq": old_p3["seq_acc"],
        "p3_added_fc": add_p3["fc_acc"], "p3_added_seq": add_p3["seq_acc"], "p3_added_tf": add_p3["tf_acc"],
        "sleep_p2": sl_p2, "sleep_p3": sl_p3,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    ap.add_argument("--device", type=str, default="cuda:1")
    ap.add_argument("--epochs-p1", type=int, default=45)
    ap.add_argument("--epochs-p2", type=int, default=40)
    ap.add_argument("--epochs-p3", type=int, default=40)
    ap.add_argument("--n-sleep", type=int, default=60)
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "s1_s4_sleep_results.json"))
    args = ap.parse_args()

    disjoint_info = validate_four_set_disjointness(SET_ANCHOR, SET_UPD_OLD, SET_UPD_NEW, SET_ADDED)
    t0 = time.time()
    all_rows: list[dict[str, object]] = []
    for arm_name, arm_mode, k_steps in ARMS:
        for seed in args.seeds:
            row = run_one(arm_name, arm_mode, k_steps, seed, args.device, args.epochs_p1, args.epochs_p2, args.epochs_p3, args.n_sleep)
            all_rows.append(row)
            print(
                f"[{arm_name:16s} s={seed}] init_anc={row['init_anchor_fc']:.2f}/{row['init_anchor_seq']:.2f} "
                f"p2_anc={row['p2_anchor_fc_abs']:.2f}(c={row['p2_anchor_fc_cond']}) "
                f"p3_anc={row['p3_anchor_fc_abs']:.2f}(c={row['p3_anchor_fc_cond']},tf={row['p3_anchor_tf']:.2f}) "
                f"corr={row['p2_corr_succ_fc']:.2f}->p3={row['p3_upd_new_ret_fc']:.2f} "
                f"old_res={row['p3_old_res_fc']:.2f} add={row['p3_added_fc']:.2f} "
                f"ft={row['sleep_p3']['false_traj_rate']:.2f} drift={row['sleep_p3']['w_drift_l2']:.3f}",  # type: ignore[index]
                flush=True,
            )

    summary: dict[str, dict[str, object]] = {}
    for arm_name, _, _ in ARMS:
        rows = [r for r in all_rows if r["arm"] == arm_name]
        def _mean(k: str) -> float | None:
            vals = [float(r[k]) for r in rows if r[k] is not None]  # type: ignore[arg-type]
            return float(np.mean(vals)) if vals else None
        p3_abs = [float(r["p3_anchor_fc_abs"]) for r in rows]  # type: ignore[arg-type]
        p3_cond = [float(r["p3_anchor_fc_cond"]) for r in rows if r["p3_anchor_fc_cond"] is not None]  # type: ignore[arg-type]
        summary[arm_name] = {
            "n_seeds": len(rows),
            "init_anchor_fc": _mean("init_anchor_fc"),
            "init_anchor_seq": _mean("init_anchor_seq"),
            "p2_anchor_fc_abs": _mean("p2_anchor_fc_abs"),
            "p2_anchor_fc_cond": _mean("p2_anchor_fc_cond"),
            "p3_anchor_fc_abs": _mean("p3_anchor_fc_abs"),
            "p3_anchor_fc_abs_ci95": cluster_bootstrap_ci(p3_abs),
            "p3_anchor_fc_cond": _mean("p3_anchor_fc_cond"),
            "p3_anchor_fc_cond_ci95": cluster_bootstrap_ci(p3_cond) if len(p3_cond) >= 2 else None,
            "p3_anchor_seq_abs": _mean("p3_anchor_seq_abs"),
            "p3_anchor_seq_cond": _mean("p3_anchor_seq_cond"),
            "p3_anchor_tf": _mean("p3_anchor_tf"),
            "p2_corr_succ_fc": _mean("p2_corr_succ_fc"),
            "p2_corr_succ_seq": _mean("p2_corr_succ_seq"),
            "p3_upd_new_ret_fc": _mean("p3_upd_new_ret_fc"),
            "p3_upd_new_ret_seq": _mean("p3_upd_new_ret_seq"),
            "p2_old_res_fc": _mean("p2_old_res_fc"),
            "p3_old_res_fc": _mean("p3_old_res_fc"),
            "p3_added_fc": _mean("p3_added_fc"),
            "p3_added_seq": _mean("p3_added_seq"),
            "sleep_p2_false_traj_rate": float(np.mean([r["sleep_p2"]["false_traj_rate"] for r in rows])),  # type: ignore[index]
            "sleep_p3_false_traj_rate": float(np.mean([r["sleep_p3"]["false_traj_rate"] for r in rows])),  # type: ignore[index]
            "sleep_p3_mean_steps": float(np.mean([r["sleep_p3"]["mean_actual_steps"] for r in rows])),  # type: ignore[index]
            "sleep_p3_w_drift_l2": float(np.mean([r["sleep_p3"]["w_drift_l2"] for r in rows])),  # type: ignore[index]
            "sleep_p3_consolidations": float(np.mean([r["sleep_p3"]["consolidations"] for r in rows])),  # type: ignore[index]
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "disjoint_check": disjoint_info,
        "seeds": args.seeds,
        "config": {"epochs_p1": args.epochs_p1, "epochs_p2": args.epochs_p2, "epochs_p3": args.epochs_p3, "n_sleep": args.n_sleep, "ep_extra_bg": 0.06, "sleep_min_margin": 1.5},
        "elapsed_sec": float(time.time() - t0),
        "summary": summary,
        "rows": all_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
