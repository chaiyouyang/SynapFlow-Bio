"""Bio 0.4.6 Stage 2 (dev [201..205]): 2x2 WM Policy x Content (P0-2), 6-arm residual WM gain alpha_wm (BIO-0043 §1.1), and functional 4-slot verification vs random-init control (P0-3)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio046 import Provenance, SynapGenesis046Config, SynapGenesis046Substrate

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.6"

# 4 distinct first-letter attributes to avoid green/gray collision
COLORS_4 = ["red", "blue", "yellow", "pink"]
ENTITIES_4 = ["cat", "dog", "bird", "fish"]
LEVELS_S2 = {
    "Level_B": [("cat ", "is red."), ("dog ", "is blue.")],
    "Level_C": [("a cat", " is red."), ("a dog", " is blue.")],
    "Level_D_diagnostic": [("a cat", " is red."), ("a dog", " is blue."), ("a bird", " is yellow."), ("a fish", " is pink.")],
}


def make_wm_delay_trials(task: str, gap: int, n_trials: int, seed: int) -> list[tuple[str, str, list[int]]]:
    """Build synthetic cue-distractor-query sequences with oracle write mask for ideal_gate."""
    rng = np.random.default_rng(seed)
    filler_chars = "xyzvwq"
    trials = []
    for i in range(n_trials):
        ei = int(rng.integers(0, len(ENTITIES_4)))
        if task == "equal_freq":
            # Two competing cues of equal frequency; query asks for first ('F') or second ('S')
            e2 = (ei + int(rng.integers(1, len(ENTITIES_4)))) % len(ENTITIES_4)
            ask_second = bool(rng.integers(0, 2))
            fill = "".join(filler_chars[int(k)] for k in rng.integers(0, len(filler_chars), size=max(1, gap)))
            cue1 = ENTITIES_4[ei][0]
            cue2 = ENTITIES_4[e2][0]
            q = "S" if ask_second else "F"
            ans = COLORS_4[e2][0] if ask_second else COLORS_4[ei][0]
            seq = cue1 + " " + cue2 + fill + q
            oracle = [1 if idx in (0, 2) else 0 for idx in range(len(seq))]
            trials.append((seq, ans, oracle))
        elif task == "role_swap":
            # Role swapping: 'A>B' vs 'B<A' ask who wins
            e2 = (ei + int(rng.integers(1, len(ENTITIES_4)))) % len(ENTITIES_4)
            fill = "".join(filler_chars[int(k)] for k in rng.integers(0, len(filler_chars), size=max(1, gap)))
            c1, c2 = ENTITIES_4[ei][0], ENTITIES_4[e2][0]
            rel = ">" if (i % 2 == 0) else "<"
            seq = c1 + rel + c2 + fill + "?"
            ans = c1 if rel == ">" else c2
            oracle = [1 if idx in (0, 1, 2) else 0 for idx in range(len(seq))]
            trials.append((seq, ans, oracle))
        else:
            # distinct_entity single-cue delayed recall
            fill = "".join(filler_chars[int(k)] for k in rng.integers(0, len(filler_chars), size=max(1, gap)))
            seq = ENTITIES_4[ei][0] + fill + "?"
            ans = COLORS_4[ei][0]
            oracle = [1 if idx == 0 else 0 for idx in range(len(seq))]
            trials.append((seq, ans, oracle))
    return trials


def run_wm_task_seed(
    task: str,
    seed: int,
    device: str,
    wm_pol: str,
    wm_cnt: str,
    wm_arch: str = "indep_4x128",
    wm_gain_mode: str = "fixed",
    wm_alpha_init: float = 1.50,
    gap: int = 16,
    n_train: int = 120,
    n_eval: int = 40,
) -> dict[str, object]:
    cfg = SynapGenesis046Config(
        seed=seed, device=device, t_frame=10, bg_drive=0.0,
        use_pre_centered_elig=True, wm_arch=wm_arch,
        wm_policy_mode=wm_pol, wm_content_mode=wm_cnt,
        wm_gain_mode=wm_gain_mode, wm_alpha_init=wm_alpha_init,
    )
    net = SynapGenesis046Substrate(cfg)
    tr_trials = make_wm_delay_trials(task, gap=gap, n_trials=n_train, seed=seed + 10)
    ev_trials = make_wm_delay_trials(task, gap=gap, n_trials=n_eval, seed=seed + 999)

    for ti, (seq, ans, oracle) in enumerate(tr_trials):
        ids = net.codec.encode_ids(seq)
        tgt_id = net.codec.encode_ids(ans)[0]
        net.reset_dynamics(reset_wm=True)
        seal = None
        for pos, tid in enumerate(ids):
            seal = net.step_frame_with_wm(tid, wm_policy_mode=wm_pol, wm_content_mode=wm_cnt, add_noise=True, explore=True, oracle_action=oracle[pos], sample_idx=ti, step_idx=pos)
        assert seal is not None
        net.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV, wm_policy_mode=wm_pol, update_wm_gate=(wm_pol != "no_wm"), reset_wm_traces=True)

    def _eval(clear_slot: int | None = None, swap_01: bool = False) -> float:
        hits = 0
        with net.eval_context():
            for ti, (seq, ans, oracle) in enumerate(ev_trials):
                ids = net.codec.encode_ids(seq)
                tgt_id = net.codec.encode_ids(ans)[0]
                net.reset_dynamics(reset_wm=True)
                seal = None
                for pos, tid in enumerate(ids):
                    if pos == len(ids) - 1:
                        if clear_slot is not None:
                            net.clear_wm_slot(clear_slot)
                        if swap_01:
                            net.swap_wm_slots(0, 1)
                    seal = net.step_frame_with_wm(tid, wm_policy_mode=wm_pol, wm_content_mode=wm_cnt, add_noise=False, explore=False, oracle_action=oracle[pos], sample_idx=1000 + ti, step_idx=pos)
                assert seal is not None
                hits += int((not seal.decode.is_zero) and seal.decode.token_id == tgt_id)
        return float(hits / len(ev_trials))

    acc = _eval()
    diag = net.slot_diagnostics()
    return {
        "seed": seed,
        "acc": acc,
        "clear0_acc": _eval(clear_slot=0) if wm_arch.startswith("indep_4x128") else None,
        "clear3_acc": _eval(clear_slot=3) if wm_arch.startswith("indep_4x128") else None,
        "swap01_acc": _eval(swap_01=True) if wm_arch.startswith("indep_4x128") else None,
        "wm_alpha_final": float(diag["wm_alpha"]),
        "wm_alpha_first_nonzero_step": diag["wm_alpha_first_nonzero_step"],
        "wm_alpha_first_gt_001_step": diag["wm_alpha_first_gt_001_step"],
        "e_alpha_norm": float(diag["e_alpha_norm"]),
        "e_g_soft_norm": float(diag["e_g_soft_norm"]),
        "m_fb_norm": float(diag["m_fb_norm"]),
        "i_wm_rms": float(diag["i_wm_rms"]),
        "psi_wm_nonzero_frac": float(diag["psi_wm_nonzero_frac"]),
        "wm_alpha_history": list(net.wm_alpha_history[:25]),
        "slot_util": diag["slot_utilization"],
        "mean_top1_sel": float(diag["mean_top1_write_selectivity"]),
        "mean_write_ent": float(diag["mean_write_entropy"]),
        "pairwise_slot_cos": float(diag["pairwise_slot_cos"]),
    }


def run_slot_functional_mi(net: SynapGenesis046Substrate, seed: int) -> dict[str, object]:
    """Measure entity -> argmax written slot mutual information & top-1 write selectivity."""
    counts = np.zeros((4, 4), dtype=np.float64)
    sels = []
    with net.eval_context():
        for ei, ent in enumerate(ENTITIES_4):
            for rep in range(4):
                net.reset_dynamics(reset_wm=True)
                net.reset_wm_telemetry()
                ids = net.codec.encode_ids(f"a {ent} ")
                for pos, tid in enumerate(ids):
                    net.step_frame_with_wm(tid, wm_policy_mode="soft_gated_decay", add_noise=False, explore=False, sample_idx=ei * 10 + rep, step_idx=pos)
                d = net.slot_diagnostics()
                util = np.asarray(d["slot_utilization"], dtype=np.float64)
                counts[ei, int(np.argmax(util))] += 1.0
                sels.append(float(d["mean_top1_write_selectivity"]))
    p_xy = counts / max(1.0, counts.sum())
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    mi = 0.0
    for i in range(4):
        for j in range(4):
            if p_xy[i, j] > 1e-12:
                mi += float(p_xy[i, j] * math.log(p_xy[i, j] / (p_x[i, 0] * p_y[0, j] + 1e-12)))
    return {
        "entity_slot_mi_nats": float(mi),
        "max_possible_mi_nats": float(math.log(4.0)),
        "mean_top1_write_selectivity": float(np.mean(sels)),
        "slot_confusion": counts.tolist(),
    }


def run_level_gain_seed(level_name: str, seed: int, device: str, gain_arm: str) -> dict[str, object]:
    items = LEVELS_S2[level_name]
    epochs = {"Level_B": 150, "Level_C": 160, "Level_D_diagnostic": 180}[level_name]
    if gain_arm == "no_wm":
        pol, gm, ai = "no_wm", "fixed", 0.0
    elif gain_arm == "zero_evolving":
        pol, gm, ai = "soft_gated_decay", "zero_evolving", 0.0
    elif gain_arm == "fixed_high_1.50":
        pol, gm, ai = "soft_gated_decay", "fixed", 1.50
    elif gain_arm == "fixed_low_0.25":
        pol, gm, ai = "soft_gated_decay", "fixed", 0.25
    elif gain_arm == "learnable_zero_init":
        pol, gm, ai = "soft_gated_decay", "learnable", 0.0
    else:
        pol, gm, ai = "soft_gated_decay", "learnable", 0.10

    cfg = SynapGenesis046Config(
        seed=seed, device=device, t_frame=12, bg_drive=0.0,
        use_pre_centered_elig=True, wm_arch="indep_4x128",
        wm_policy_mode=pol, wm_gain_mode=gm, wm_alpha_init=ai, eta_wm_alpha=0.06,
    )
    net = SynapGenesis046Substrate(cfg)
    rng = np.random.default_rng(seed + 42)
    for ep in range(epochs):
        for idx in rng.permutation(len(items)):
            pfx, sfx = items[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_policy_mode=pol, add_noise=True, explore=True, sample_idx=ep * 10 + int(idx), step_idx=pos)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, wm_policy_mode=pol, update_wm_gate=(pol != "no_wm"), reset_wm_traces=(pos == len(ids) - 2))

    hits, tf_h, tf_t = 0, 0, 0
    with net.eval_context():
        for si, (pfx, sfx) in enumerate(items):
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_policy_mode=pol, add_noise=False, explore=False, sample_idx=si, step_idx=pos)
                if pos >= start:
                    tf_t += 1
                    tf_h += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])
            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_policy_mode=pol, sample_idx=si)
            hits += int(str(g["text"]) == sfx and g["stop_reason"] == "eos")

    d = net.slot_diagnostics()
    return {
        "seed": seed, "exact_rate": float(hits / len(items)), "tf_acc": float(tf_h / max(1, tf_t)),
        "wm_alpha_final": float(d["wm_alpha"]),
        "first_nonzero_step": d["wm_alpha_first_nonzero_step"],
        "first_gt_001_step": d["wm_alpha_first_gt_001_step"],
        "e_alpha_norm": float(d["e_alpha_norm"]),
        "e_g_soft_norm": float(d["e_g_soft_norm"]),
        "m_fb_norm": float(d["m_fb_norm"]),
        "i_wm_rms": float(d["i_wm_rms"]),
        "psi_wm_nonzero_frac": float(d["psi_wm_nonzero_frac"]),
        "alpha_hist": list(net.wm_alpha_history[:25]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=str(OUT_DIR / "s2_wm_diag_results.json"))
    args = parser.parse_args()

    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()
    seeds = [201, 202, 203, 204, 205]

    # Stage 2a: Strict 2x2 Policy x Content diagnostic (P0-2)
    print("=== Stage 2a: 2x2 WM Policy x Content (gap=16) ===")
    s2a_summary, s2a_raw = {}, {}
    for task in ("distinct_entity", "equal_freq", "role_swap"):
        s2a_summary[task] = {}
        s2a_raw[task] = {}
        for pol in ("ideal_gate", "soft_gated_decay"):
            for cnt in ("char_code_diag", "internal_repr"):
                key = f"{pol}__{cnt}"
                rows = [run_wm_task_seed(task, s, dev, pol, cnt, gap=16) for s in seeds]
                s2a_raw[task][key] = rows
                s2a_summary[task][key] = {
                    "acc_mean": float(np.mean([r["acc"] for r in rows])),  # type: ignore[arg-type]
                    "acc_std": float(np.std([r["acc"] for r in rows])),  # type: ignore[arg-type]
                    "is_diagnostic_only": (cnt == "char_code_diag" or pol == "ideal_gate"),
                }
                print(f"  {task:16s} | {key:32s} | acc={s2a_summary[task][key]['acc_mean']:.3f}±{s2a_summary[task][key]['acc_std']:.3f}")

    # Stage 2b: 6-arm Residual WM Gain alpha_wm ablation (BIO-0043 §1.1)
    print("\n=== Stage 2b: 6-arm Residual WM Gain alpha_wm ===")
    gain_arms = ["no_wm", "zero_evolving", "fixed_high_1.50", "fixed_low_0.25", "learnable_zero_init", "learnable_small_init"]
    s2b_summary, s2b_raw = {}, {}
    for lvl in ("Level_B", "Level_C", "Level_D_diagnostic"):
        s2b_summary[lvl] = {}
        s2b_raw[lvl] = {}
        for ga in gain_arms:
            rows = [run_level_gain_seed(lvl, s, dev, ga) for s in seeds]
            s2b_raw[lvl][ga] = rows
            fnz = [r["first_nonzero_step"] for r in rows if r["first_nonzero_step"] is not None]
            f01 = [r["first_gt_001_step"] for r in rows if r["first_gt_001_step"] is not None]
            s2b_summary[lvl][ga] = {
                "exact_mean": float(np.mean([r["exact_rate"] for r in rows])),  # type: ignore[arg-type]
                "tf_mean": float(np.mean([r["tf_acc"] for r in rows])),  # type: ignore[arg-type]
                "wm_alpha_final_mean": float(np.mean([r["wm_alpha_final"] for r in rows])),  # type: ignore[arg-type]
                "e_alpha_norm_mean": float(np.mean([r["e_alpha_norm"] for r in rows])),  # type: ignore[arg-type]
                "i_wm_rms_mean": float(np.mean([r["i_wm_rms"] for r in rows])),  # type: ignore[arg-type]
                "psi_wm_nonzero_frac_mean": float(np.mean([r["psi_wm_nonzero_frac"] for r in rows])),  # type: ignore[arg-type]
                "first_nonzero_step_mean": float(np.mean(fnz)) if fnz else None,
                "first_gt_001_step_mean": float(np.mean(f01)) if f01 else None,
                "n_crossed_001": len(f01),
            }
            sm = s2b_summary[lvl][ga]
            print(f"  {lvl:18s} | {ga:21s} | ex={sm['exact_mean']:.3f} tf={sm['tf_mean']:.3f} α={sm['wm_alpha_final_mean']:.3f} |e_α|={sm['e_alpha_norm_mean']:.2f} rms={sm['i_wm_rms_mean']:.3f} >0.01={sm['n_crossed_001']}/5")

    # Stage 2c: Functional 4-slot verification vs untrained random-init control (P0-3)
    print("\n=== Stage 2c: Functional 4-Slot Verification vs Random-Init Control ===")
    s2c_summary = {}
    for arch in ("indep_4x128", "indep_4x128_comp_write"):
        tr_rows = [run_wm_task_seed("distinct_entity", s, dev, "soft_gated_decay", "internal_repr", wm_arch=arch, gap=8, n_train=80, n_eval=40) for s in seeds]
        mi_tr, mi_rand = [], []
        for s in seeds:
            cfg = SynapGenesis046Config(seed=s, device=dev, t_frame=10, bg_drive=0.0, use_pre_centered_elig=True, wm_arch=arch, wm_policy_mode="soft_gated_decay")
            net_r = SynapGenesis046Substrate(cfg)
            mi_rand.append(run_slot_functional_mi(net_r, s))
            net_t = SynapGenesis046Substrate(cfg)
            for ti, (seq, ans, oracle) in enumerate(make_wm_delay_trials("distinct_entity", gap=8, n_trials=80, seed=s + 10)):
                ids = net_t.codec.encode_ids(seq)
                tgt_id = net_t.codec.encode_ids(ans)[0]
                net_t.reset_dynamics(reset_wm=True)
                seal = None
                for pos, tid in enumerate(ids):
                    seal = net_t.step_frame_with_wm(tid, wm_policy_mode="soft_gated_decay", add_noise=True, explore=True, oracle_action=oracle[pos], sample_idx=ti, step_idx=pos)
                assert seal is not None
                net_t.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV, wm_policy_mode="soft_gated_decay", update_wm_gate=True, reset_wm_traces=True)
            mi_tr.append(run_slot_functional_mi(net_t, s))

        s2c_summary[arch] = {
            "acc_mean": float(np.mean([r["acc"] for r in tr_rows])),  # type: ignore[arg-type]
            "clear0_mean": float(np.mean([r["clear0_acc"] for r in tr_rows])),  # type: ignore[arg-type]
            "clear3_mean": float(np.mean([r["clear3_acc"] for r in tr_rows])),  # type: ignore[arg-type]
            "swap01_mean": float(np.mean([r["swap01_acc"] for r in tr_rows])),  # type: ignore[arg-type]
            "trained_mi_nats": float(np.mean([m["entity_slot_mi_nats"] for m in mi_tr])),  # type: ignore[arg-type]
            "random_init_mi_nats": float(np.mean([m["entity_slot_mi_nats"] for m in mi_rand])),  # type: ignore[arg-type]
            "trained_top1_sel": float(np.mean([m["mean_top1_write_selectivity"] for m in mi_tr])),  # type: ignore[arg-type]
            "random_init_top1_sel": float(np.mean([m["mean_top1_write_selectivity"] for m in mi_rand])),  # type: ignore[arg-type]
        }
        print(f"  {arch:22s} | acc={s2c_summary[arch]['acc_mean']:.3f} c0={s2c_summary[arch]['clear0_mean']:.3f} c3={s2c_summary[arch]['clear3_mean']:.3f} sw={s2c_summary[arch]['swap01_mean']:.3f} | MI={s2c_summary[arch]['trained_mi_nats']:.3f} (rand={s2c_summary[arch]['random_init_mi_nats']:.3f}) | sel={s2c_summary[arch]['trained_top1_sel']:.3f} (rand={s2c_summary[arch]['random_init_top1_sel']:.3f})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S2_wm_diagnostics",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "elapsed_s": float(time.perf_counter() - t0),
        "seeds": seeds,
        "s2a_2x2_summary": s2a_summary,
        "s2b_residual_gain_summary": s2b_summary,
        "s2c_functional_slots_summary": s2c_summary,
        "s2a_raw": s2a_raw,
        "s2b_raw": s2b_raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
