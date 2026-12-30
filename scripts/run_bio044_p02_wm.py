"""Bio 0.4.4 Stage P0-2: Autonomous WM gating (B_wm 3-factor, 4 regimes incl. role_swap, real English delay ladder, 5-way isolation)."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio044 import (
    Provenance,
    SynapGenesis044Config,
    SynapGenesis044Substrate,
    diagnose_wm_5way,
    eval_ridge_probe,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.4"
DISTRACTORS = list("efghjkmnpq")
RARE_DIST = "!"
CURRICULUM_GAPS = [0, 2, 4, 8, 16]

FULL_MODES = [
    "b_wm_3factor",
    "zero_feedback",
    "time_shuffled_feedback",
    "mag_matched_random_feedback",
    "pbwm_current",
    "surprise_only",
    "surprise_plus_learned",
    "frozen_gate",
    "ideal_gate_diag",
    "no_wm",
]
CORE_MODES = [
    "b_wm_3factor",
    "zero_feedback",
    "pbwm_current",
    "surprise_only",
    "surprise_plus_learned",
    "frozen_gate",
    "ideal_gate_diag",
    "no_wm",
]
ENTITY_MODES = [
    "b_wm_3factor",
    "pbwm_current",
    "surprise_only",
    "frozen_gate",
    "ideal_gate_diag",
    "no_wm",
]
ENTITIES = [("cat", "red"), ("dog", "blue"), ("bird", "green"), ("fish", "gray")]
ENTITY_DELAYS = [
    ("d1", "{e} ", 1),
    ("d4", "{e} is ", 4),
    ("d9", "{e} is very ", 9),
    ("d18", "{e} is actually very ", 18),
]


def build_regime_episodes(
    regime: str,
    seed: int,
    eps_per_gap: int = 36,
    eval_per_gap: int = 20,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rng = np.random.default_rng(seed + 404)

    def make_one(gap: int) -> dict[str, object]:
        if regime == "high_freq_cue":
            cue = "A" if float(rng.random()) < 0.5 else "B"
            target = "X" if cue == "A" else "Y"
            # Cue appears in ~40% of delay positions (tests ignoring frequency shortcut)
            delay_chars = [cue if float(rng.random()) < 0.40 else str(rng.choice(DISTRACTORS)) for _ in range(gap)]
            stream = cue + "".join(delay_chars) + "?"
            return {"stream": stream, "cue": cue, "cue_pos": 0, "target": target, "gap": gap}

        if regime == "low_freq_distractor":
            cue = "A" if float(rng.random()) < 0.5 else "B"
            target = "X" if cue == "A" else "Y"
            delay_chars = [RARE_DIST if float(rng.random()) < 0.05 else str(rng.choice(DISTRACTORS)) for _ in range(gap)]
            if gap >= 4 and RARE_DIST not in delay_chars:
                delay_chars[int(rng.integers(0, gap))] = RARE_DIST
            stream = cue + "".join(delay_chars) + "?"
            return {"stream": stream, "cue": cue, "cue_pos": 0, "target": target, "gap": gap}

        if regime == "equal_freq_competing":
            cue = "A" if float(rng.random()) < 0.5 else "B"
            dist_tok = "C" if float(rng.random()) < 0.5 else "D"
            target = "X" if cue == "A" else "Y"
            if gap == 0:
                stream = cue + "?"
                cue_pos = 0
            else:
                half = gap // 2
                if float(rng.random()) < 0.5:
                    prefix = str(rng.choice(DISTRACTORS))
                    mid = "".join(rng.choice(DISTRACTORS, size=max(0, half - 1)))
                    tail = "".join(rng.choice(DISTRACTORS, size=max(0, gap - half - 1)))
                    stream = prefix + cue + mid + dist_tok + tail + "?"
                    cue_pos = 1
                else:
                    mid = "".join(rng.choice(DISTRACTORS, size=max(0, half)))
                    tail = "".join(rng.choice(DISTRACTORS, size=max(0, gap - half)))
                    stream = dist_tok + mid + cue + tail + "?"
                    cue_pos = 1 + len(mid)
            return {"stream": stream, "cue": cue, "cue_pos": cue_pos, "target": target, "gap": gap}

        # role_swap: observable task-switch token '#' (A/B cue) vs '$' (C/D cue)
        mode_tok = "#" if float(rng.random()) < 0.5 else "$"
        ab = "A" if float(rng.random()) < 0.5 else "B"
        cd = "C" if float(rng.random()) < 0.5 else "D"
        cue = ab if mode_tok == "#" else cd
        target = "X" if cue in ("A", "C") else "Y"
        other = cd if mode_tok == "#" else ab
        if gap == 0:
            stream = mode_tok + cue + "?"
            cue_pos = 1
        else:
            pos_list = list(rng.choice(DISTRACTORS, size=gap))
            other_pos = int(rng.integers(0, gap))
            pos_list[other_pos] = other
            if float(rng.random()) < 0.5:
                stream = mode_tok + cue + "".join(pos_list) + "?"
                cue_pos = 1
            else:
                pre_len = int(rng.integers(0, max(1, gap // 2)))
                stream = mode_tok + "".join(pos_list[:pre_len]) + cue + "".join(pos_list[pre_len:]) + "?"
                cue_pos = 1 + pre_len
        return {"stream": stream, "cue": cue, "cue_pos": cue_pos, "target": target, "gap": gap}

    tr = [make_one(g) for g in CURRICULUM_GAPS for _ in range(eps_per_gap)]
    ev = [make_one(g) for g in CURRICULUM_GAPS for _ in range(eval_per_gap)]
    return tr, ev


def run_regime_mode(regime: str, mode: str, seed: int, device: str) -> dict[str, object]:
    tr_eps, ev_eps = build_regime_episodes(regime, seed)
    cfg = SynapGenesis044Config(
        seed=seed,
        device=device,
        pop_k=8,
        t_frame=8,
        use_out_homeo=True,
        eta_readout=0.28,
        eta_hidden=0.04,
        eta_wm_b=0.08,
        eta_gate=0.10,
        beta_ent=0.02,
        wm_feedback_mode=mode,
    )
    net = SynapGenesis044Substrate(cfg)
    if mode == "no_wm":
        net.wm_rec_enabled = False

    # Train
    for ep in tr_eps:
        stream = str(ep["stream"])
        cue_pos = int(ep["cue_pos"])  # type: ignore[arg-type]
        ids = net.codec.encode_ids(stream)
        tgt_id = net.codec.encode_ids(str(ep["target"]))[0]
        net.reset_dynamics(reset_wm=True)
        seal = None
        for idx, tid in enumerate(ids):
            seal = net.run_frame_char(tid, add_noise=True)
            if idx < len(ids) - 1:
                oracle_a = 1 if idx == cue_pos else 0
                net.wm_gate_step(tid, seal.ctx_act, mode=mode, explore=True, oracle_action=oracle_a)
        assert seal is not None
        ok = (not seal.decode.is_zero) and seal.decode.token_id == tgt_id
        upd = net.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV)
        if mode == "pbwm_current":
            net.apply_gate_reward(1.0 if ok else -1.0)
        else:
            net.apply_wm_3factor_feedback(upd["delta_out_v"], mode=mode, reset_traces=True)  # type: ignore[arg-type]

    # Eval + mechanics + probe vectors at gap=16
    gap_hits: dict[int, list[int]] = defaultdict(list)
    cue_writes = cue_tot = dist_overwrites = dist_tot = 0
    cos0_list: list[float] = []
    cos_gap16_list: list[float] = []
    probe_x_g16: list[np.ndarray] = []
    probe_y_g16: list[int] = []
    tie_rng = np.random.default_rng(seed + 909)

    with net.eval_context():
        for ep in ev_eps:
            stream = str(ep["stream"])
            cue = str(ep["cue"])
            cue_pos = int(ep["cue_pos"])  # type: ignore[arg-type]
            gap = int(ep["gap"])  # type: ignore[arg-type]
            ids = net.codec.encode_ids(stream)
            tgt_id = net.codec.encode_ids(str(ep["target"]))[0]
            cue_tid = net.codec.encode_ids(cue)[0]

            net.reset_dynamics(reset_wm=True)
            seal = None
            for idx, tid in enumerate(ids):
                seal = net.run_frame_char(tid, add_noise=False, tie_rng=tie_rng)
                if idx < len(ids) - 1:
                    oracle_a = 1 if idx == cue_pos else 0
                    res = net.wm_gate_step(tid, seal.ctx_act, mode=mode, explore=False, oracle_action=oracle_a)
                    a = int(res["action"])
                    if idx == cue_pos:
                        cue_tot += 1
                        cue_writes += int(a == 1)
                        cos0_list.append(net.wm_latch_cos_to_char(cue_tid))
                    elif idx > cue_pos:
                        dist_tot += 1
                        dist_overwrites += int(a == 1)
            assert seal is not None
            hit = int((not seal.decode.is_zero) and seal.decode.token_id == tgt_id)
            gap_hits[gap].append(hit)
            if gap == 16:
                cos_gap16_list.append(net.wm_latch_cos_to_char(cue_tid))
                feat_probe = np.concatenate([seal.wm_act.detach().cpu().numpy(), seal.ctx_act.detach().cpu().numpy()[:128]])
                probe_x_g16.append(feat_probe)
                probe_y_g16.append(0 if str(ep["target"]) == "X" else 1)

    # Diagnostic-only linear probe (split half/half on gap=16 eval set)
    probe_acc = 0.5
    if len(probe_x_g16) >= 12:
        px = np.stack(probe_x_g16)
        py = np.array(probe_y_g16, dtype=np.int64)
        half = len(py) // 2
        pr = eval_ridge_probe(px[:half], py[:half], px[half:], py[half:], n_classes=2, l2=1.0)
        probe_acc = pr["test_acc"]

    acc_by_gap = {str(g): float(np.mean(gap_hits[g])) for g in CURRICULUM_GAPS}
    return {
        "regime": regime,
        "mode": mode,
        "seed": seed,
        "acc_by_gap": acc_by_gap,
        "acc_mean": float(np.mean(list(acc_by_gap.values()))),
        "gap_4": float(acc_by_gap["4"]),
        "gap_8": float(acc_by_gap["8"]),
        "gap_16": float(acc_by_gap["16"]),
        "cue_write_rate": cue_writes / max(1, cue_tot),
        "dist_overwrite_rate": dist_overwrites / max(1, dist_tot),
        "wm_cue_cos_0": float(np.mean(cos0_list)) if cos0_list else 0.0,
        "wm_cue_cos_16": float(np.mean(cos_gap16_list)) if cos_gap16_list else 0.0,
        "probe_acc_16": float(probe_acc),
    }


def run_entity_delay_mode(mode: str, seed: int, device: str) -> dict[str, object]:
    """Sub-benchmark 2B: real English entity retention across increasing filler delays."""
    rng = np.random.default_rng(seed + 1234)
    cfg = SynapGenesis044Config(
        seed=seed,
        device=device,
        pop_k=8,
        t_frame=8,
        use_out_homeo=True,
        eta_readout=0.28,
        eta_hidden=0.04,
        eta_wm_b=0.08,
        eta_gate=0.10,
        beta_ent=0.02,
        wm_feedback_mode=mode,
    )
    net = SynapGenesis044Substrate(cfg)
    if mode == "no_wm":
        net.wm_rec_enabled = False

    # Train balanced across all 4 entities & all 4 delays
    for _epoch in range(28):
        order = rng.permutation(len(ENTITIES) * len(ENTITY_DELAYS))
        for k in order:
            e_idx = int(k // len(ENTITY_DELAYS))
            d_idx = int(k % len(ENTITY_DELAYS))
            ent, color = ENTITIES[e_idx]
            _, tmpl, _ = ENTITY_DELAYS[d_idx]
            prompt = tmpl.format(e=ent)
            cue_pos = len(ent) - 1
            ids = net.codec.encode_ids(prompt)
            tgt_id = net.codec.encode_ids(color[0])[0]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for idx, tid in enumerate(ids):
                seal = net.run_frame_char(tid, add_noise=True)
                if idx < len(ids) - 1:
                    net.wm_gate_step(tid, seal.ctx_act, mode=mode, explore=True, oracle_action=(1 if idx == cue_pos else 0))
            assert seal is not None
            ok = (not seal.decode.is_zero) and seal.decode.token_id == tgt_id
            upd = net.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV)
            if mode == "pbwm_current":
                net.apply_gate_reward(1.0 if ok else -1.0)
            else:
                net.apply_wm_3factor_feedback(upd["delta_out_v"], mode=mode, reset_traces=True)  # type: ignore[arg-type]

    # Eval per delay (exact first color char; balanced 4-way => chance = 0.25)
    by_delay: dict[str, list[int]] = defaultdict(list)
    tie_rng = np.random.default_rng(seed + 777)
    with net.eval_context():
        for _rep in range(5):
            for ent, color in ENTITIES:
                for dname, tmpl, _gap in ENTITY_DELAYS:
                    prompt = tmpl.format(e=ent)
                    cue_pos = len(ent) - 1
                    ids = net.codec.encode_ids(prompt)
                    tgt_id = net.codec.encode_ids(color[0])[0]
                    net.reset_dynamics(reset_wm=True)
                    seal = None
                    for idx, tid in enumerate(ids):
                        seal = net.run_frame_char(tid, add_noise=False, tie_rng=tie_rng)
                        if idx < len(ids) - 1:
                            net.wm_gate_step(tid, seal.ctx_act, mode=mode, explore=False, oracle_action=(1 if idx == cue_pos else 0))
                    assert seal is not None
                    by_delay[dname].append(int((not seal.decode.is_zero) and seal.decode.token_id == tgt_id))

    acc_d = {dname: float(np.mean(by_delay[dname])) for dname, _, _ in ENTITY_DELAYS}
    return {"mode": mode, "seed": seed, "acc_by_delay": acc_d, "acc_mean": float(np.mean(list(acc_d.values())))}


def summarize_rows(rows: list[dict[str, object]]) -> dict[str, float]:
    def m(k: str) -> float:
        return float(np.mean([float(r[k]) for r in rows]))

    def sd(k: str) -> float:
        return float(np.std([float(r[k]) for r in rows]))

    return {
        "acc_mean": m("acc_mean"),
        "acc_std": sd("acc_mean"),
        "gap_4": m("gap_4"),
        "gap_8": m("gap_8"),
        "gap_16": m("gap_16"),
        "gap_16_std": sd("gap_16"),
        "cue_write_rate": m("cue_write_rate"),
        "dist_overwrite_rate": m("dist_overwrite_rate"),
        "wm_cue_cos_0": m("wm_cue_cos_0"),
        "wm_cue_cos_16": m("wm_cue_cos_16"),
        "probe_acc_16": m("probe_acc_16"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="301,302,303,304,305")
    parser.add_argument("--out", default=str(OUT_DIR / "p02_wm_results.json"))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    regime_modes = {
        "high_freq_cue": CORE_MODES,
        "low_freq_distractor": CORE_MODES,
        "equal_freq_competing": FULL_MODES,
        "role_swap": FULL_MODES,
    }

    raw_2a: dict[str, dict[str, list[dict[str, object]]]] = {}
    sum_2a: dict[str, dict[str, dict[str, float]]] = {}
    for regime, modes in regime_modes.items():
        raw_2a[regime] = {}
        sum_2a[regime] = {}
        print(f"\n=== P0-2A Regime: {regime} ({dev}) ===")
        for mode in modes:
            rows = [run_regime_mode(regime, mode, s, dev) for s in seeds]
            raw_2a[regime][mode] = rows
            sm = summarize_rows(rows)
            sum_2a[regime][mode] = sm
            print(
                f"  {mode:28s} | g4={sm['gap_4']:.3f} g8={sm['gap_8']:.3f} g16={sm['gap_16']:.3f}±{sm['gap_16_std']:.3f} "
                f"| cw={sm['cue_write_rate']:.2f} ov={sm['dist_overwrite_rate']:.2f} "
                f"cos0={sm['wm_cue_cos_0']:.2f} cos16={sm['wm_cue_cos_16']:.2f} prb={sm['probe_acc_16']:.2f}"
            )

    print(f"\n=== P0-2B Real English Entity Delay Ladder ({dev}) ===")
    raw_2b: dict[str, list[dict[str, object]]] = {}
    sum_2b: dict[str, dict[str, float]] = {}
    for mode in ENTITY_MODES:
        rows = [run_entity_delay_mode(mode, s, dev) for s in seeds]
        raw_2b[mode] = rows
        sm = {dname: float(np.mean([r["acc_by_delay"][dname] for r in rows])) for dname, _, _ in ENTITY_DELAYS}  # type: ignore[index]
        sm["acc_mean"] = float(np.mean([float(r["acc_mean"]) for r in rows]))
        sm["acc_std"] = float(np.std([float(r["acc_mean"]) for r in rows]))
        sum_2b[mode] = sm
        print(f"  {mode:20s} | d1={sm['d1']:.3f} d4={sm['d4']:.3f} d9={sm['d9']:.3f} d18={sm['d18']:.3f} | mean={sm['acc_mean']:.3f}")

    # 5-way failure isolation on equal_freq_competing & role_swap
    diag_5way = {}
    for reg in ("equal_freq_competing", "role_swap"):
        b = sum_2a[reg]["b_wm_3factor"]
        sh = sum_2a[reg]["time_shuffled_feedback"]
        idg = sum_2a[reg]["ideal_gate_diag"]
        diag_5way[reg] = diagnose_wm_5way(
            cue_write_cos_0=b["wm_cue_cos_0"],
            cue_cos_at_gap=b["wm_cue_cos_16"],
            probe_acc_at_gap=b["probe_acc_16"],
            auto_acc_at_gap=b["gap_16"],
            auto_acc_gap4=b["gap_4"],
            shuffled_fb_acc_at_gap=sh["gap_16"],
            ideal_gate_acc_at_gap=idg["gap_16"],
        )

    # BIO-0035 §3 Level D stopping gate
    auto_candidates = ("b_wm_3factor", "surprise_plus_learned", "pbwm_current")
    gate_checks = {}
    for reg in ("equal_freq_competing", "role_swap"):
        best_auto = max(sum_2a[reg][m]["gap_16"] for m in auto_candidates)
        fz = sum_2a[reg]["frozen_gate"]["gap_16"]
        nw = sum_2a[reg]["no_wm"]["gap_16"]
        gate_checks[reg] = {
            "best_auto_gap16": best_auto,
            "frozen_gap16": fz,
            "no_wm_gap16": nw,
            "passes_gate": bool(best_auto > 0.58 and best_auto >= fz + 0.05 and best_auto >= nw + 0.05),
        }
    pause_level_d = not all(v["passes_gate"] for v in gate_checks.values())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "P0-2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "summaries_2a": sum_2a,
        "summaries_2b": sum_2b,
        "diagnose_5way": diag_5way,
        "bio0035_stopping_gate": {"gate_checks": gate_checks, "pause_level_d": pause_level_d},
        "raw_2a": raw_2a,
        "raw_2b": raw_2b,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s) | pause_level_d={pause_level_d}")


if __name__ == "__main__":
    main()
