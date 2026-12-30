"""Bio 0.4.3 Stage P0-2: PBWM curriculum (gap=0->1->2->4->8->16) with 6 paired diagnostic groups."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio043 import Provenance, SynapGenesis043Config, SynapGenesis043Substrate

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.3" / "p02_pbwm_results.json"
SEEDS = [301, 302, 303, 304, 305]
DISTRACTORS = list("cdefghjkmnpq")
CURRICULUM_GAPS = [0, 1, 2, 4, 8, 16]
MODES = ["ideal_gate_diag", "random_gate", "frozen_gate", "autonomous_pbwm", "shuffled_reward_M", "no_wm"]


def build_curriculum(seed: int, eps_per_gap: int = 50, eval_per_gap: int = 20) -> tuple[list[tuple[str, str, int, str, int]], list[tuple[str, str, int, str, int]]]:
    rng = np.random.default_rng(seed + 404)
    tr = []
    for gap in CURRICULUM_GAPS:
        for _ in range(eps_per_gap):
            cue_pos = int(rng.integers(0, 4))
            cue = "A" if float(rng.random()) < 0.5 else "B"
            stream = "".join(rng.choice(DISTRACTORS, size=cue_pos)) + cue + "".join(rng.choice(DISTRACTORS, size=gap)) + "?"
            tr.append((stream, cue, cue_pos, "X" if cue == "A" else "Y", gap))
    ev = []
    for gap in CURRICULUM_GAPS:
        for _ in range(eval_per_gap):
            cue_pos = int(rng.integers(0, 4))
            cue = "A" if float(rng.random()) < 0.5 else "B"
            stream = "".join(rng.choice(DISTRACTORS, size=cue_pos)) + cue + "".join(rng.choice(DISTRACTORS, size=gap)) + "?"
            ev.append((stream, cue, cue_pos, "X" if cue == "A" else "Y", gap))
    return tr, ev


def apply_diag_gate(net: SynapGenesis043Substrate, tid: int, is_cue: bool) -> int:
    """DIAGNOSTIC-ONLY oracle upper bound (NEVER used in autonomous_pbwm!)."""
    if is_cue:
        net.wm_latch = (1.0 - net.cfg.alpha_wm_write) * net.wm_latch + net.cfg.alpha_wm_write * net.codec.encode_char_spike(tid, net.device)
        return 1
    net.wm_latch = net.cfg.rho_hold * net.wm_latch
    return 0


def run_mode(mode: str, seed: int, device: str) -> dict[str, object]:
    tr_eps, ev_eps = build_curriculum(seed)
    shuffle_rng = np.random.default_rng(seed + 808)
    rand_gate_rng = np.random.default_rng(seed + 606)

    cfg = SynapGenesis043Config(
        seed=seed,
        device=device,
        pop_k=8,
        t_frame=8,
        use_out_homeo=True,
        eta_readout=0.28,
        eta_hidden=0.04,
        eta_gate=0.10 if mode in ("autonomous_pbwm", "shuffled_reward_M") else 0.0,
        beta_ent=0.03 if mode in ("autonomous_pbwm", "shuffled_reward_M") else 0.0,
        use_salience_elig=True,
    )
    net = SynapGenesis043Substrate(cfg)
    if mode == "no_wm":
        net.wm_rec_enabled = False

    reward_hist: list[float] = []
    for stream, _cue, cue_pos, target, _gap in tr_eps:
        ids = net.codec.encode_ids(stream)
        tgt_id = net.codec.encode_ids(target)[0]
        net.reset_dynamics(reset_wm=True)
        seal = None
        for idx, tid in enumerate(ids):
            seal = net.run_frame_char(tid, add_noise=True)
            if idx < len(ids) - 1:
                if mode == "ideal_gate_diag":
                    apply_diag_gate(net, tid, is_cue=(idx == cue_pos))
                elif mode == "random_gate":
                    a = int(rand_gate_rng.integers(0, 4))
                    if a == 0: net.wm_latch = cfg.rho_hold * net.wm_latch
                    elif a == 1: net.wm_latch = (1.0 - cfg.alpha_wm_write) * net.wm_latch + cfg.alpha_wm_write * net.codec.encode_char_spike(tid, net.device)
                    elif a == 2: net.wm_latch = cfg.rho_clear * net.wm_latch
                    else: net.wm_latch = cfg.rho_neutral * net.wm_latch
                elif mode == "no_wm":
                    net.wm_latch.zero_()
                else:
                    net.autonomous_gate_step(tid, seal.ctx_act, explore=(mode != "frozen_gate"))
        assert seal is not None
        ok = (not seal.decode.is_zero) and seal.decode.token_id == tgt_id
        r = 1.0 if ok else -1.0
        reward_hist.append(r)
        net.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV)
        if mode == "autonomous_pbwm":
            net.apply_gate_reward(r)
        elif mode == "shuffled_reward_M":
            net.apply_gate_reward(float(reward_hist[int(shuffle_rng.integers(0, len(reward_hist)))]))
        else:
            net.e_gate.zero_(); net.e_b_gate.zero_(); net.e_critic.zero_(); net.e_b_critic.zero_()

    # Eval + detailed gate mechanics diagnostics
    gap_hits: dict[int, list[int]] = defaultdict(list)
    cue_writes = cue_tot = dist_overwrites = dist_tot = cf_ok = 0
    survival_steps: list[int] = []
    tie_rng = np.random.default_rng(seed + 909)

    with net.eval_context():
        for stream, cue, cue_pos, target, gap in ev_eps:
            ids = net.codec.encode_ids(stream)
            tgt_id = net.codec.encode_ids(target)[0]
            net.reset_dynamics(reset_wm=True)
            seal = None
            wrote_cue = False
            survived = 0
            for idx, tid in enumerate(ids):
                seal = net.run_frame_char(tid, add_noise=False, tie_rng=tie_rng)
                if idx < len(ids) - 1:
                    if mode == "ideal_gate_diag":
                        a = apply_diag_gate(net, tid, is_cue=(idx == cue_pos))
                    elif mode == "random_gate":
                        a = int(rand_gate_rng.integers(0, 4))
                        if a == 0: net.wm_latch = cfg.rho_hold * net.wm_latch
                        elif a == 1: net.wm_latch = (1.0 - cfg.alpha_wm_write) * net.wm_latch + cfg.alpha_wm_write * net.codec.encode_char_spike(tid, net.device)
                        elif a == 2: net.wm_latch = cfg.rho_clear * net.wm_latch
                        else: net.wm_latch = cfg.rho_neutral * net.wm_latch
                    elif mode == "no_wm":
                        a = 2
                    else:
                        a = int(net.autonomous_gate_step(tid, seal.ctx_act, explore=False)["action"])
                    if idx == cue_pos:
                        cue_tot += 1
                        if a == 1:
                            cue_writes += 1
                            wrote_cue = True
                    elif idx > cue_pos:
                        dist_tot += 1
                        if a == 1:
                            dist_overwrites += 1
                            wrote_cue = False
                        elif wrote_cue and a in (0, 3):
                            survived += 1
                        elif a == 2:
                            wrote_cue = False
            survival_steps.append(survived)
            assert seal is not None
            p1 = seal.decode.token_id
            gap_hits[gap].append(int((not seal.decode.is_zero) and p1 == tgt_id))

            # Counterfactual cue flip
            fcue = "B" if cue == "A" else "A"
            f_ids = net.codec.encode_ids(stream[:cue_pos] + fcue + stream[cue_pos + 1 :])
            f_tgt = net.codec.encode_ids("Y" if fcue == "B" else "X")[0]
            net.reset_dynamics(reset_wm=True)
            f_seal = None
            for idx, tid in enumerate(f_ids):
                f_seal = net.run_frame_char(tid, add_noise=False, tie_rng=tie_rng)
                if idx < len(f_ids) - 1:
                    if mode == "ideal_gate_diag":
                        apply_diag_gate(net, tid, is_cue=(idx == cue_pos))
                    elif mode == "random_gate":
                        pass
                    elif mode == "no_wm":
                        net.wm_latch.zero_()
                    else:
                        net.autonomous_gate_step(tid, f_seal.ctx_act, explore=False)
            assert f_seal is not None
            if (not seal.decode.is_zero) and (not f_seal.decode.is_zero) and p1 == tgt_id and f_seal.decode.token_id == f_tgt:
                cf_ok += 1

    acc_by_gap = {str(g): float(np.mean(gap_hits[g])) for g in CURRICULUM_GAPS}
    return {
        "mode": mode,
        "seed": seed,
        "acc_by_gap": acc_by_gap,
        "acc_mean": float(np.mean(list(acc_by_gap.values()))),
        "cue_write_rate": cue_writes / max(1, cue_tot),
        "distractor_overwrite_rate": dist_overwrites / max(1, dist_tot),
        "info_survival_steps": float(np.mean(survival_steps)),
        "cue_flip_cf_rate": cf_ok / len(ev_eps),
    }


def main() -> None:
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    dev_idx = 1 if device == "cuda:1" else 0
    torch.cuda.set_device(dev_idx)
    t0 = time.perf_counter()

    summaries: dict[str, dict[str, float]] = {}
    raw: dict[str, list[dict[str, object]]] = {}
    for mode in MODES:
        print(f"\n=== P0-2 Mode: {mode} ({device}) ===")
        rows = []
        for s in SEEDS:
            r = run_mode(mode, s, device)
            rows.append(r)
            abg = r["acc_by_gap"]
            print(
                f"  seed={s} | g0={abg['0']:.2f} g4={abg['4']:.2f} g16={abg['16']:.2f} "  # type: ignore[index]
                f"| mean={r['acc_mean']:.3f} | cw={r['cue_write_rate']:.2f} ov={r['distractor_overwrite_rate']:.2f} "
                f"surv={r['info_survival_steps']:.1f} cf={r['cue_flip_cf_rate']:.2f}"
            )
        raw[mode] = rows
        means = [float(r["acc_mean"]) for r in rows]
        summaries[mode] = {
            "acc_mean": float(np.mean(means)), "acc_std": float(np.std(means)),
            "gap_0": float(np.mean([r["acc_by_gap"]["0"] for r in rows])),  # type: ignore[index]
            "gap_16": float(np.mean([r["acc_by_gap"]["16"] for r in rows])),  # type: ignore[index]
            "cue_write_rate": float(np.mean([float(r["cue_write_rate"]) for r in rows])),
            "distractor_overwrite_rate": float(np.mean([float(r["distractor_overwrite_rate"]) for r in rows])),
            "info_survival_steps": float(np.mean([float(r["info_survival_steps"]) for r in rows])),
            "cue_flip_cf_rate": float(np.mean([float(r["cue_flip_cf_rate"]) for r in rows])),
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-2",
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
