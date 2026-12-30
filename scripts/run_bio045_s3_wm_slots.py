"""Bio 0.4.5 Stage 3: Continuous soft-leak gate, 5-way slot capacity fairness, and in-context fast binding exploration (Dev Seeds [201..205])."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio045 import (
    Provenance,
    SynapGenesis045Config,
    SynapGenesis045Substrate,
    cluster_bootstrap_ci,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.5"
DISTRACTORS = list("efghjkmnpq")
TARGET_INTERVENING = [0, 4, 8, 16]

GATE_MODES = [
    "soft_gated_decay",
    "soft_fixed_decay",
    "soft_scalar_rpe",
    "soft_frozen_gate",
    "soft_time_shuffled_fb",
    "soft_zero_fb",
    "discrete_4act_pbwm",
    "discrete_4act_random",
    "ideal_gate_diag",
    "no_wm",
]
SLOT_ARCHS = [
    "shared_1x128",
    "single_1x512",
    "indep_4x128",
    "indep_4x128_comp_write",
    "indep_4x128_comp_read",
]
# Four DISTINCT initial chars r/b/y/p (fixing P0-D green/gray collision!)
ENTITIES_DISTINCT = [("cat", "red"), ("dog", "blue"), ("bird", "yellow"), ("fish", "pink")]
ENTITY_DELAYS = [("d1", "{e} "), ("d4", "{e} is "), ("d9", "{e} is very "), ("d18", "{e} is actually very ")]


def make_episode(regime: str, intervening: int, rng: np.random.Generator) -> dict[str, object]:
    """Construct episode with EXACT intervening_characters = len(stream) - 2 - cue_pos."""
    if regime == "equal_freq_competing":
        cue = "A" if float(rng.random()) < 0.5 else "B"
        dist_tok = "C" if float(rng.random()) < 0.5 else "D"
        tgt = "X" if cue == "A" else "Y"
        if intervening == 0:
            stream = cue + "?"
            cue_pos = 0
        else:
            pos_list = list(rng.choice(DISTRACTORS, size=intervening))
            d_i = int(rng.integers(0, intervening))
            pos_list[d_i] = dist_tok
            stream = cue + "".join(pos_list) + "?"
            cue_pos = 0
    else:
        # role_swap: observable '#' (A/B cue) vs '$' (C/D cue)
        mode_tok = "#" if float(rng.random()) < 0.5 else "$"
        ab = "A" if float(rng.random()) < 0.5 else "B"
        cd = "C" if float(rng.random()) < 0.5 else "D"
        cue = ab if mode_tok == "#" else cd
        other = cd if mode_tok == "#" else ab
        tgt = "X" if cue in ("A", "C") else "Y"
        if intervening == 0:
            stream = mode_tok + cue + "?"
            cue_pos = 1
        else:
            pos_list = list(rng.choice(DISTRACTORS, size=intervening))
            d_i = int(rng.integers(0, intervening))
            pos_list[d_i] = other
            stream = mode_tok + cue + "".join(pos_list) + "?"
            cue_pos = 1
    q_dist = len(stream) - 1 - cue_pos
    n_interv = len(stream) - 2 - cue_pos
    assert n_interv == intervening, f"{n_interv} != {intervening}"
    return {"stream": stream, "cue": cue, "cue_pos": cue_pos, "target": tgt, "query_distance": q_dist, "intervening_characters": n_interv}


def run_wm_mode(regime: str, wm_mode: str, wm_arch: str, seed: int, device: str, eps_per_gap: int = 36, eval_per_gap: int = 20) -> dict[str, object]:
    rng = np.random.default_rng(seed + 404)
    tr_eps = [make_episode(regime, g, rng) for g in TARGET_INTERVENING for _ in range(eps_per_gap)]
    ev_eps = [make_episode(regime, g, rng) for g in TARGET_INTERVENING for _ in range(eval_per_gap)]

    cfg = SynapGenesis045Config(seed=seed, device=device, t_frame=8, bg_drive=0.0, wm_arch=wm_arch, wm_mode=wm_mode, eta_wm_soft=0.08, eta_readout=0.28, eta_hidden=0.04)
    net = SynapGenesis045Substrate(cfg)
    budget = net.parameter_budget_report()

    for ei, ep in enumerate(tr_eps):
        ids = net.codec.encode_ids(str(ep["stream"]))
        tgt_id = net.codec.encode_ids(str(ep["target"]))[0]
        cue_pos = int(ep["cue_pos"])  # type: ignore[arg-type]
        net.reset_dynamics(reset_wm=True)
        seal = None
        for idx, tid in enumerate(ids):
            ora = 1 if idx == cue_pos else 0
            seal = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=True, explore=True, oracle_action=ora, sample_idx=ei, step_idx=idx)
        assert seal is not None
        net.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV, wm_mode=wm_mode, update_wm_gate=True, reset_wm_traces=True)

    # Eval + single-slot clear & swap counterfactuals (for 4-slot architectures)
    hits_by_g: dict[int, list[int]] = defaultdict(list)
    clear_hits = 0
    swap_hits = 0
    tot_ev = 0
    slot_coss: list[float] = []
    with net.eval_context():
        net.reset_wm_telemetry()
        for ei, ep in enumerate(ev_eps):
            ids = net.codec.encode_ids(str(ep["stream"]))
            tgt_id = net.codec.encode_ids(str(ep["target"]))[0]
            cue_pos = int(ep["cue_pos"])  # type: ignore[arg-type]
            g_i = int(ep["intervening_characters"])  # type: ignore[arg-type]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for idx, tid in enumerate(ids):
                ora = 1 if idx == cue_pos else 0
                seal = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=False, explore=False, oracle_action=ora, sample_idx=ei, step_idx=idx)
                if idx == len(ids) - 2 and g_i == 16:
                    slot_coss.append(float(net.slot_diagnostics()["pairwise_slot_cos"]))  # type: ignore[arg-type]
            assert seal is not None
            ok = int((not seal.decode.is_zero) and seal.decode.token_id == tgt_id)
            hits_by_g[g_i].append(ok)
            tot_ev += 1

            # Counterfactual single-slot clear (slot 0) and swap (0 <-> 1) on gap=16
            if g_i == 16 and net.wm_n_state_slots >= 2:
                net.reset_dynamics(reset_wm=True)
                s_clr = None
                for idx, tid in enumerate(ids):
                    if idx == len(ids) - 1:
                        net.clear_wm_slot(0)
                    s_clr = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=False, explore=False, oracle_action=(1 if idx == cue_pos else 0), sample_idx=ei, step_idx=idx)
                assert s_clr is not None
                clear_hits += int((not s_clr.decode.is_zero) and s_clr.decode.token_id == tgt_id)

                net.reset_dynamics(reset_wm=True)
                s_swp = None
                for idx, tid in enumerate(ids):
                    if idx == len(ids) - 1:
                        net.swap_wm_slots(0, 1)
                    s_swp = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=False, explore=False, oracle_action=(1 if idx == cue_pos else 0), sample_idx=ei, step_idx=idx)
                assert s_swp is not None
                swap_hits += int((not s_swp.decode.is_zero) and s_swp.decode.token_id == tgt_id)

        sdiag = net.slot_diagnostics()

    n_g16 = max(1, len(hits_by_g[16]))
    return {
        "regime": regime, "wm_mode": wm_mode, "wm_arch": wm_arch, "seed": seed,
        "acc_by_intervening": {str(g): float(np.mean(hits_by_g[g])) for g in TARGET_INTERVENING},
        "gap_16": float(np.mean(hits_by_g[16])),
        "query_dist_16": int(ev_eps[-1]["query_distance"]),  # type: ignore[arg-type]
        "clear_slot0_acc_16": float(clear_hits / n_g16) if net.wm_n_state_slots >= 2 else None,
        "swap_01_acc_16": float(swap_hits / n_g16) if net.wm_n_state_slots >= 2 else None,
        "pairwise_slot_cos_16": float(np.mean(slot_coss)) if slot_coss else 1.0,
        "slot_diag": sdiag,
        "budget": budget,
    }


def run_entity_distinct(wm_mode: str, seed: int, device: str) -> dict[str, object]:
    """Distinct-initial 4-entity delay ladder (r/b/y/p -> chance 0.25)."""
    rng = np.random.default_rng(seed + 1234)
    cfg = SynapGenesis045Config(seed=seed, device=device, t_frame=8, bg_drive=0.0, wm_arch="indep_4x128", wm_mode=wm_mode, eta_readout=0.28, eta_hidden=0.04)
    net = SynapGenesis045Substrate(cfg)
    for ep in range(28):
        for k in rng.permutation(len(ENTITIES_DISTINCT) * len(ENTITY_DELAYS)):
            ent, color = ENTITIES_DISTINCT[int(k // len(ENTITY_DELAYS))]
            _, tmpl = ENTITY_DELAYS[int(k % len(ENTITY_DELAYS))]
            prompt = tmpl.format(e=ent)
            cue_pos = len(ent) - 1
            ids = net.codec.encode_ids(prompt)
            tgt_id = net.codec.encode_ids(color[0])[0]
            net.reset_dynamics(reset_wm=True)
            seal = None
            for idx, tid in enumerate(ids):
                seal = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=True, explore=True, oracle_action=(1 if idx == cue_pos else 0), sample_idx=ep * 20 + int(k), step_idx=idx)
            assert seal is not None
            net.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV, wm_mode=wm_mode, reset_wm_traces=True)
    by_d: dict[str, list[int]] = defaultdict(list)
    with net.eval_context():
        for rep in range(5):
            for ei, (ent, color) in enumerate(ENTITIES_DISTINCT):
                for di, (dn, tmpl) in enumerate(ENTITY_DELAYS):
                    prompt = tmpl.format(e=ent)
                    ids = net.codec.encode_ids(prompt)
                    tgt_id = net.codec.encode_ids(color[0])[0]
                    net.reset_dynamics(reset_wm=True)
                    seal = None
                    for idx, tid in enumerate(ids):
                        seal = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=False, explore=False, oracle_action=(1 if idx == len(ent) - 1 else 0), sample_idx=rep * 20 + ei * 4 + di, step_idx=idx)
                    assert seal is not None
                    by_d[dn].append(int((not seal.decode.is_zero) and seal.decode.token_id == tgt_id))
    return {"mode": wm_mode, "seed": seed, "acc_by_delay": {dn: float(np.mean(by_d[dn])) for dn, _ in ENTITY_DELAYS}}


def run_fast_binding_exploration(wm_mode: str, seed: int, device: str) -> dict[str, object]:
    """BIO-0039 §4 exploratory frozen-weight in-context binding test (single-char color r/b)."""
    rng = np.random.default_rng(seed + 5150)
    ents = ["Dax", "Niv"]
    colors = ["red", "blue"]
    cfg = SynapGenesis045Config(seed=seed, device=device, t_frame=8, bg_drive=0.0, wm_arch="indep_4x128_comp_write", wm_mode=wm_mode)
    net = SynapGenesis045Substrate(cfg)

    def make_pair() -> tuple[str, str]:
        c_ord = rng.permutation(2)
        e_ord = rng.permutation(2)
        f0 = f"{ents[e_ord[0]]} is {colors[c_ord[e_ord[0]]]}. "
        f1 = f"{ents[e_ord[1]]} is {colors[c_ord[e_ord[1]]]}. "
        q_e = int(rng.integers(0, 2))
        prompt = f0 + f1 + f"What color is {ents[q_e]}? "
        return prompt, colors[c_ord[q_e]][0]

    for ep in range(60):
        prompt, tgt_c = make_pair()
        ids = net.codec.encode_ids(prompt)
        tgt_id = net.codec.encode_ids(tgt_c)[0]
        net.reset_dynamics(reset_wm=True)
        seal = None
        for idx, tid in enumerate(ids):
            seal = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=True, explore=True, sample_idx=ep, step_idx=idx)
        assert seal is not None
        net.apply_synapgenesis_update(seal, tgt_id, mode="hybrid", provenance=Provenance.REAL_ENV, wm_mode=wm_mode, reset_wm_traces=True)

    # Test with weights FROZEN (EVAL) on randomized & swapped bindings
    hits, hits_nowm = 0, 0
    n_test = 30
    with net.eval_context():
        for ti in range(n_test):
            prompt, tgt_c = make_pair()
            ids = net.codec.encode_ids(prompt)
            tgt_id = net.codec.encode_ids(tgt_c)[0]
            net.reset_dynamics(reset_wm=True)
            s_on = None
            for idx, tid in enumerate(ids):
                s_on = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=False, explore=False, sample_idx=ti, step_idx=idx)
            assert s_on is not None
            hits += int((not s_on.decode.is_zero) and s_on.decode.token_id == tgt_id)

            net.reset_dynamics(reset_wm=True)
            s_off = None
            for idx, tid in enumerate(ids):
                s_off = net.step_frame_with_wm(tid, wm_mode="no_wm", add_noise=False, explore=False, sample_idx=ti, step_idx=idx)
            assert s_off is not None
            hits_nowm += int((not s_off.decode.is_zero) and s_off.decode.token_id == tgt_id)
    return {"mode": wm_mode, "seed": seed, "acc_frozen_weights": float(hits / n_test), "acc_no_wm": float(hits_nowm / n_test), "chance": 0.5}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="201,202,203,204,205")
    parser.add_argument("--out", default=str(OUT_DIR / "s3_wm_slots_results.json"))
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    # 3A: Gating learning rules on indep_4x128 across equal_freq_competing & role_swap
    raw_3a, sum_3a = {}, {}
    for reg in ("equal_freq_competing", "role_swap"):
        raw_3a[reg], sum_3a[reg] = {}, {}
        print(f"\n=== Stage 3A: {reg} ({dev}) ===")
        for m in GATE_MODES:
            rows = [run_wm_mode(reg, m, "indep_4x128", s, dev) for s in seeds]
            raw_3a[reg][m] = rows
            g16s = [float(r["gap_16"]) for r in rows]
            sm = {
                "g4": float(np.mean([r["acc_by_intervening"]["4"] for r in rows])),  # type: ignore[index]
                "g8": float(np.mean([r["acc_by_intervening"]["8"] for r in rows])),  # type: ignore[index]
                "g16": float(np.mean(g16s)), "g16_std": float(np.std(g16s)),
                "g16_ci": cluster_bootstrap_ci(g16s),
                "pairwise_slot_cos": float(np.mean([float(r["pairwise_slot_cos_16"]) for r in rows])),
                "mean_write_ent": float(np.mean([float(r["slot_diag"]["mean_write_entropy"]) for r in rows])),  # type: ignore[index]
            }
            sum_3a[reg][m] = sm
            print(f"  {m:24s} | g4={sm['g4']:.3f} g8={sm['g8']:.3f} g16={sm['g16']:.3f}±{sm['g16_std']:.3f} | scos={sm['pairwise_slot_cos']:.2f} went={sm['mean_write_ent']:.2f}")

    # 3B: 5-way slot architecture fairness ablation (soft_gated_decay)
    print(f"\n=== Stage 3B: Slot Architecture Fairness ({dev}) ===")
    raw_3b, sum_3b = {}, {}
    for arch in SLOT_ARCHS:
        rows = [run_wm_mode("equal_freq_competing", "soft_gated_decay", arch, s, dev) for s in seeds]
        raw_3b[arch] = rows
        g16s = [float(r["gap_16"]) for r in rows]
        clr = [r["clear_slot0_acc_16"] for r in rows if r["clear_slot0_acc_16"] is not None]
        swp = [r["swap_01_acc_16"] for r in rows if r["swap_01_acc_16"] is not None]
        sm = {
            "g16": float(np.mean(g16s)), "g16_std": float(np.std(g16s)),
            "clear_slot0_acc_16": float(np.mean(clr)) if clr else None,
            "swap_01_acc_16": float(np.mean(swp)) if swp else None,
            "pairwise_slot_cos": float(np.mean([float(r["pairwise_slot_cos_16"]) for r in rows])),
            "mean_write_ent": float(np.mean([float(r["slot_diag"]["mean_write_entropy"]) for r in rows])),  # type: ignore[index]
            "budget": rows[0]["budget"],
        }
        sum_3b[arch] = sm
        print(f"  {arch:24s} | dim={sm['budget']['wm_state_floats']:3d} trP={sm['budget']['wm_trainable_params']:5d} | g16={sm['g16']:.3f} clr={sm['clear_slot0_acc_16']} swp={sm['swap_01_acc_16']} scos={sm['pairwise_slot_cos']:.2f}")  # type: ignore[index]

    # 3C: Distinct-initial English entity delay ladder (r/b/y/p) & Fast-binding exploration
    print(f"\n=== Stage 3C: Distinct-Initial Ladder & Fast Binding ({dev}) ===")
    raw_ent, sum_ent = {}, {}
    for m in ("soft_gated_decay", "soft_frozen_gate", "ideal_gate_diag", "no_wm"):
        rows = [run_entity_distinct(m, s, dev) for s in seeds]
        raw_ent[m] = rows
        sm = {dn: float(np.mean([r["acc_by_delay"][dn] for r in rows])) for dn, _ in ENTITY_DELAYS}  # type: ignore[index]
        sum_ent[m] = sm
        print(f"  ENT {m:20s} | d1={sm['d1']:.3f} d4={sm['d4']:.3f} d9={sm['d9']:.3f} d18={sm['d18']:.3f}")

    fb_rows = [run_fast_binding_exploration("soft_gated_decay", s, dev) for s in seeds]
    fb_sum = {
        "acc_frozen_weights": float(np.mean([float(r["acc_frozen_weights"]) for r in fb_rows])),
        "acc_no_wm": float(np.mean([float(r["acc_no_wm"]) for r in fb_rows])),
        "chance": 0.5,
    }
    print(f"  FAST_BINDING (frozen w) | soft_gated_decay={fb_sum['acc_frozen_weights']:.3f} vs no_wm={fb_sum['acc_no_wm']:.3f}")

    # Level_D_formal gate check (BIO-0039 §2)
    auto_cands = ("soft_gated_decay", "soft_fixed_decay", "soft_scalar_rpe", "discrete_4act_pbwm")
    gate_checks = {}
    for reg in ("equal_freq_competing", "role_swap"):
        best_a = max(sum_3a[reg][m]["g16"] for m in auto_cands)
        fz = sum_3a[reg]["soft_frozen_gate"]["g16"]
        nw = sum_3a[reg]["no_wm"]["g16"]
        gate_checks[reg] = {"best_auto_g16": best_a, "frozen_g16": fz, "no_wm_g16": nw, "pass": bool(best_a > 0.62 and best_a >= fz + 0.05 and best_a >= nw + 0.05)}
    level_d_formal_pass = all(v["pass"] for v in gate_checks.values())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S3_wm_slots",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds, "elapsed_s": float(time.perf_counter() - t0),
        "summaries_3a": sum_3a, "summaries_3b": sum_3b,
        "summaries_distinct_entity": sum_ent, "fast_binding_exploration": {"summary": fb_sum, "raw": fb_rows},
        "level_d_formal_gate": {"checks": gate_checks, "level_d_formal_pass": level_d_formal_pass},
        "raw_3a": raw_3a, "raw_3b": raw_3b, "raw_distinct_entity": raw_ent,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s) | level_d_formal_pass={level_d_formal_pass}")


if __name__ == "__main__":
    main()
