"""Bio 0.4.7 Stage 2A (HIGHEST VALUE): 200-scenario balanced Fast Knowledge Binding (zero-shot vs post-curriculum unseen entities) with all 6 mandatory paired arms + write-phase ablation (BIO-0047 §1-2)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio047 import (
    Provenance,
    SynapGenesis047Config,
    SynapGenesis047Substrate,
    cluster_bootstrap_ci,
    generate_fast_binding_scenarios,
    make_pos_tie_rng,
    score_2afc_from_counts,
    wilson_ci,
)
from synapflow_bio.bio047.datasets import BIND_COLORS, TRAIN_ENTITIES, UNSEEN_ENTITIES

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.7"

# (arm_name, mode, scope, reset_before_query, write_phase)
ARMS: list[tuple[str, str, str, bool, str]] = [
    ("no_fast_memory", "off", "c2o_only", False, "input_only"),
    ("synchronous_c2o", "synchronous", "c2o_only", False, "input_only"),
    ("delayed_c2o", "delayed", "c2o_only", False, "input_only"),
    ("delayed_rec_c2o", "delayed", "ctx_rec_plus_c2o", False, "input_only"),
    ("shuffled_pretrace", "shuffled_pretrace", "ctx_rec_plus_c2o", False, "input_only"),
    ("reset_before_query", "delayed", "ctx_rec_plus_c2o", True, "input_only"),
    ("frozen_random_fast", "frozen_random", "ctx_rec_plus_c2o", False, "input_only"),
    ("delayed_rec_c2o_igen", "delayed", "ctx_rec_plus_c2o", False, "input_and_gen"),
    ("delayed_rec_c2o_fgen", "delayed", "ctx_rec_plus_c2o", False, "frozen_gen"),
]


def _train_random_relation_curriculum(net: SynapGenesis047Substrate, seed: int, n_episodes: int = 320) -> None:
    """Train W_long on randomized TRAIN_ENTITIES x BIND_COLORS syntax/relations (NO UNSEEN_ENTITIES ever seen!)."""
    rng = np.random.default_rng(seed + 777)
    for ei in range(n_episodes):
        e_idx = rng.choice(len(TRAIN_ENTITIES), size=2, replace=False)
        c_idx = rng.choice(len(BIND_COLORS), size=2, replace=False)
        ea, eb = TRAIN_ENTITIES[int(e_idx[0])], TRAIN_ENTITIES[int(e_idx[1])]
        ca, cb = BIND_COLORS[int(c_idx[0])], BIND_COLORS[int(c_idx[1])]
        q_ent, q_col = (ea, ca) if (ei % 2 == 0) else (eb, cb)
        text = f"{ea} is {ca}. {eb} is {cb}. {q_ent} is {q_col}."
        ids = net.codec.encode_ids(text, add_eos=True)
        # Update W_long strictly during curriculum; keep fast_h off so W_long learns syntax & baseline r_bar
        net.reset_dynamics(reset_wm=True, reset_fast=True)
        for pos in range(len(ids) - 1):
            seal = net.step_frame_with_wm(
                ids[pos], wm_policy_mode="no_wm", add_noise=True, explore=False,
                sample_idx=ei, step_idx=pos, allow_fast_write=False, freeze_r_bar_fast=False,
            )
            net.apply_synapgenesis_update(
                seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV,
                wm_policy_mode="no_wm", update_wm_gate=False,
            )
        # Keep baseline r_bar_fast aligned with curriculum firing stats
        net.r_bar_fast.copy_(net.r_bar)


def _eval_scenarios(
    net: SynapGenesis047Substrate,
    scenarios: list,
    arm_name: str,
    mode: str,
    scope: str,
    reset_before_query: bool,
    write_phase: str,
    seed: int,
) -> dict[str, object]:
    net.set_fast_hebbian_mode(mode, scope=scope, write_phase=write_phase)
    w_long_before = net.syn_w.clone()
    theta_before = net.theta.clone()
    rbar_before = net.r_bar.clone()

    t0 = time.time()
    if torch.cuda.is_available() and "cuda" in str(net.device):
        torch.cuda.reset_peak_memory_stats(net.device)

    full_vocab_hits = 0
    afc_hits_soft: list[float] = []
    afc_hits_bin: list[int] = []
    afc_margins: list[float] = []
    gen_exact_hits = 0
    pair_results: dict[int, dict[str, bool]] = {}
    by_kind: dict[str, list[float]] = {"standard": [], "swapped": [], "correction": [], "unrelated_ret": []}
    by_rec: dict[str, list[float]] = {"recent": [], "earlier": []}
    by_dist: dict[str, list[float]] = {"0": [], "4": [], "8": [], "16": []}
    h_rms_vals: list[float] = []
    h_max_vals: list[float] = []

    with net.eval_context():
        for sc in scenarios:
            net.reset_dynamics(reset_wm=True, reset_fast=True)
            # Split context into prefix statements + final query prompt "{q_ent} is "
            q_prompt = f"{sc.query_ent} is "
            assert sc.context_text.endswith(q_prompt)
            stmt_part = sc.context_text[: -len(q_prompt)]

            stmt_ids = net.codec.encode_ids(stmt_part)
            q_ids = net.codec.encode_ids(q_prompt)
            t_first = net.codec.tok_to_id[sc.query_first_char]
            t_foil = net.codec.tok_to_id[sc.foil_first_char]

            step_i = 0
            for tid in stmt_ids:
                net.step_frame_with_wm(
                    tid, wm_policy_mode="no_wm", add_noise=False, explore=False,
                    sample_idx=sc.scenario_id, step_idx=step_i,
                    allow_fast_write=True, is_gen_step=False, freeze_r_bar_fast=True,
                )
                step_i += 1

            if reset_before_query:
                net.reset_fast_memory(keep_frozen_random=True)

            seal = None
            for tid in q_ids:
                seal = net.step_frame_with_wm(
                    tid, wm_policy_mode="no_wm", add_noise=False, explore=False,
                    sample_idx=sc.scenario_id, step_idx=step_i,
                    allow_fast_write=(not reset_before_query), is_gen_step=False, freeze_r_bar_fast=True,
                )
                step_i += 1
            assert seal is not None

            fv_ok = int((not seal.decode.is_zero) and seal.decode.token_id == t_first)
            full_vocab_hits += fv_ok

            rng_tie = make_pos_tie_rng(seed + 999, sc.scenario_id, 0)
            r2 = score_2afc_from_counts(seal.tok_counts, id_target=t_first, id_foil=t_foil, tie_rng=rng_tie)
            afc_soft = float(r2["soft_acc"])  # type: ignore[arg-type]
            afc_ok = int(bool(r2["correct"]))
            afc_hits_soft.append(afc_soft)
            afc_hits_bin.append(afc_ok)
            afc_margins.append(float(r2["margin"]))  # type: ignore[arg-type]

            by_kind[sc.kind].append(afc_soft)
            by_rec["recent" if sc.query_is_recent else "earlier"].append(afc_soft)
            by_dist[str(sc.distractor_len)].append(afc_soft)
            if sc.kind in ("standard", "swapped"):
                pair_results.setdefault(sc.pair_id, {})[sc.kind] = bool(r2["correct"] and not r2["is_tie"])

            # Full attribute generation (continue autonomously from current live state + H_fast)
            snap_sc = net.snapshot_full_state()
            gen_ids: list[int] = []
            cur_seal = seal
            stop_reason = "hard_cutoff"
            for gi in range(len(sc.expected_suffix) + 4):
                dec = cur_seal.decode
                if dec.is_zero:
                    stop_reason = "silent"
                    break
                if dec.token_id == net.codec.eos_id:
                    stop_reason = "eos"
                    break
                gen_ids.append(dec.token_id)
                cur_seal = net.step_frame_with_wm(
                    dec.token_id, wm_policy_mode="no_wm", add_noise=False, explore=False,
                    sample_idx=sc.scenario_id, step_idx=step_i + gi,
                    allow_fast_write=True, is_gen_step=True, freeze_r_bar_fast=True,
                )
            gen_txt = net.codec.decode_ids(gen_ids, stop_at_eos=True)
            gen_exact_hits += int(gen_txt == sc.expected_suffix and stop_reason in ("eos", "hard_cutoff"))
            net.restore_full_state(snap_sc)

            if net.fast_h.numel() > 0:
                h_rms_vals.append(float(torch.sqrt((net.fast_h * net.fast_h).mean()).item()))
                h_max_vals.append(float(net.fast_h.abs().max().item()))

        budget = net.fast_memory_budget_report()

    # Verify strict W_long, theta, and r_bar immutability
    w_drift = float(torch.linalg.vector_norm(net.syn_w - w_long_before).item())
    th_drift = float(torch.linalg.vector_norm(net.theta - theta_before).item())
    rb_drift = float(torch.linalg.vector_norm(net.r_bar - rbar_before).item())
    assert w_drift == 0.0 and th_drift == 0.0 and rb_drift == 0.0, f"Immutability violated: w={w_drift}, th={th_drift}, rb={rb_drift}"

    cf_pairs = [v for v in pair_results.values() if "standard" in v and "swapped" in v]
    cf_both_right = sum(1 for v in cf_pairs if v["standard"] and v["swapped"])
    n = len(scenarios)
    peak_vram = int(torch.cuda.max_memory_allocated(net.device)) if (torch.cuda.is_available() and "cuda" in str(net.device)) else 0

    return {
        "arm": arm_name, "mode": mode, "scope": scope, "write_phase": write_phase, "reset_before_query": reset_before_query,
        "n_scenarios": n,
        "full_vocab_exact_fc": float(full_vocab_hits / n),
        "full_vocab_exact_ci95": wilson_ci(full_vocab_hits, n),
        "strict_2afc_soft": float(np.mean(afc_hits_soft)),
        "strict_2afc_bin": float(np.mean(afc_hits_bin)),
        "strict_2afc_ci95": wilson_ci(sum(afc_hits_bin), n),
        "strict_2afc_margin_mean": float(np.mean(afc_margins)),
        "full_attr_gen_exact": float(gen_exact_hits / n),
        "counterfactual_flip_rate": float(cf_both_right / max(1, len(cf_pairs))),
        "cf_pairs_total": len(cf_pairs),
        "by_kind_2afc": {k: float(np.mean(v)) if v else None for k, v in by_kind.items()},
        "by_recency_2afc": {k: float(np.mean(v)) if v else None for k, v in by_rec.items()},
        "by_distractor_2afc": {k: float(np.mean(v)) if v else None for k, v in by_dist.items()},
        "mean_h_rms": float(np.mean(h_rms_vals)) if h_rms_vals else 0.0,
        "mean_h_max_abs": float(np.mean(h_max_vals)) if h_max_vals else 0.0,
        "budget": budget,
        "w_long_drift_l2": w_drift,
        "elapsed_sec": float(time.time() - t0),
        "peak_vram_bytes": peak_vram,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    ap.add_argument("--n-scenarios", type=int, default=200)
    ap.add_argument("--curriculum-episodes", type=int, default=240)
    ap.add_argument("--eta-h", type=float, default=0.45)
    ap.add_argument("--lam-z-fast", type=float, default=0.88)
    ap.add_argument("--rho-h", type=float, default=0.96)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--regime", type=str, default="both", choices=["both", "zero_shot", "post_curriculum"])
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "s2_fast_binding_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    regimes = ["zero_shot", "post_curriculum"] if args.regime == "both" else [args.regime]
    results: dict[str, dict[str, object]] = {}

    for regime in regimes:
        rows: list[dict[str, object]] = []
        for seed in args.seeds:
            cfg = SynapGenesis047Config(
                seed=seed, device=args.device, t_frame=12, bg_drive=0.0,
                use_pre_centered_elig=True, wm_policy_mode="no_wm",
                eta_h=args.eta_h, lam_z_fast=args.lam_z_fast, rho_h=args.rho_h,
            )
            net = SynapGenesis047Substrate(cfg)
            if regime == "post_curriculum":
                _train_random_relation_curriculum(net, seed=seed, n_episodes=args.curriculum_episodes)
            # Build unseen-entity 200-scenario suite deterministic per seed
            scenarios = generate_fast_binding_scenarios(n_scenarios=args.n_scenarios, seed=4700 + seed, entities=UNSEEN_ENTITIES, colors=BIND_COLORS)
            base_snap = net.snapshot_full_state()
            for arm_name, mode, scope, reset_q, wp in ARMS:
                net.restore_full_state(base_snap)
                r = _eval_scenarios(net, scenarios, arm_name, mode, scope, reset_q, wp, seed)
                r["regime"] = regime
                r["seed"] = seed
                rows.append(r)
                print(
                    f"[{regime:15s} s={seed} {arm_name:20s}] "
                    f"fv={r['full_vocab_exact_fc']:.3f} 2afc={r['strict_2afc_soft']:.3f} "
                    f"cf_flip={r['counterfactual_flip_rate']:.3f} gen={r['full_attr_gen_exact']:.3f} "
                    f"n_fast={r['budget']['n_fast_synapses']} h_rms={r['mean_h_rms']:.4f} {r['elapsed_sec']:.1f}s",  # type: ignore[index]
                    flush=True,
                )

        summary: dict[str, dict[str, object]] = {}
        for arm_name, _, _, _, _ in ARMS:
            arows = [r for r in rows if r["arm"] == arm_name]
            afcs = [float(r["strict_2afc_soft"]) for r in arows]  # type: ignore[arg-type]
            fvs = [float(r["full_vocab_exact_fc"]) for r in arows]  # type: ignore[arg-type]
            cfs = [float(r["counterfactual_flip_rate"]) for r in arows]  # type: ignore[arg-type]
            gens = [float(r["full_attr_gen_exact"]) for r in arows]  # type: ignore[arg-type]
            summary[arm_name] = {
                "n_seeds": len(arows),
                "strict_2afc_soft_mean": float(np.mean(afcs)),
                "strict_2afc_soft_ci95": cluster_bootstrap_ci(afcs),
                "full_vocab_exact_fc_mean": float(np.mean(fvs)),
                "counterfactual_flip_mean": float(np.mean(cfs)),
                "full_attr_gen_exact_mean": float(np.mean(gens)),
                "by_recency_recent": float(np.mean([r["by_recency_2afc"]["recent"] for r in arows])),  # type: ignore[index]
                "by_recency_earlier": float(np.mean([r["by_recency_2afc"]["earlier"] for r in arows])),  # type: ignore[index]
                "by_dist_0": float(np.mean([r["by_distractor_2afc"]["0"] for r in arows])),  # type: ignore[index]
                "by_dist_4": float(np.mean([r["by_distractor_2afc"]["4"] for r in arows])),  # type: ignore[index]
                "by_dist_8": float(np.mean([r["by_distractor_2afc"]["8"] for r in arows])),  # type: ignore[index]
                "by_dist_16": float(np.mean([r["by_distractor_2afc"]["16"] for r in arows])),  # type: ignore[index]
                "by_kind_correction": float(np.mean([r["by_kind_2afc"]["correction"] for r in arows])),  # type: ignore[index]
                "by_kind_unrelated_ret": float(np.mean([r["by_kind_2afc"]["unrelated_ret"] for r in arows])),  # type: ignore[index]
                "n_fast_synapses": int(arows[0]["budget"]["n_fast_synapses"]),  # type: ignore[index]
                "extra_vram_bytes": int(arows[0]["budget"]["extra_vram_bytes"]),  # type: ignore[index]
                "mean_h_rms": float(np.mean([r["mean_h_rms"] for r in arows])),  # type: ignore[arg-type]
                "mean_elapsed_sec": float(np.mean([r["elapsed_sec"] for r in arows])),  # type: ignore[arg-type]
                "max_peak_vram_bytes": int(max(int(r["peak_vram_bytes"]) for r in arows)),  # type: ignore[arg-type]
            }
        # Explicit reset degradation relative to delayed_rec_c2o
        if "delayed_rec_c2o" in summary and "reset_before_query" in summary:
            summary["reset_before_query"]["reset_degradation_2afc"] = float(
                summary["delayed_rec_c2o"]["strict_2afc_soft_mean"] - summary["reset_before_query"]["strict_2afc_soft_mean"]  # type: ignore[operator]
            )
        results[regime] = {"summary": summary, "rows": rows}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seeds": args.seeds, "n_scenarios": args.n_scenarios,
        "hyperparams": {"eta_h": args.eta_h, "lam_z_fast": args.lam_z_fast, "rho_h": args.rho_h, "curriculum_episodes": args.curriculum_episodes},
        "elapsed_sec": float(time.time() - t0),
        "regimes": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
