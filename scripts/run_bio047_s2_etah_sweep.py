"""Bio 0.4.7 Stage 2A targeted eta_h sensitivity sweep (eta_h in {2.0, 5.0}) on post_curriculum [201..205].

Strictly saved separately from untuned s2_fast_binding_results.json (never overwrites baseline!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from run_bio047_s2_fast_binding import _eval_scenarios, _train_random_relation_curriculum
from synapflow_bio.bio047 import SynapGenesis047Config, SynapGenesis047Substrate, cluster_bootstrap_ci, generate_fast_binding_scenarios
from synapflow_bio.bio047.datasets import BIND_COLORS, UNSEEN_ENTITIES

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.7"

SWEEP_ARMS: list[tuple[str, str, str, bool, str]] = [
    ("delayed_c2o", "delayed", "c2o_only", False, "input_only"),
    ("delayed_rec_c2o", "delayed", "ctx_rec_plus_c2o", False, "input_only"),
    ("shuffled_pretrace", "shuffled_pretrace", "ctx_rec_plus_c2o", False, "input_only"),
    ("reset_before_query", "delayed", "ctx_rec_plus_c2o", True, "input_only"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    ap.add_argument("--eta-hs", type=float, nargs="+", default=[2.0, 5.0])
    ap.add_argument("--n-scenarios", type=int, default=200)
    ap.add_argument("--curriculum-episodes", type=int, default=240)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "s2_fast_binding_etah_sweep.json"))
    args = ap.parse_args()

    t0 = time.time()
    all_results: dict[str, object] = {}
    for eta_h in args.eta_hs:
        rows: list[dict[str, object]] = []
        for seed in args.seeds:
            cfg = SynapGenesis047Config(
                seed=seed, device=args.device, t_frame=12, bg_drive=0.0,
                use_pre_centered_elig=True, wm_policy_mode="no_wm",
                eta_h=float(eta_h), lam_z_fast=0.88, rho_h=0.96,
            )
            net = SynapGenesis047Substrate(cfg)
            _train_random_relation_curriculum(net, seed=seed, n_episodes=args.curriculum_episodes)
            scenarios = generate_fast_binding_scenarios(n_scenarios=args.n_scenarios, seed=4700 + seed, entities=UNSEEN_ENTITIES, colors=BIND_COLORS)
            base_snap = net.snapshot_full_state()
            base_scope = str(net.cfg.fast_hebbian_scope)
            for arm_name, mode, scope, reset_q, wp in SWEEP_ARMS:
                if net.cfg.fast_hebbian_scope != base_scope:
                    net.set_fast_hebbian_mode("off", scope=base_scope)
                net.restore_full_state(base_snap)
                r = _eval_scenarios(net, scenarios, arm_name, mode, scope, reset_q, wp, seed)
                r["eta_h"] = float(eta_h)
                r["seed"] = seed
                rows.append(r)
                print(
                    f"[eta_h={eta_h:.1f} s={seed} {arm_name:20s}] "
                    f"fv={r['full_vocab_exact_fc']:.3f} 2afc={r['strict_2afc_soft']:.3f} "
                    f"cf={r['counterfactual_flip_rate']:.3f} gen={r['full_attr_gen_exact']:.3f} "
                    f"h_rms={r['mean_h_rms']:.4f} {r['elapsed_sec']:.1f}s",
                    flush=True,
                )
        summary: dict[str, object] = {}
        for arm_name, _, _, _, _ in SWEEP_ARMS:
            ar = [r for r in rows if r["arm"] == arm_name]
            afcs = [float(r["strict_2afc_soft"]) for r in ar]  # type: ignore[arg-type]
            fvs = [float(r["full_vocab_exact_fc"]) for r in ar]  # type: ignore[arg-type]
            cfs = [float(r["counterfactual_flip_rate"]) for r in ar]  # type: ignore[arg-type]
            gens = [float(r["full_attr_gen_exact"]) for r in ar]  # type: ignore[arg-type]
            summary[arm_name] = {
                "n_seeds": len(ar),
                "strict_2afc_soft_mean": float(np.mean(afcs)),
                "strict_2afc_soft_ci95": cluster_bootstrap_ci(afcs),
                "full_vocab_exact_fc_mean": float(np.mean(fvs)),
                "counterfactual_flip_mean": float(np.mean(cfs)),
                "full_attr_gen_exact_mean": float(np.mean(gens)),
                "mean_h_rms": float(np.mean([float(r["mean_h_rms"]) for r in ar])),  # type: ignore[arg-type]
            }
        all_results[f"eta_h_{eta_h:.1f}"] = {"summary": summary, "rows": rows}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seeds": args.seeds, "eta_hs": args.eta_hs, "n_scenarios": args.n_scenarios, "elapsed_sec": float(time.time() - t0), "results": all_results}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
