"""Bio 0.4.7 Stage 2B: Entity bifurcation diagnostics, TRUE causal P_ctx live-state swap, balanced 4-char attributes (cyan/gold/plum/mint), and 4-arm Binding vs Scheduled Local Rollout (BIO-0047 §3)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio047 import (
    LEVEL_D_BAL_ITEMS,
    LEVELS_047,
    Provenance,
    SynapGenesis047Config,
    SynapGenesis047Substrate,
    cluster_bootstrap_ci,
    eval_ridge_probe,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.7"

# (arm_name, fast_mode, fast_scope, rollout_prob)
FOUR_ARMS: list[tuple[str, str, str, float]] = [
    ("preT_no_wm", "off", "c2o_only", 0.0),
    ("fast_hebbian_only", "delayed", "ctx_rec_plus_c2o", 0.0),
    ("scheduled_rollout_only", "off", "c2o_only", 0.35),
    ("combined", "delayed", "ctx_rec_plus_c2o", 0.35),
]


def _train_items(
    net: SynapGenesis047Substrate,
    items: list[tuple[str, str]],
    epochs: int,
    seed: int,
    rollout_prob: float = 0.0,
) -> None:
    """Train with optional Scheduled Local Rollout (zero BPTT: local frame-by-frame target error only)."""
    rng = np.random.default_rng(seed + 42)
    for ep in range(epochs):
        # Gradually ramp scheduled rollout after warmup epochs
        eff_p = rollout_prob * min(1.0, max(0.0, (ep - epochs * 0.25) / max(1.0, epochs * 0.50)))
        for idx in rng.permutation(len(items)):
            pfx, sfx = items[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            bifur_pos = len(pfx) - 1
            net.reset_dynamics(reset_wm=True, reset_fast=True)
            prev_pred_id: int | None = None
            for pos in range(len(ids) - 1):
                use_in = ids[pos]
                if pos > bifur_pos and prev_pred_id is not None and prev_pred_id >= 0 and eff_p > 0.0:
                    if float(rng.random()) < eff_p:
                        use_in = prev_pred_id
                seal = net.step_frame_with_wm(
                    use_in, wm_policy_mode="no_wm", add_noise=True, explore=True,
                    sample_idx=ep * 10 + int(idx), step_idx=pos,
                    allow_fast_write=(pos <= bifur_pos), is_gen_step=(pos > bifur_pos),
                )
                prev_pred_id = int(seal.decode.token_id) if not seal.decode.is_zero else None
                net.apply_synapgenesis_update(
                    seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV,
                    wm_policy_mode="no_wm", update_wm_gate=False,
                )


def _extract_attr_map(items: list[tuple[str, str]]) -> tuple[list[str], list[str], dict[str, str]]:
    # e.g. [("a cat", " is red."), ...] -> colors ["red", "blue", "yellow", "pink"], first_chars ["r","b","y","p"]
    colors = [sfx.strip().removeprefix("is ").removesuffix(".") for _, sfx in items]
    first_chars = [c[0] for c in colors]
    ent_to_color = {pfx: c for (pfx, _), c in zip(items, colors)}
    return colors, first_chars, ent_to_color


def _eval_bifurcation_and_swap(
    net: SynapGenesis047Substrate,
    items: list[tuple[str, str]],
    seed: int,
) -> dict[str, object]:
    colors, first_chars, _ = _extract_attr_map(items)
    fc_ids = [net.codec.tok_to_id[c] for c in first_chars]
    labels_all = colors + ["OTHER", "SILENT", "EOS"]
    conf = {t_c: {p_c: 0 for p_c in labels_all} for t_c in colors}

    exact_hits = 0
    right_fc_hits = 0
    exact_given_fc = 0
    tf_hits, tf_tot = 0, 0
    is_pfx_hits = 0
    corr_minus_wrong: list[float] = []
    top1_minus_top2: list[float] = []
    # Pre-bifurcation ctx states across positions inside "a <ent> is "
    ctx_by_pos: dict[int, list[np.ndarray]] = {}
    ent_labels: list[int] = []

    with net.eval_context():
        for si, (pfx, sfx) in enumerate(items):
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            bifur_pos = len(pfx) + len(" is ") - 1  # right BEFORE first char of color
            net.reset_dynamics(reset_wm=True, reset_fast=True)
            bifur_seal = None
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(
                    ids[pos], wm_policy_mode="no_wm", add_noise=False, explore=False,
                    sample_idx=si, step_idx=pos, allow_fast_write=True, is_gen_step=False, freeze_r_bar_fast=True,
                )
                if pos <= bifur_pos:
                    ctx_by_pos.setdefault(pos, []).append(seal.ctx_act.detach().cpu().numpy())
                if pos == bifur_pos:
                    bifur_seal = seal
                if pos >= len(pfx) - 1:
                    tf_tot += 1
                    tf_hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])
            ent_labels.append(si)

            assert bifur_seal is not None
            tc = bifur_seal.tok_counts.detach().float().cpu().numpy()
            c_true = float(tc[fc_ids[si]])
            wrong_vals = [float(tc[fc_ids[j]]) for j in range(len(fc_ids)) if j != si]
            corr_minus_wrong.append(c_true - max(wrong_vals))
            top1_minus_top2.append(float(bifur_seal.decode.margin))

            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_policy_mode="no_wm", sample_idx=si, reset_fast=True, allow_fast_write=True)
            txt = str(g["text"])
            exact = (txt == sfx and g["stop_reason"] == "eos")
            exact_hits += int(exact)
            is_pfx_hits += int(txt.startswith(" is "))

            if txt.startswith(" is ") and len(txt) >= 5:
                gen_fc = txt[4]
                if gen_fc in first_chars:
                    pred_col = colors[first_chars.index(gen_fc)]
                    conf[colors[si]][pred_col] += 1
                    if gen_fc == first_chars[si]:
                        right_fc_hits += 1
                        exact_given_fc += int(exact)
                else:
                    conf[colors[si]]["OTHER"] += 1
            elif g["stop_reason"] == "silent" or len(txt) == 0:
                conf[colors[si]]["SILENT"] += 1
            elif g["stop_reason"] == "eos" and len(txt) <= 4:
                conf[colors[si]]["EOS"] += 1
            else:
                conf[colors[si]]["OTHER"] += 1

        # TRUE Causal Entity-State Swap (BIO-0047 §3):
        # Swap live P_ctx state right after entity ("a <ent>") BEFORE running " is " -> color!
        swap_pairs = [(0, 1), (1, 0), (2, 3), (3, 2)]
        live_states: dict[int, dict[str, object]] = {}
        for si, (pfx, _) in enumerate(items):
            net.reset_dynamics(reset_wm=True, reset_fast=True)
            for pos, tid in enumerate(net.codec.encode_ids(pfx)):
                net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=100 + si, step_idx=pos, allow_fast_write=True, freeze_r_bar_fast=True)
            live_states[si] = net.capture_ctx_live_state(include_fast=False)

        swap_flip_to_donor = 0
        swap_stay_host = 0
        swap_other = 0
        for host_i, donor_i in swap_pairs:
            host_pfx, host_sfx = items[host_i]
            _, donor_sfx = items[donor_i]
            donor_fc = first_chars[donor_i]
            host_fc = first_chars[host_i]
            net.reset_dynamics(reset_wm=True, reset_fast=True)
            step_i = 0
            for tid in net.codec.encode_ids(host_pfx):
                net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=200 + host_i, step_idx=step_i, allow_fast_write=True, freeze_r_bar_fast=True)
                step_i += 1
            # TRUE causal intervention: overwrite live P_ctx membrane/spikes/ahp/ref/spike_hist!
            net.inject_ctx_live_state(live_states[donor_i])
            seal = None
            for tid in net.codec.encode_ids(" is "):
                seal = net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=200 + host_i, step_idx=step_i, allow_fast_write=True, freeze_r_bar_fast=True)
                step_i += 1
            assert seal is not None
            gen_ids: list[int] = []
            cur_seal = seal
            for gi in range(len(donor_sfx) + 4):
                dec = cur_seal.decode
                if dec.is_zero or dec.token_id == net.codec.eos_id:
                    break
                gen_ids.append(dec.token_id)
                cur_seal = net.step_frame_with_wm(dec.token_id, wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=200 + host_i, step_idx=step_i + gi, allow_fast_write=False, is_gen_step=True, freeze_r_bar_fast=True)
            txt = net.codec.decode_ids(gen_ids, stop_at_eos=True)
            got_fc = txt[0] if len(txt) > 0 else ""
            if got_fc == donor_fc:
                swap_flip_to_donor += 1
            elif got_fc == host_fc:
                swap_stay_host += 1
            else:
                swap_other += 1

    # Pre-bifurcation separability metric (cosine between entity states at each pos)
    pre_bifur_cos: dict[str, float] = {}
    for pos, vecs in sorted(ctx_by_pos.items()):
        mat = np.stack(vecs)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        mn = mat / norms
        cm = mn @ mn.T
        off = ~np.eye(len(vecs), dtype=bool)
        pre_bifur_cos[str(pos)] = float(cm[off].mean())

    n = len(items)
    return {
        "n_items": n,
        "exact_acc": float(exact_hits / n),
        "tf_acc": float(tf_hits / max(1, tf_tot)),
        "is_prefix_rate": float(is_pfx_hits / n),
        "right_first_char_rate": float(right_fc_hits / n),
        "p_exact_given_right_fc": float(exact_given_fc / right_fc_hits) if right_fc_hits > 0 else None,
        "correct_minus_best_wrong_mean": float(np.mean(corr_minus_wrong)),
        "top1_minus_top2_mean": float(np.mean(top1_minus_top2)),
        "confusion_matrix": conf,
        "pre_bifur_mean_pair_cos": pre_bifur_cos,
        "causal_swap": {
            "n_swaps": len(swap_pairs),
            "flip_to_donor_rate": float(swap_flip_to_donor / len(swap_pairs)),
            "stay_host_rate": float(swap_stay_host / len(swap_pairs)),
            "other_rate": float(swap_other / len(swap_pairs)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--device", type=str, default="cuda:1")
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "s2_bifurcation_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    datasets = {
        "Level_D_diagnostic": LEVELS_047["Level_D_diagnostic"],
        "Level_D_bal": LEVEL_D_BAL_ITEMS,
    }
    rows: list[dict[str, object]] = []
    for ds_name, items in datasets.items():
        for arm_name, f_mode, f_scope, ro_p in FOUR_ARMS:
            for seed in args.seeds:
                cfg = SynapGenesis047Config(
                    seed=seed, device=args.device, t_frame=12, bg_drive=0.0,
                    use_pre_centered_elig=True, wm_policy_mode="no_wm",
                    fast_hebbian_mode=f_mode, fast_hebbian_scope=f_scope,
                    fast_write_phase="input_only", eta_h=0.35, lam_z_fast=0.88, rho_h=0.96,
                    multistep_rollout_prob=ro_p,
                )
                net = SynapGenesis047Substrate(cfg)
                _train_items(net, items, epochs=args.epochs, seed=seed, rollout_prob=ro_p)
                diag = _eval_bifurcation_and_swap(net, items, seed)
                diag["dataset"] = ds_name
                diag["arm"] = arm_name
                diag["seed"] = seed
                rows.append(diag)
                print(
                    f"[{ds_name:18s} {arm_name:22s} s={seed}] "
                    f"exact={diag['exact_acc']:.2f} tf={diag['tf_acc']:.3f} "
                    f"fc={diag['right_first_char_rate']:.2f} p(ex|fc)={diag['p_exact_given_right_fc']} "
                    f"cmw={diag['correct_minus_best_wrong_mean']:+.2f} "
                    f"swap_flip={diag['causal_swap']['flip_to_donor_rate']:.2f}",  # type: ignore[index]
                    flush=True,
                )

    summary: dict[str, dict[str, object]] = {}
    for ds_name in datasets:
        summary[ds_name] = {}
        for arm_name, _, _, _ in FOUR_ARMS:
            arows = [r for r in rows if r["dataset"] == ds_name and r["arm"] == arm_name]
            ex = [float(r["exact_acc"]) for r in arows]  # type: ignore[arg-type]
            fc = [float(r["right_first_char_rate"]) for r in arows]  # type: ignore[arg-type]
            tf = [float(r["tf_acc"]) for r in arows]  # type: ignore[arg-type]
            cmw = [float(r["correct_minus_best_wrong_mean"]) for r in arows]  # type: ignore[arg-type]
            sw = [float(r["causal_swap"]["flip_to_donor_rate"]) for r in arows]  # type: ignore[index]
            px = [float(r["p_exact_given_right_fc"]) for r in arows if r["p_exact_given_right_fc"] is not None]  # type: ignore[arg-type]
            summary[ds_name][arm_name] = {
                "n_seeds": len(arows),
                "exact_acc_mean": float(np.mean(ex)),
                "exact_acc_ci95": cluster_bootstrap_ci(ex),
                "tf_acc_mean": float(np.mean(tf)),
                "right_first_char_mean": float(np.mean(fc)),
                "p_exact_given_right_fc_mean": float(np.mean(px)) if px else None,
                "correct_minus_best_wrong_mean": float(np.mean(cmw)),
                "causal_swap_flip_to_donor_mean": float(np.mean(sw)),
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seeds": args.seeds, "epochs": args.epochs, "elapsed_sec": float(time.time() - t0), "summary": summary, "rows": rows}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
