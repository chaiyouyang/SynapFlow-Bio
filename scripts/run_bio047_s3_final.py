"""Bio 0.4.7 Stage 3 final verification: brand-new independent cohort [701..710] (primary per BIO-0047 §6) + historical paired [501..510], with Level A-C, Level_D_diagnostic, Level_D_bal, P0-4 seen-first 'and', and causal ablations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio047 import (
    AND_HELDOUT_ITEMS,
    AND_TRAIN_ITEMS,
    LEVEL_D_BAL_ITEMS,
    LEVELS_047,
    UNSEEN_CTX_047,
    Provenance,
    SynapGenesis047Config,
    SynapGenesis047Substrate,
    cluster_bootstrap_ci,
    wilson_ci,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.7"


def train_items(
    net: SynapGenesis047Substrate,
    items: list[tuple[str, str]],
    epochs: int,
    seed: int,
    rollout_prob: float = 0.0,
) -> None:
    rng = np.random.default_rng(seed + 42)
    for ep in range(epochs):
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


def eval_items(
    net: SynapGenesis047Substrate,
    items: list[tuple[str, str]],
    allow_fast_write: bool = True,
    reset_fast: bool = True,
) -> dict[str, object]:
    exact_hits = 0
    tf_hits, tf_tot = 0, 0
    tie_steps, gen_steps = 0, 0
    eos_stops = 0
    outs: list[dict[str, object]] = []

    with net.eval_context():
        for si, (pfx, sfx) in enumerate(items):
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True, reset_fast=reset_fast)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(
                    ids[pos], wm_policy_mode="no_wm", add_noise=False, explore=False,
                    sample_idx=si, step_idx=pos, allow_fast_write=allow_fast_write, freeze_r_bar_fast=True,
                )
                if pos >= start:
                    tf_tot += 1
                    tf_hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])

            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, wm_policy_mode="no_wm", sample_idx=si, reset_fast=reset_fast, allow_fast_write=allow_fast_write)
            txt = str(g["text"])
            exact = (txt == sfx and g["stop_reason"] == "eos")
            exact_hits += int(exact)
            tie_steps += int(g["tie_steps"])  # type: ignore[arg-type]
            gen_steps += int(g["total_gen_steps"])  # type: ignore[arg-type]
            eos_stops += int(g["stop_reason"] == "eos")
            outs.append({"prompt": pfx, "target": sfx, "pred": txt, "stop": g["stop_reason"], "exact": exact})

    n = len(items)
    return {
        "n": n,
        "exact": exact_hits,
        "exact_rate": float(exact_hits / max(1, n)),
        "all_exact": bool(exact_hits == n),
        "tf_acc": float(tf_hits / max(1, tf_tot)),
        "tie_rate": float(tie_steps / max(1, gen_steps)),
        "eos_rate": float(eos_stops / max(1, n)),
        "outputs": outs,
    }


def _causal_ablations(net: SynapGenesis047Substrate, items: list[tuple[str, str]]) -> dict[str, float]:
    res: dict[str, float] = {}
    # 1. cut_ctx_to_out
    with net.eval_context():
        net.syn_w[net.mask_c2o] = 0.0
        res["cut_ctx_exact"] = float(eval_items(net, items)["exact_rate"])  # type: ignore[arg-type]
    # 2. silence_char_out
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        res["silence_out_exact"] = float(eval_items(net, items)["exact_rate"])  # type: ignore[arg-type]
    # 3. reset/disable fast memory
    if net.cfg.fast_hebbian_mode != "off":
        with net.eval_context():
            net.set_fast_hebbian_mode("off")
            res["disable_fast_exact"] = float(eval_items(net, items, allow_fast_write=False)["exact_rate"])  # type: ignore[arg-type]
    return res


def run_seed(seed: int, device: str, fast_mode: str, fast_scope: str, rollout_prob: float) -> dict[str, object]:
    out: dict[str, object] = {"seed": seed, "fast_mode": fast_mode, "fast_scope": fast_scope, "rollout_prob": rollout_prob}
    levels = dict(LEVELS_047)
    levels["Level_D_bal"] = LEVEL_D_BAL_ITEMS
    epochs_map = {"Level_A": 110, "Level_B": 130, "Level_C": 140, "Level_D_diagnostic": 160, "Level_D_bal": 160}

    for lv_name, items in levels.items():
        cfg = SynapGenesis047Config(
            seed=seed, device=device, t_frame=12, bg_drive=0.0,
            use_pre_centered_elig=True, wm_policy_mode="no_wm",
            fast_hebbian_mode=fast_mode, fast_hebbian_scope=fast_scope,
            fast_write_phase="input_only", eta_h=0.35, lam_z_fast=0.88, rho_h=0.96,
            multistep_rollout_prob=rollout_prob,
        )
        net = SynapGenesis047Substrate(cfg)
        train_items(net, items, epochs=epochs_map[lv_name], seed=seed, rollout_prob=rollout_prob)
        ev = eval_items(net, items)
        unseen = eval_items(net, UNSEEN_CTX_047[lv_name])
        entry: dict[str, object] = {"eval": ev, "unseen_ctx": unseen}
        if lv_name in ("Level_C", "Level_D_diagnostic", "Level_D_bal"):
            entry["causal_ablations"] = _causal_ablations(net, items)
        out[lv_name] = entry
        print(
            f"[s={seed} {lv_name:18s}] exact={ev['exact_rate']:.2f}({ev['exact']}/{ev['n']}) "
            f"tf={ev['tf_acc']:.3f} unseen={unseen['exact_rate']:.2f}",
            flush=True,
        )

    # P0-4 seen-first 'and' composition
    cfg_c = SynapGenesis047Config(
        seed=seed, device=device, t_frame=12, bg_drive=0.0,
        use_pre_centered_elig=True, wm_policy_mode="no_wm",
        fast_hebbian_mode=fast_mode, fast_hebbian_scope=fast_scope,
        fast_write_phase="input_only", eta_h=0.35, lam_z_fast=0.88, rho_h=0.96,
        multistep_rollout_prob=rollout_prob,
    )
    net_c = SynapGenesis047Substrate(cfg_c)
    train_items(net_c, AND_TRAIN_ITEMS, epochs=180, seed=seed, rollout_prob=rollout_prob)
    ev_seen = eval_items(net_c, AND_TRAIN_ITEMS)
    ev_held = eval_items(net_c, AND_HELDOUT_ITEMS)
    out["AND_composition"] = {"seen": ev_seen, "heldout": ev_held}
    print(f"[s={seed} AND_comp          ] seen={ev_seen['exact_rate']:.2f}(tf={ev_seen['tf_acc']:.3f}) heldout={ev_held['exact_rate']:.2f}", flush=True)
    return out


def aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for lv in ("Level_A", "Level_B", "Level_C", "Level_D_diagnostic", "Level_D_bal"):
        rates = [float(r[lv]["eval"]["exact_rate"]) for r in rows]  # type: ignore[index]
        hits = sum(int(r[lv]["eval"]["exact"]) for r in rows)  # type: ignore[index]
        tots = sum(int(r[lv]["eval"]["n"]) for r in rows)  # type: ignore[index]
        alls = sum(int(bool(r[lv]["eval"]["all_exact"])) for r in rows)  # type: ignore[index]
        tfs = [float(r[lv]["eval"]["tf_acc"]) for r in rows]  # type: ignore[index]
        uns = [float(r[lv]["unseen_ctx"]["exact_rate"]) for r in rows]  # type: ignore[index]
        summary[lv] = {
            "exact_rate": float(hits / max(1, tots)),
            "exact_hits": hits, "exact_total": tots,
            "wilson_ci95": wilson_ci(hits, tots),
            "cluster_ci95": cluster_bootstrap_ci(rates),
            "all_exact_seeds": alls, "n_seeds": len(rows),
            "tf_acc_mean": float(np.mean(tfs)),
            "unseen_ctx_rate": float(np.mean(uns)),
        }
        if "causal_ablations" in rows[0][lv]:  # type: ignore[operator]
            ab_keys = list(rows[0][lv]["causal_ablations"].keys())  # type: ignore[index]
            summary[lv]["causal_ablations"] = {k: float(np.mean([float(r[lv]["causal_ablations"][k]) for r in rows])) for k in ab_keys}  # type: ignore[index]

    s_hits = sum(int(r["AND_composition"]["seen"]["exact"]) for r in rows)  # type: ignore[index]
    s_tot = sum(int(r["AND_composition"]["seen"]["n"]) for r in rows)  # type: ignore[index]
    h_hits = sum(int(r["AND_composition"]["heldout"]["exact"]) for r in rows)  # type: ignore[index]
    h_tot = sum(int(r["AND_composition"]["heldout"]["n"]) for r in rows)  # type: ignore[index]
    summary["AND_composition"] = {
        "seen_exact_rate": float(s_hits / max(1, s_tot)), "seen_hits": s_hits, "seen_total": s_tot,
        "seen_tf_mean": float(np.mean([float(r["AND_composition"]["seen"]["tf_acc"]) for r in rows])),  # type: ignore[index]
        "heldout_exact_rate": float(h_hits / max(1, h_tot)), "heldout_hits": h_hits, "heldout_total": h_tot,
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[701, 702, 703, 704, 705, 706, 707, 708, 709, 710])
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--fast-mode", type=str, default="off")
    ap.add_argument("--fast-scope", type=str, default="ctx_rec_plus_c2o")
    ap.add_argument("--rollout-prob", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="701_710")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    rows = [run_seed(s, args.device, args.fast_mode, args.fast_scope, args.rollout_prob) for s in args.seeds]
    summary = aggregate(rows)
    out_path = Path(args.out) if args.out else (OUT_DIR / f"s3_final_{args.tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": args.tag, "seeds": args.seeds,
        "config": {"fast_mode": args.fast_mode, "fast_scope": args.fast_scope, "rollout_prob": args.rollout_prob},
        "elapsed_sec": float(time.time() - t0),
        "summary": summary, "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
