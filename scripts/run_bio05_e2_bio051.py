"""Bio 0.5.1 E2: Orthogonal 256-scenario Pass A/B/C, P0-B 4-arm, Matched A, 2x2 & P0-E (BIO-0059)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synapflow_bio.bio05 import (
    Bio05Config,
    Bio05CorticoIndexSubstrate,
    CandidateAMatchedSubstrate,
    build_codex_5sentence_sequence,
    build_e2_counterfactual_swap_pairs,
    build_e2_scenarios,
    matched_budget_summary,
)


def cluster_bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Paired cluster bootstrap (over seeds or swap pairs) returning (mean, lo95, hi95)."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    m = float(arr.mean())
    if arr.size == 1:
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return m, float(lo), float(hi)


@torch.no_grad()
def _restore_hip_snapshot(sub: Bio05CorticoIndexSubstrate, snap: dict[str, object]) -> None:
    sub.hip.restore_episodic(snap)


@torch.no_grad()
def _encode_scenario_c(sub: Bio05CorticoIndexSubstrate, sc, mode: str, allow_write: bool, ret_gain: float) -> dict[str, object]:
    sub.reset_for_new_prompt(keep_memories=False, new_time=True)
    ks: list[int] = []
    hit_counts = torch.zeros(sub.cfg.n_idx, device=sub.device, dtype=torch.float32)

    for pref, ent, attr in sc.statements:
        sub.reset_for_new_prompt(keep_memories=True, new_time=False)
        for tid in sub.codec.encode_ids(f"{pref} {ent} is {attr}."):
            if mode == "shuffled_pretrace" and allow_write:
                sub.hip.h_prev_norm = sub.hip.h_prev_norm[torch.randperm(sub.cfg.n_idx, device=sub.device)]
                sub.hip.last_c_key = sub.hip.last_c_key[torch.randperm(sub.cfg.d_key, device=sub.device)]
            sub.step_char_frame(tid, allow_hip_write=allow_write, allow_hip_read=True, ret_gain=ret_gain)
            ks.append(sub.hip.last_k_act)
            hit_counts += (sub.hip.h_prev > 0).float()

    for dist in sc.distractors:
        sub.reset_for_new_prompt(keep_memories=True, new_time=False)
        for tid in sub.codec.encode_ids(dist):
            sub.step_char_frame(tid, allow_hip_write=allow_write, allow_hip_read=True, ret_gain=ret_gain)
            ks.append(sub.hip.last_k_act)
            hit_counts += (sub.hip.h_prev > 0).float()

    if mode == "reset_before_query":
        sub.hip.reset_episodic_transient(reset_wk_to_init=True, reset_keys=True)

    return {"snap": sub.hip.snapshot_episodic(), "ks": ks, "hits": hit_counts}


@torch.no_grad()
def _score_one_c(
    sub: Bio05CorticoIndexSubstrate,
    sc,
    snap: dict[str, object],
    use_read: bool,
    ret_gain: float,
    use_injection: bool = True,
) -> dict[str, object]:
    codec = sub.codec
    bif = sc.first_bifurcation_idx
    t0 = codec.tok_to_id[sc.target_attr[0]]
    tb = codec.tok_to_id[sc.target_attr[bif]] if bif < len(sc.target_attr) else codec.tok_to_id["."]
    fb = codec.tok_to_id[sc.foil_attr[bif]] if bif < len(sc.foil_attr) else codec.tok_to_id["."]

    # --- Pass A: Forced shared-prefix probe (premature stop CANNOT pollute internal score!) ---
    _restore_hip_snapshot(sub, snap)
    sub.reset_for_new_prompt(keep_memories=True, new_time=False)
    forced_q = f"{sc.query_prefix} {sc.query_entity} is " + sc.target_attr[:bif]
    counts_a = None
    for tid in codec.encode_ids(forced_q):
        counts_a, _ = sub.step_char_frame(
            tid, allow_hip_write=False, allow_hip_read=use_read,
            allow_hip_injection=use_injection, ret_gain=ret_gain,
        )
    assert counts_a is not None
    v_b = sub.hip.last_v_hat
    st = float(torch.dot(v_b, sub.in_table[tb]).item())
    sf = float(torch.dot(v_b, sub.in_table[fb]).item())
    hip_2afc_th = 1.0 if st > sf else (0.5 if st == sf else 0.0)
    hip_2afc_strict = int(st > sf)
    hip_t1 = int(int((sub.in_table @ v_b).argmax().item()) == tb) if float(v_b.norm().item()) > 1e-6 else 0

    pop_a = counts_a[: sub.cfg.vocab_size * sub.cfg.pop_k].reshape(sub.cfg.vocab_size, sub.cfg.pop_k).sum(dim=1)
    p_a = sub._counts_to_probs(counts_a)
    pt, pf = float(p_a[tb].item()), float(p_a[fb].item())
    ctx_2afc_th = 1.0 if pt > pf else (0.5 if pt == pf else 0.0)
    ctx_2afc_strict = int(pt > pf)
    top2_a = torch.topk(pop_a, k=2)
    margin_a = float((top2_a.values[0] - top2_a.values[1]).item())
    silent_a = int(float(pop_a.sum().item()) <= 0.0)
    tie_a = int(float(top2_a.values[0].item()) == float(top2_a.values[1].item()))
    ctx_t1 = int(int(top2_a.indices[0].item()) == tb and not silent_a and not tie_a)

    # --- Pass B: Fully free autoregressive generation (restored from SAME memory snapshot!) ---
    _restore_hip_snapshot(sub, snap)
    sub.reset_for_new_prompt(keep_memories=True, new_time=False)
    q_ids = codec.encode_ids(f"{sc.query_prefix} {sc.query_entity} is ")
    cur_c = None
    for tid in q_ids:
        cur_c, _ = sub.step_char_frame(
            tid, allow_hip_write=False, allow_hip_read=use_read,
            allow_hip_injection=use_injection, ret_gain=ret_gain,
        )
    assert cur_c is not None
    gen_chars = []
    stopped = False
    stop_pos = -1
    fc_ok = 0
    bif_free_ok = 0
    for step_j in range(len(sc.target_attr) + 1):
        pop = cur_c[: sub.cfg.vocab_size * sub.cfg.pop_k].reshape(sub.cfg.vocab_size, sub.cfg.pop_k).sum(dim=1)
        pred_id = int(pop.argmax().item()) if float(pop.sum().item()) > 0 else codec.eos_id
        if step_j == 0 and pred_id == t0 and float(pop.sum().item()) > 0:
            fc_ok = 1
        if step_j == bif and pred_id == tb and float(pop.sum().item()) > 0:
            bif_free_ok = 1
        if pred_id in (codec.eos_id, codec.tok_to_id["."]):
            stopped = True
            stop_pos = step_j
            break
        ch = codec.tokens[pred_id]
        gen_chars.append(ch if len(ch) == 1 else "?")
        cur_c, _ = sub.step_char_frame(
            pred_id, allow_hip_write=False, allow_hip_read=use_read,
            allow_hip_injection=use_injection, ret_gain=ret_gain,
        )

    gen_str = "".join(gen_chars)
    exact = int(gen_str == sc.target_attr)
    return {
        "scenario_id": sc.scenario_id,
        "entity_type": sc.entity_type,
        "attr_type": sc.attr_type,
        "prefix_match": sc.prefix_match,
        "n_distractors": sc.n_distractors,
        "query_order": sc.query_order,
        "target_attr": sc.target_attr,
        "foil_attr": sc.foil_attr,
        "bif": bif,
        "gen_str": gen_str,
        "stopped": int(stopped),
        "stop_pos": stop_pos,
        "hip_2afc_th": hip_2afc_th,
        "hip_2afc_strict": hip_2afc_strict,
        "hip_t1": hip_t1,
        "hip_margin": st - sf,
        "ctx_2afc_th": ctx_2afc_th,
        "ctx_2afc_strict": ctx_2afc_strict,
        "ctx_t1": ctx_t1,
        "ctx_margin": margin_a,
        "ctx_silent": silent_a,
        "ctx_tie": tie_a,
        "fc_free": fc_ok,
        "bif_free": bif_free_ok,
        "full_exact": exact,
    }


@torch.no_grad()
def eval_arm_c(
    arm_name: str,
    cfg: Bio05Config,
    seed: int,
    n_scenarios: int,
    n_swap_pairs: int,
    run_2x2: bool = False,
    run_5sent: bool = False,
    save_records_path: Path | None = None,
) -> dict[str, object]:
    sub = Bio05CorticoIndexSubstrate(cfg, device=cfg.device)
    sub.train_echo_alignment(n_epochs=90, seed=seed, ret_gain=cfg.ret_gain, include_in_context=True)
    lt_snap = sub.snapshot_long_term()
    scenarios = build_e2_scenarios(seed=seed, n_scenarios=n_scenarios)

    modes = ["intact", "reset_before_query", "shuffled_pretrace", "disable_retrieval", "disable_injection"]
    if run_2x2:
        modes.append("train_off_test_on")  # equivalent to no_write / allow_write=False

    mode_summaries = {}
    records_intact = []
    all_ks: list[int] = []
    total_hits = torch.zeros(cfg.n_idx, device=sub.device, dtype=torch.float32)

    for mode in modes:
        allow_w = mode != "train_off_test_on"
        use_r = mode != "disable_retrieval"
        recs = []
        for sc in scenarios:
            enc = _encode_scenario_c(sub, sc, mode=mode, allow_write=allow_w, ret_gain=cfg.ret_gain)
            if mode == "intact":
                all_ks.extend(enc["ks"])
                total_hits += enc["hits"]
            r = _score_one_c(sub, sc, enc["snap"], use_read=use_r,
                             use_injection=mode != "disable_injection", ret_gain=cfg.ret_gain)
            r["mean_k_sc"] = float(np.mean(enc["ks"])) if enc["ks"] else 0.0
            recs.append(r)
        if mode == "intact":
            records_intact = recs
        def _m(k: str) -> float:
            return float(np.mean([r[k] for r in recs]))
        mode_summaries[mode] = {
            "n": len(recs),
            "hip_2afc_th": _m("hip_2afc_th"),
            "hip_2afc_strict": _m("hip_2afc_strict"),
            "hip_t1": _m("hip_t1"),
            "ctx_2afc_th": _m("ctx_2afc_th"),
            "ctx_2afc_strict": _m("ctx_2afc_strict"),
            "ctx_t1": _m("ctx_t1"),
            "ctx_margin": _m("ctx_margin"),
            "ctx_silent": _m("ctx_silent"),
            "ctx_tie": _m("ctx_tie"),
            "fc_free": _m("fc_free"),
            "bif_free": _m("bif_free"),
            "full_exact": _m("full_exact"),
            "stop_rate": _m("stopped"),
        }

    # Pass C: TRUE paired counterfactual attribute-swap twins
    swap_pairs = build_e2_counterfactual_swap_pairs(scenarios[:n_swap_pairs])
    hip_flips, ctx_flips = [], []
    for base, twin in swap_pairs:
        eb = _encode_scenario_c(sub, base, mode="intact", allow_write=True, ret_gain=cfg.ret_gain)
        rb = _score_one_c(sub, base, eb["snap"], use_read=True, ret_gain=cfg.ret_gain)
        et = _encode_scenario_c(sub, twin, mode="intact", allow_write=True, ret_gain=cfg.ret_gain)
        rt = _score_one_c(sub, twin, et["snap"], use_read=True, ret_gain=cfg.ret_gain)
        # Flip == BOTH base & twin strictly prefer their own target (sign of margin flipped!)
        hip_flips.append(float((rb["hip_margin"] > 0.0) and (rt["hip_margin"] > 0.0)))
        ctx_flips.append(float((rb["ctx_2afc_strict"] == 1) and (rt["ctx_2afc_strict"] == 1)))

    # Factor-sliced breakdown on intact records
    slices: dict[str, dict[str, dict[str, float]]] = {}
    for factor in ("entity_type", "attr_type", "prefix_match", "n_distractors"):
        buckets: dict[str, list[dict]] = {}
        for r in records_intact:
            buckets.setdefault(str(r[factor]), []).append(r)
        slices[factor] = {
            bk: {
                "n": len(br),
                "hip_2afc_th": float(np.mean([x["hip_2afc_th"] for x in br])),
                "hip_t1": float(np.mean([x["hip_t1"] for x in br])),
                "ctx_2afc_th": float(np.mean([x["ctx_2afc_th"] for x in br])),
                "full_exact": float(np.mean([x["full_exact"] for x in br])),
            }
            for bk, br in sorted(buckets.items())
        }

    # P0-B k_act distribution & hotspot concentration
    k_arr = np.asarray(all_ks, dtype=np.float64) if all_ks else np.array([0.0])
    p10, p50, p90 = np.percentile(k_arr, [10, 50, 90])
    hit_sum = float(total_hits.sum().item()) + 1e-8
    sorted_hits, _ = torch.sort(total_hits, descending=True)
    n1 = max(1, int(0.01 * cfg.n_idx))
    n5 = max(1, int(0.05 * cfg.n_idx))
    hotspot = {
        "k_mean": float(k_arr.mean()),
        "k_p10": float(p10),
        "k_p50": float(p50),
        "k_p90": float(p90),
        "zero_fire_rate": float((k_arr == 0).mean()),
        "top1pct_hit_share": float(sorted_hits[:n1].sum().item() / hit_sum),
        "top5pct_hit_share": float(sorted_hits[:n5].sum().item() / hit_sum),
    }

    # P0-E: 5-sentence independent-snapshot actual content retrieval!
    five_sent_report = []
    if run_5sent:
        seq = build_codex_5sentence_sequence()
        sub.reset_for_new_prompt(keep_memories=False, new_time=True)
        rsb_ids = {ch: sub.codec.tok_to_id[ch] for ch in ("r", "s", "b")}
        for sent, role, expected in seq.sentences:
            sub.reset_for_new_prompt(keep_memories=True, new_time=False)
            for tid in sub.codec.encode_ids(sent):
                sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True, ret_gain=cfg.ret_gain)
            snap_after = sub.hip.snapshot_episodic()
            q_out = {}
            for q_txt in ("A cat is ", "The cat is ", "Another cat is "):
                _restore_hip_snapshot(sub, snap_after)
                sub.reset_for_new_prompt(keep_memories=True, new_time=False)
                cur_c = None
                for tid in sub.codec.encode_ids(q_txt):
                    cur_c, _ = sub.step_char_frame(tid, allow_hip_write=False, allow_hip_read=True, ret_gain=cfg.ret_gain)
                v_q = sub.hip.last_v_hat
                hip_scores = {ch: float(torch.dot(v_q, sub.in_table[idx]).item()) for ch, idx in rsb_ids.items()}
                top3_idx = torch.topk(sub.in_table @ v_q, k=3).indices.tolist()
                top3_ch = [sub.codec.tokens[i] for i in top3_idx]
                p_q = sub._counts_to_probs(cur_c)
                ctx_probs = {ch: float(p_q[idx].item()) for ch, idx in rsb_ids.items()}
                # Short free generation (up to 6 chars)
                gen = []
                for _g in range(6):
                    pop = cur_c[: sub.cfg.vocab_size * sub.cfg.pop_k].reshape(sub.cfg.vocab_size, sub.cfg.pop_k).sum(dim=1)
                    pid = int(pop.argmax().item()) if float(pop.sum().item()) > 0 else sub.codec.eos_id
                    if pid in (sub.codec.eos_id, sub.codec.tok_to_id["."]):
                        break
                    gen.append(sub.codec.tokens[pid] if len(sub.codec.tokens[pid]) == 1 else "?")
                    cur_c, _ = sub.step_char_frame(pid, allow_hip_write=False, allow_hip_read=True, ret_gain=cfg.ret_gain)
                q_out[q_txt.strip()] = {
                    "hip_rsb": hip_scores,
                    "hip_top3": top3_ch,
                    "ctx_rsb": ctx_probs,
                    "free_gen": "".join(gen),
                }
            # Restore post-sentence state so diagnostic queries NEVER perturb subsequent sentences!
            _restore_hip_snapshot(sub, snap_after)
            five_sent_report.append(
                {
                    "sentence": sent,
                    "role": role,
                    "n_immature": int((sub.hip.stage == 1).sum().item()),
                    "n_mature": int((sub.hip.stage == 2).sum().item()),
                    "queries": q_out,
                }
            )

    sub.assert_long_term_frozen(lt_snap, atol=0.0)
    if save_records_path is not None:
        save_records_path.parent.mkdir(parents=True, exist_ok=True)
        save_records_path.write_text(json.dumps(records_intact), encoding="utf-8")

    return {
        "arm": arm_name,
        "seed": seed,
        "ledger": matched_budget_summary(cfg),
        "modes": mode_summaries,
        "swap_hip_flip": float(np.mean(hip_flips)),
        "swap_ctx_flip": float(np.mean(ctx_flips)),
        "swap_n": len(hip_flips),
        "slices": slices,
        "hotspot": hotspot,
        "five_sent_retrieval": five_sent_report,
    }


@torch.no_grad()
def eval_arm_a(
    arm_name: str,
    plastic_budget: int,
    seed: int,
    device: str,
    n_scenarios: int,
    n_swap_pairs: int,
) -> dict[str, object]:
    sub_a = CandidateAMatchedSubstrate(plastic_budget=plastic_budget, seed=seed, device=device)
    lt_snap = sub_a.snapshot_long_term()
    scenarios = build_e2_scenarios(seed=seed, n_scenarios=n_scenarios)

    modes = ["train_on_test_on", "train_off_test_on", "train_on_test_off", "reset_before_query"]
    mode_summaries = {}
    for mode in modes:
        allow_w = mode in ("train_on_test_on", "train_on_test_off", "reset_before_query")
        use_r = mode != "train_on_test_off"
        recs = []
        for sc in scenarios:
            sub_a.reset_for_new_prompt(keep_memories=False)
            for pref, ent, attr in sc.statements:
                sub_a.reset_for_new_prompt(keep_memories=True)
                for tid in sub_a.codec.encode_ids(f"{pref} {ent} is {attr}."):
                    sub_a.step_char_frame(tid, allow_fast_write=allow_w, allow_fast_read=use_r)
            for dist in sc.distractors:
                sub_a.reset_for_new_prompt(keep_memories=True)
                for tid in sub_a.codec.encode_ids(dist):
                    sub_a.step_char_frame(tid, allow_fast_write=allow_w, allow_fast_read=use_r)
            if mode == "reset_before_query":
                sub_a.reset_fast_memory()
            sub_a.reset_for_new_prompt(keep_memories=True)
            bif = sc.first_bifurcation_idx
            tb = sub_a.codec.tok_to_id[sc.target_attr[bif]] if bif < len(sc.target_attr) else sub_a.codec.tok_to_id["."]
            fb = sub_a.codec.tok_to_id[sc.foil_attr[bif]] if bif < len(sc.foil_attr) else sub_a.codec.tok_to_id["."]
            counts = None
            for tid in sub_a.codec.encode_ids(f"{sc.query_prefix} {sc.query_entity} is " + sc.target_attr[:bif]):
                counts = sub_a.step_char_frame(tid, allow_fast_write=False, allow_fast_read=use_r)
            p = sub_a._counts_to_probs(counts)
            pt, pf = float(p[tb].item()), float(p[fb].item())
            recs.append((1.0 if pt > pf else (0.5 if pt == pf else 0.0), int(pt > pf), int(int(p.argmax().item()) == tb and pt > pf)))
        mode_summaries[mode] = {
            "n": len(recs),
            "ctx_2afc_th": float(np.mean([x[0] for x in recs])),
            "ctx_2afc_strict": float(np.mean([x[1] for x in recs])),
            "ctx_t1": float(np.mean([x[2] for x in recs])),
        }

    # Swap flip check on Candidate A
    flips = []
    for base, twin in build_e2_counterfactual_swap_pairs(scenarios[:n_swap_pairs]):
        ok_pair = []
        for s_item in (base, twin):
            sub_a.reset_for_new_prompt(keep_memories=False)
            for pref, ent, attr in s_item.statements:
                sub_a.reset_for_new_prompt(keep_memories=True)
                for tid in sub_a.codec.encode_ids(f"{pref} {ent} is {attr}."):
                    sub_a.step_char_frame(tid, allow_fast_write=True, allow_fast_read=True)
            sub_a.reset_for_new_prompt(keep_memories=True)
            bif = s_item.first_bifurcation_idx
            tb = sub_a.codec.tok_to_id[s_item.target_attr[bif]]
            fb = sub_a.codec.tok_to_id[s_item.foil_attr[bif]]
            counts = None
            for tid in sub_a.codec.encode_ids(f"{s_item.query_prefix} {s_item.query_entity} is " + s_item.target_attr[:bif]):
                counts = sub_a.step_char_frame(tid, allow_fast_write=False, allow_fast_read=True)
            p = sub_a._counts_to_probs(counts)
            ok_pair.append(float(p[tb].item()) > float(p[fb].item()))
        flips.append(float(ok_pair[0] and ok_pair[1]))

    sub_a.assert_long_term_frozen(lt_snap)
    return {
        "arm": arm_name,
        "seed": seed,
        "plastic_fast_params": sub_a.count_plastic_params(),
        "modes": mode_summaries,
        "swap_ctx_flip": float(np.mean(flips)),
    }


E2_FROZEN = True


def main() -> None:
    if E2_FROZEN:
        raise SystemExit("E2 frozen after BIO-R04: historical benchmark cannot establish binding.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, required=True)
    ap.add_argument("--seeds", type=str, default="201,202,203,204,205")
    ap.add_argument("--n-scenarios", type=int, default=256)
    ap.add_argument("--n-swap", type=int, default=64)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.split(",") if x.strip()]
    out_dir = ROOT / "results" / "bio_0.5.1"
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_cfgs = {
        "C_plasticWK_k16": Bio05Config(device=device, n_idx=8192, k_target=16, plastic_wk=True, theta_init=0.67, theta_oja_homeo=0.22, g_wta=1.15, delta_theta_use=0.08),
        "C_plasticWK_k60": Bio05Config(device=device, n_idx=8192, k_target=16, plastic_wk=True, theta_init=0.67, theta_oja_homeo=0.14, g_wta=1.15, delta_theta_use=0.04),
        "C_fixedWK_k16": Bio05Config(device=device, n_idx=8192, k_target=16, plastic_wk=False, theta_init=0.59, theta_oja_homeo=0.00, g_wta=1.15, delta_theta_use=0.02),
        "C_fixedWK_k60": Bio05Config(device=device, n_idx=8192, k_target=16, plastic_wk=False, theta_init=0.52, theta_oja_homeo=0.00, g_wta=1.15, delta_theta_use=0.02),
        "C_matched_213k": Bio05Config(device=device, n_idx=512, k_target=8, plastic_wk=True, theta_init=0.52, theta_oja_homeo=0.18, g_wta=1.15, delta_theta_use=0.06),
    }

    results = []
    for arm in arm_list:
        per_seed = []
        for s in seeds:
            if arm == "A_matched_213k":
                r = eval_arm_a(arm, 213_248, s, device, args.n_scenarios, args.n_swap)
            elif arm == "A_matched_2.425M":
                r = eval_arm_a(arm, 2_425_088, s, device, args.n_scenarios, args.n_swap)
            else:
                base = arm_cfgs[arm]
                cfg = Bio05Config(**{**base.__dict__, "seed": s})
                rec_path = (out_dir / f"records_{arm}_s{s}.json") if (arm == "C_plasticWK_k16" and s == 201) else None
                r = eval_arm_c(
                    arm, cfg, s, args.n_scenarios, args.n_swap,
                    run_2x2=(arm == "C_plasticWK_k16"),
                    run_5sent=(arm == "C_plasticWK_k16" and s == 201),
                    save_records_path=rec_path,
                )
            per_seed.append(r)
            if arm.startswith("A_"):
                m = r["modes"]["train_on_test_on"]
                print(f"[{arm}] s={s} ctx2={m['ctx_2afc_th']:.3f} t1={m['ctx_t1']:.3f} swap={r['swap_ctx_flip']:.3f}", flush=True)
            else:
                m = r["modes"]["intact"]
                h = r["hotspot"]
                print(
                    f"[{arm}] s={s} hip={m['hip_2afc_th']:.3f}(t1={m['hip_t1']:.3f}) "
                    f"ctx={m['ctx_2afc_th']:.3f}(t1={m['ctx_t1']:.3f}) ex={m['full_exact']:.3f} "
                    f"swapH={r['swap_hip_flip']:.3f} swapC={r['swap_ctx_flip']:.3f} "
                    f"k={h['k_mean']:.1f}(p50={h['k_p50']:.0f},z={h['zero_fire_rate']:.2f}) "
                    f"hot1%={h['top1pct_hit_share']:.2f}",
                    flush=True,
                )

        if arm.startswith("A_"):
            cm, clo, chi = cluster_bootstrap_ci(np.array([x["modes"]["train_on_test_on"]["ctx_2afc_th"] for x in per_seed]))
            agg = {"arm": arm, "ctx_2afc_th": [cm, clo, chi]}
        else:
            hm, hlo, hhi = cluster_bootstrap_ci(np.array([x["modes"]["intact"]["hip_2afc_th"] for x in per_seed]))
            cm, clo, chi = cluster_bootstrap_ci(np.array([x["modes"]["intact"]["ctx_2afc_th"] for x in per_seed]))
            em, elo, ehi = cluster_bootstrap_ci(np.array([x["modes"]["intact"]["full_exact"] for x in per_seed]))
            agg = {
                "arm": arm,
                "hip_2afc_th": [hm, hlo, hhi],
                "ctx_2afc_th": [cm, clo, chi],
                "full_exact": [em, elo, ehi],
                "k_mean": float(np.mean([x["hotspot"]["k_mean"] for x in per_seed])),
            }
        print(f"==> SUMMARY {agg}", flush=True)
        results.append({"arm": arm, "summary": agg, "per_seed": per_seed})

    out_path = out_dir / args.out
    out_path.write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 2), "n_scenarios": args.n_scenarios, "seeds": seeds, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_path} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
