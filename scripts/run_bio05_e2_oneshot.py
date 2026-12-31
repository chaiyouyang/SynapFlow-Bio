"""Bio 0.5 E2: One-Shot Binding, 4-Way Attribution, Budget Ablations & Codex 5-Sentence Trace (BIO-0057)."""

from __future__ import annotations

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
    build_codex_5sentence_sequence,
    build_e2_scenarios,
    matched_budget_summary,
)


@torch.no_grad()
def eval_scenario_set(
    sub: Bio05CorticoIndexSubstrate,
    scenarios: list,
    mode: str = "intact",  # intact | reset_before_query | disable_retrieval | disable_injection | shuffled_pretrace
    ret_gain: float = 2.0,
) -> dict[str, object]:
    if mode not in {"intact", "reset_before_query", "disable_retrieval", "disable_injection", "shuffled_pretrace"}:
        raise ValueError(f"Unknown control: {mode}")
    lt_snap = sub.snapshot_long_term()
    codec = sub.codec
    stats = {
        "n": 0,
        "hip128_2afc": 0.0,
        "hip128_top1": 0,
        "strict_2afc": 0,
        "tie_half_2afc": 0.0,
        "first_char_ok": 0,
        "first_bif_ok": 0,
        "full_attr_exact": 0,
        "auto_stop_ok": 0,
        "by_type": {},
        "s_write_vals": [],
        "mu_key_vals": [],
        "k_act_vals": [],
    }

    for sc in scenarios:
        sub.reset_for_new_prompt(keep_memories=False, new_time=True)

        # Write statements into transient episodic memory
        for pref, ent, attr in sc.statements:
            sub.reset_for_new_prompt(keep_memories=True, new_time=False)
            sent = f"{pref} {ent} is {attr}."
            for tid in codec.encode_ids(sent):
                if mode == "shuffled_pretrace":
                    # True causal negative control: permute the index neurons before writing
                    perm = torch.randperm(sub.cfg.n_idx, device=sub.device)
                    sub.hip.h_prev_norm = sub.hip.h_prev_norm[perm]
                    sub.hip.last_c_key = sub.hip.last_c_key[torch.randperm(sub.cfg.d_key, device=sub.device)]
                sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True, ret_gain=ret_gain)

        for dist in sc.distractors:
            sub.reset_for_new_prompt(keep_memories=True, new_time=False)
            for tid in codec.encode_ids(dist):
                sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True, ret_gain=ret_gain)

        if mode == "reset_before_query":
            sub.hip.reset_episodic_transient(reset_wk_to_init=True, reset_keys=True)

        # Query phase: STRICTLY zero writes during query!
        sub.reset_for_new_prompt(keep_memories=True, new_time=False)
        use_read = mode != "disable_retrieval"
        use_injection = mode != "disable_injection"
        counts = None
        for tid in codec.encode_ids(f"{sc.query_prefix} {sc.query_entity} is "):
            counts, _ = sub.step_char_frame(
                tid, allow_hip_write=False, allow_hip_read=use_read,
                allow_hip_injection=use_injection, ret_gain=ret_gain,
            )
        assert counts is not None

        stats["s_write_vals"].append(float(sub.hip.last_s_write))
        stats["mu_key_vals"].append(float(sub.hip.last_mu_key))
        stats["k_act_vals"].append(int(sub.hip.last_k_act))

        bif = sc.first_bifurcation_idx
        t0 = codec.tok_to_id[sc.target_attr[0]]
        f0 = codec.tok_to_id[sc.foil_attr[0]]
        tb = codec.tok_to_id[sc.target_attr[bif]] if bif < len(sc.target_attr) else codec.tok_to_id["."]
        fb = codec.tok_to_id[sc.foil_attr[bif]] if bif < len(sc.foil_attr) else codec.tok_to_id["."]

        # Raw 128-dim hippocampal readout at char 0 (or bifurcation after feeding shared prefix)
        v0 = sub.hip.last_v_hat.clone()
        p0 = sub._counts_to_probs(counts)
        pt0, pf0 = float(p0[t0].item()), float(p0[f0].item())

        # Free generation up to len(target_attr) + 1
        gen_chars = []
        cur_probs = p0
        stopped = False
        first_ok = False
        bif_ok = False
        ctx_strict = 0
        ctx_tie_half = 0.0
        hip_afc = 0.0
        hip_t1 = 0

        if bif == 0:
            st = float(torch.dot(v0, sub.in_table[t0]).item())
            sf = float(torch.dot(v0, sub.in_table[f0]).item())
            hip_afc = 1.0 if st > sf else (0.5 if st == sf else 0.0)
            hip_t1 = int(use_read and int((sub.in_table @ v0).argmax().item()) == t0)
            ctx_strict = int(pt0 > pf0)
            ctx_tie_half = 1.0 if pt0 > pf0 else (0.5 if pt0 == pf0 else 0.0)

        for step_j in range(len(sc.target_attr) + 1):
            pred_id = int(cur_probs.argmax().item())
            if step_j == 0 and pred_id == t0:
                first_ok = True
            if step_j == bif:
                bif_ok = pred_id == tb
                if bif > 0:
                    vb = sub.hip.last_v_hat
                    st = float(torch.dot(vb, sub.in_table[tb]).item())
                    sf = float(torch.dot(vb, sub.in_table[fb]).item())
                    hip_afc = 1.0 if st > sf else (0.5 if st == sf else 0.0)
                    hip_t1 = int(use_read and int((sub.in_table @ vb).argmax().item()) == tb)
                    ptb, pfb = float(cur_probs[tb].item()), float(cur_probs[fb].item())
                    ctx_strict = int(ptb > pfb)
                    ctx_tie_half = 1.0 if ptb > pfb else (0.5 if ptb == pfb else 0.0)
            if pred_id in (codec.eos_id, codec.tok_to_id["."]):
                stopped = True
                break
            ch = codec.tokens[pred_id]
            gen_chars.append(ch if len(ch) == 1 else "?")
            cur_counts, _ = sub.step_char_frame(
                pred_id, allow_hip_write=False, allow_hip_read=use_read,
                allow_hip_injection=use_injection, ret_gain=ret_gain,
            )
            cur_probs = sub._counts_to_probs(cur_counts)

        exact = "".join(gen_chars) == sc.target_attr
        stats["n"] += 1
        stats["hip128_2afc"] += hip_afc
        stats["hip128_top1"] += hip_t1
        stats["strict_2afc"] += ctx_strict
        stats["tie_half_2afc"] += ctx_tie_half
        stats["first_char_ok"] += int(first_ok)
        stats["first_bif_ok"] += int(bif_ok)
        stats["full_attr_exact"] += int(exact)
        stats["auto_stop_ok"] += int(stopped)
        bt = stats["by_type"].setdefault(sc.pair_type, {"n": 0, "hip": 0.0, "ctx": 0.0, "bif": 0, "exact": 0})
        bt["n"] += 1
        bt["hip"] += hip_afc
        bt["ctx"] += ctx_tie_half
        bt["bif"] += int(bif_ok)
        bt["exact"] += int(exact)

    sub.assert_long_term_frozen(lt_snap, atol=0.0)
    n = max(1, stats["n"])
    return {
        "mode": mode,
        "n": stats["n"],
        "hip128_2afc": stats["hip128_2afc"] / n,
        "hip128_top1": stats["hip128_top1"] / n,
        "ctx_strict_2afc": stats["strict_2afc"] / n,
        "ctx_tie_half_2afc": stats["tie_half_2afc"] / n,
        "first_char_acc": stats["first_char_ok"] / n,
        "first_bifurcation_acc": stats["first_bif_ok"] / n,
        "full_attr_exact": stats["full_attr_exact"] / n,
        "autonomous_stop_rate": stats["auto_stop_ok"] / n,
        "mean_s_write": float(np.mean(stats["s_write_vals"])),
        "mean_mu_key": float(np.mean(stats["mu_key_vals"])),
        "mean_k_act": float(np.mean(stats["k_act_vals"])),
        "by_type": {
            k: {
                "n": v["n"],
                "hip128_2afc": v["hip"] / max(1, v["n"]),
                "ctx_2afc": v["ctx"] / max(1, v["n"]),
                "first_bif_acc": v["bif"] / max(1, v["n"]),
                "full_attr_exact": v["exact"] / max(1, v["n"]),
            }
            for k, v in stats["by_type"].items()
        },
    }


@torch.no_grad()
def run_codex_5sentence_trace(sub: Bio05CorticoIndexSubstrate) -> list[dict[str, object]]:
    seq = build_codex_5sentence_sequence()
    sub.reset_for_new_prompt(keep_memories=False, new_time=True)
    trace = []
    for sent, role, expected in seq.sentences:
        sub.reset_for_new_prompt(keep_memories=True, new_time=False)
        actions = []
        re_rec = 0
        for tid in sub.codec.encode_ids(sent):
            _, tel = sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True)
            actions.append(tel.action)
            re_rec += int(tel.used_mismatch_re_recruit)
        trace.append(
            {
                "sentence": sent,
                "role": role,
                "expected": expected,
                "n_recruit": actions.count("recruit"),
                "n_reuse": actions.count("reuse"),
                "n_coexist": actions.count("coexist_recruit"),
                "n_skip_empty": actions.count("skip_empty"),
                "n_re_recruit": re_rec,
                "n_immature": int((sub.hip.stage == 1).sum().item()),
                "n_mature": int((sub.hip.stage == 2).sum().item()),
            }
        )
    return trace


E2_FROZEN = True


def main() -> None:
    if E2_FROZEN:
        raise SystemExit("E2 frozen after BIO-R04: historical benchmark cannot establish binding.")
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seeds = [201, 202]
    n_scenarios = 48

    arms = [
        ("C_default_128_lif", Bio05Config(device=device, n_idx=8192, k_target=16, competition_mode="lif_wta")),
        ("C_default_128_topk", Bio05Config(device=device, n_idx=8192, k_target=16, competition_mode="continuous_topk")),
        ("C_matched_213k_lif", Bio05Config(device=device, n_idx=512, k_target=8, theta_init=0.52, competition_mode="lif_wta")),
        ("C_def_128_fixedWK", Bio05Config(device=device, n_idx=8192, k_target=16, plastic_wk=False)),
        ("C_additive_noCM", Bio05Config(device=device, n_idx=8192, k_target=16, use_push_pull=False, use_cm_prune=False)),
    ]

    all_out = []
    for arm_name, base_cfg in arms:
        arm_rows = []
        for s in seeds:
            cfg = Bio05Config(**{**base_cfg.__dict__, "seed": s})
            sub = Bio05CorticoIndexSubstrate(cfg, device=device)
            sub.train_echo_alignment(n_epochs=60, seed=s)
            scenarios = build_e2_scenarios(seed=s, n_scenarios=n_scenarios)
            intact = eval_scenario_set(sub, scenarios, mode="intact")
            reset_q = eval_scenario_set(sub, scenarios, mode="reset_before_query")
            no_ret = eval_scenario_set(sub, scenarios, mode="disable_retrieval")
            dis_idx = eval_scenario_set(sub, scenarios, mode="disable_injection")
            shuf = eval_scenario_set(sub, scenarios, mode="shuffled_pretrace")
            trace5 = run_codex_5sentence_trace(sub) if arm_name == "C_default_128_lif" and s == 201 else []
            arm_rows.append(
                {
                    "seed": s,
                    "ledger": matched_budget_summary(cfg),
                    "intact": intact,
                    "reset_before_query": reset_q,
                    "disable_injection": dis_idx,
                    "disable_retrieval": no_ret,
                    "shuffled_pretrace": shuf,
                    "codex_5sent": trace5,
                }
            )
        print(
            f"[E2] {arm_name:19s} | hip128={np.mean([r['intact']['hip128_2afc'] for r in arm_rows]):.3f} "
            f"(t1={np.mean([r['intact']['hip128_top1'] for r in arm_rows]):.3f}, "
            f"rst={np.mean([r['reset_before_query']['hip128_2afc'] for r in arm_rows]):.3f}, "
            f"shf={np.mean([r['shuffled_pretrace']['hip128_2afc'] for r in arm_rows]):.3f}) | "
            f"ctx={np.mean([r['intact']['ctx_tie_half_2afc'] for r in arm_rows]):.3f} "
            f"(rst={np.mean([r['reset_before_query']['ctx_tie_half_2afc'] for r in arm_rows]):.3f}, "
            f"dis={np.mean([r['disable_injection']['ctx_tie_half_2afc'] for r in arm_rows]):.3f}) | "
            f"fc={np.mean([r['intact']['first_char_acc'] for r in arm_rows]):.3f} "
            f"bif={np.mean([r['intact']['first_bifurcation_acc'] for r in arm_rows]):.3f} "
            f"ex={np.mean([r['intact']['full_attr_exact'] for r in arm_rows]):.3f} | "
            f"plas={arm_rows[0]['ledger']['plastic_fast_params']:,}",
            flush=True,
        )
        all_out.append({"arm": arm_name, "per_seed": arm_rows})

    out_dir = ROOT / "results" / "bio_0.5"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e2_oneshot_results.json"
    out_path.write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 2), "device": device, "n_scenarios": n_scenarios, "seeds": seeds, "arms": all_out}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_path} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
