"""Bio 0.5 E2: 200-Scenario One-Shot Binding, Confusable Prefixes & Codex 5-Sentence Coexistence (BIO-0057)."""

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


def _decode_probs(sub: Bio05CorticoIndexSubstrate, counts: torch.Tensor) -> torch.Tensor:
    return sub._counts_to_probs(counts)


@torch.no_grad()
def eval_scenario_set(
    sub: Bio05CorticoIndexSubstrate,
    scenarios: list,
    mode: str = "intact",  # intact | reset_before_query | disable_index | shuffled_pretrace | no_write
    ret_gain: float = 2.8,
) -> dict[str, object]:
    lt_snap = sub.snapshot_long_term()
    codec = sub.codec

    stats = {
        "n": 0,
        "strict_2afc": 0,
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
        # Clear transient episodic memory between independent scenarios
        sub.reset_for_new_prompt(keep_memories=False, new_time=True)

        # Write statements into transient episodic memory
        allow_w = mode != "no_write"
        for pref, ent, attr in sc.statements:
            sub.reset_for_new_prompt(keep_memories=True, new_time=False)
            sent = f"{pref} {ent} is {attr}."
            ids = codec.encode_ids(sent)
            for idx_i, tid in enumerate(ids):
                # Surprise-gated write inside statement (shuffled_pretrace swaps pre-index randomly)
                if mode == "shuffled_pretrace" and allow_w:
                    perm = torch.randperm(sub.cfg.n_idx, device=sub.device)
                    sub.hip.h_prev_norm = sub.hip.h_prev_norm[perm]
                sub.step_char_frame(
                    tid,
                    allow_hip_write=allow_w,
                    allow_hip_read=True,
                    ret_gain=ret_gain,
                )

        # Distractor sentences (should NOT wipe stored facts!)
        for dist in sc.distractors:
            sub.reset_for_new_prompt(keep_memories=True, new_time=False)
            for tid in codec.encode_ids(dist):
                sub.step_char_frame(tid, allow_hip_write=allow_w, allow_hip_read=True, ret_gain=ret_gain)

        if mode == "reset_before_query":
            sub.hip.reset_episodic_transient(reset_wk_to_init=True, reset_keys=True)

        # Query phase: STRICTLY disable writes during query!
        sub.reset_for_new_prompt(keep_memories=True, new_time=False)
        q_str = f"{sc.query_prefix} {sc.query_entity} is "
        q_ids = codec.encode_ids(q_str)
        use_read = mode != "disable_index"
        counts = None
        for tid in q_ids:
            counts, _ = sub.step_char_frame(
                tid,
                allow_hip_write=False,
                allow_hip_read=use_read,
                ret_gain=ret_gain,
            )

        assert counts is not None
        probs = _decode_probs(sub, counts)
        stats["s_write_vals"].append(float(sub.hip.last_s_write))
        stats["mu_key_vals"].append(float(sub.hip.last_mu_key))
        stats["k_act_vals"].append(int(sub.hip.last_k_act))

        # 2AFC at first bifurcation character (stricter & avoids shared-prefix illusion!)
        bif = sc.first_bifurcation_idx
        t_ch0 = codec.tok_to_id[sc.target_attr[0]]
        f_ch0 = codec.tok_to_id[sc.foil_attr[0]]
        t_bif = codec.tok_to_id[sc.target_attr[bif]] if bif < len(sc.target_attr) else codec.tok_to_id["."]
        f_bif = codec.tok_to_id[sc.foil_attr[bif]] if bif < len(sc.foil_attr) else codec.tok_to_id["."]

        # Free generation up to len(target_attr) + 1 chars (stops on '.' or EOS)
        gen_chars = []
        cur_counts = counts
        cur_probs = probs
        stopped = False
        first_ok = False
        bif_ok = False
        afc_ok = False

        # First-char 2AFC vs bifurcation 2AFC
        if bif == 0:
            afc_ok = float(cur_probs[t_ch0].item()) > float(cur_probs[f_ch0].item())
        for step_j in range(len(sc.target_attr) + 1):
            pred_id = int(cur_probs.argmax().item())
            if step_j == 0 and pred_id == t_ch0:
                first_ok = True
            if step_j == bif:
                bif_ok = pred_id == t_bif
                if bif > 0:
                    afc_ok = float(cur_probs[t_bif].item()) > float(cur_probs[f_bif].item())
            if pred_id in (codec.eos_id, codec.tok_to_id["."]):
                stopped = True
                break
            ch = codec.tokens[pred_id]
            gen_chars.append(ch if len(ch) == 1 else "?")
            # Teacher-free autoregressive step using generated char
            cur_counts, _ = sub.step_char_frame(
                pred_id, allow_hip_write=False, allow_hip_read=use_read, ret_gain=ret_gain
            )
            cur_probs = _decode_probs(sub, cur_counts)

        gen_str = "".join(gen_chars)
        exact = gen_str == sc.target_attr

        stats["n"] += 1
        stats["strict_2afc"] += int(afc_ok)
        stats["first_char_ok"] += int(first_ok)
        stats["first_bif_ok"] += int(bif_ok)
        stats["full_attr_exact"] += int(exact)
        stats["auto_stop_ok"] += int(stopped)
        bt = stats["by_type"].setdefault(sc.pair_type, {"n": 0, "afc": 0, "bif": 0, "exact": 0})
        bt["n"] += 1
        bt["afc"] += int(afc_ok)
        bt["bif"] += int(bif_ok)
        bt["exact"] += int(exact)

    # Assert strict long-term freeze across all 200 scenarios!
    sub.assert_long_term_frozen(lt_snap, atol=0.0)
    n = max(1, stats["n"])
    return {
        "mode": mode,
        "n": stats["n"],
        "strict_2afc": stats["strict_2afc"] / n,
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
                "strict_2afc": v["afc"] / max(1, v["n"]),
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
        s_writes = []
        mu_keys = []
        s_cons = []
        re_rec = 0
        for tid in sub.codec.encode_ids(sent):
            _, tel = sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True)
            if tel.action != "none":
                actions.append(tel.action)
            s_writes.append(tel.s_write)
            mu_keys.append(tel.mu_key)
            s_cons.append(tel.s_cons)
            re_rec += int(tel.used_mismatch_re_recruit)
        trace.append(
            {
                "sentence": sent,
                "role": role,
                "expected": expected,
                "actions": actions,
                "n_re_recruit": re_rec,
                "max_s_write": float(max(s_writes) if s_writes else 0.0),
                "max_mu_key": float(max(mu_keys) if mu_keys else 0.0),
                "mean_s_cons": float(np.mean(s_cons) if s_cons else 0.0),
                "n_immature": int((sub.hip.stage == 1).sum().item()),
                "n_mature": int((sub.hip.stage == 2).sum().item()),
            }
        )
    return trace


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seeds = [201, 202]
    n_scenarios = 64  # fast dev probe; scale to 200 if signal passes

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
            # Align W_{hip->ctx} -> P_char_out with task-free single-char echo
            sub.train_echo_alignment(n_epochs=60, seed=s)
            scenarios = build_e2_scenarios(seed=s, n_scenarios=n_scenarios)
            intact = eval_scenario_set(sub, scenarios, mode="intact")
            reset_q = eval_scenario_set(sub, scenarios, mode="reset_before_query")
            dis_idx = eval_scenario_set(sub, scenarios, mode="disable_index")
            shuf = eval_scenario_set(sub, scenarios, mode="shuffled_pretrace")
            trace5 = run_codex_5sentence_trace(sub) if arm_name == "C_default_128_lif" and s == 201 else []
            arm_rows.append(
                {
                    "seed": s,
                    "ledger": matched_budget_summary(cfg),
                    "intact": intact,
                    "reset_before_query": reset_q,
                    "disable_index": dis_idx,
                    "shuffled_pretrace": shuf,
                    "codex_5sent": trace5,
                }
            )
        mean_afc = float(np.mean([r["intact"]["strict_2afc"] for r in arm_rows]))
        mean_bif = float(np.mean([r["intact"]["first_bifurcation_acc"] for r in arm_rows]))
        mean_ex = float(np.mean([r["intact"]["full_attr_exact"] for r in arm_rows]))
        mean_rst = float(np.mean([r["reset_before_query"]["strict_2afc"] for r in arm_rows]))
        mean_shf = float(np.mean([r["shuffled_pretrace"]["strict_2afc"] for r in arm_rows]))
        mean_dis = float(np.mean([r["disable_index"]["strict_2afc"] for r in arm_rows]))
        print(
            f"[E2] {arm_name:20s} | 2AFC={mean_afc:.3f} (rst={mean_rst:.3f} dis={mean_dis:.3f} shf={mean_shf:.3f}) | "
            f"bif={mean_bif:.3f} exact={mean_ex:.3f} | "
            f"plas={arm_rows[0]['ledger']['plastic_fast_params']:,}"
        )
        all_out.append({"arm": arm_name, "per_seed": arm_rows})

    out_dir = ROOT / "results" / "bio_0.5"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e2_oneshot_results.json"
    out_path.write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 2), "device": device, "n_scenarios": n_scenarios, "arms": all_out}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
