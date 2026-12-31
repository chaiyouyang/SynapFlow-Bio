"""Bio 0.5.1 E1: 5-Level Echo/Recovery (P0-C) & Shadow Cortex Diagnostic (P0-A)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synapflow_bio.bio05 import Bio05Config, Bio05CorticoIndexSubstrate

ASCII_TEST = [chr(ch) for ch in range(97, 123)] + [" ", "."]


@torch.no_grad()
def _score_v128_items(
    sub: Bio05CorticoIndexSubstrate,
    items: list[tuple[int, torch.Tensor, torch.Tensor]],  # (tid, v_hat_128, y_true_128)
    in_context: bool = False,
    ret_gain: float = 2.0,
    seed: int = 201,
    cut_ctx_to_out: bool = False,
    silence_char_out: bool = False,
) -> dict[str, float]:
    c = sub.cfg
    sl_cf, sl_co, sl_ci = sub.cortex.sl_ctx_fast, sub.cortex.sl_char_out, sub.cortex.sl_char_in
    n_ret_ticks = c.t_frame - (c.t_hip_burst_tick + c.delay_exc) + 1
    ascii_ids = [sub.codec.tok_to_id[ch] for ch in ASCII_TEST]
    w_ov = None
    if cut_ctx_to_out:
        w_ov = sub.cortex.syn_w.clone()
        w_ov[sub.cortex.mask_src_ctx & sub.cortex.mask_dst_out] = 0.0
    rng = torch.Generator(device=sub.device)
    rng.manual_seed(int(seed) + 9901)

    cos_l, gain_l, hip_t1_l, margin_l, silent_l, tie_l, emit_l = [], [], [], [], [], [], []
    for tid, v_hat, y_true in items:
        vn = float(v_hat.norm().item())
        yn = float(y_true.norm().item())
        cos_l.append(float(torch.dot(v_hat, y_true).item() / (vn * yn)) if vn > 1e-6 and yn > 1e-6 else 0.0)
        gain_l.append(float((v_hat * y_true).sum().item() / (y_true.sum().item() + 1e-8)))
        hip_t1_l.append(float(int((sub.in_table @ v_hat).argmax().item()) == tid) if vn > 1e-6 else 0.0)

        sub.cortex.reset_dynamics(reset_wm=True, reset_fast=False)
        if in_context:
            for _p in range(4):
                pid = ascii_ids[int(torch.randint(0, len(ascii_ids), (), generator=rng, device=sub.device).item())]
                ext_p = torch.zeros(sub.cortex.n_total, device=sub.device, dtype=torch.float32)
                ext_p[sl_ci] = sub.cortex.codec.encode_char_spike(pid, sub.device)
                for _pt in range(4):
                    sub.cortex.step_one_tick(ext_current=ext_p, tick_in_frame=_pt, w_override=w_ov)

        ret_drive = sub._compute_ret_drive(v_hat, ret_gain=ret_gain, sparse_k=64)
        ext = torch.zeros(sub.cortex.n_total, device=sub.device, dtype=torch.float32)
        ext[sl_cf] = ret_drive
        counts = torch.zeros(c.n_char_out, device=sub.device, dtype=torch.float32)
        for _t in range(n_ret_ticks):
            spk = sub.cortex.step_one_tick(ext_current=ext, tick_in_frame=7 + _t, w_override=w_ov)
            if silence_char_out:
                spk[sl_co] = 0.0
            counts = counts + spk[sl_co]
        pop = counts[: c.vocab_size * c.pop_k].reshape(c.vocab_size, c.pop_k).sum(dim=1)
        tot = float(pop.sum().item())
        if tot <= 0.0:
            silent_l.append(1.0)
            tie_l.append(1.0)
            margin_l.append(0.0)
            emit_l.append(0.0)
        else:
            silent_l.append(0.0)
            top2 = torch.topk(pop, k=2)
            t1v, t2v = float(top2.values[0].item()), float(top2.values[1].item())
            margin_l.append(t1v - t2v)
            tie_l.append(1.0 if t1v == t2v else 0.0)
            emit_l.append(1.0 if int(top2.indices[0].item()) == tid and t1v > t2v else 0.0)

    return {
        "cos_128": float(np.mean(cos_l)),
        "proj_gain": float(np.mean(gain_l)),
        "hip128_top1": float(np.mean(hip_t1_l)),
        "ctx_margin": float(np.mean(margin_l)),
        "silent_rate": float(np.mean(silent_l)),
        "tie_rate": float(np.mean(tie_l)),
        "e2e_emit_acc": float(np.mean(emit_l)),
    }


@torch.no_grad()
def run_e1_seed(seed: int, device: str = "cuda:0", n_epochs: int = 120) -> dict[str, object]:
    cfg = Bio05Config(seed=seed, device=device, readout_mode="cortical_128", ret_gain=2.0)
    sub = Bio05CorticoIndexSubstrate(cfg, device=device)

    train_info = sub.train_echo_alignment(
        n_epochs=n_epochs, seed=seed, ret_gain=2.0, include_in_context=True
    )
    lt_snap = sub.snapshot_long_term()

    ascii_ids = [sub.codec.tok_to_id[ch] for ch in ASCII_TEST]

    # Level 1: Ideal 128-dim code (blank & in-context)
    ideal_items = [(tid, sub.in_table[tid], sub.in_table[tid]) for tid in ascii_ids]
    l1_blank = _score_v128_items(sub, ideal_items, in_context=False, seed=seed)
    l1_inctx = _score_v128_items(sub, ideal_items, in_context=True, seed=seed)
    l1_cut = _score_v128_items(sub, ideal_items, in_context=False, seed=seed, cut_ctx_to_out=True)
    l1_sil = _score_v128_items(sub, ideal_items, in_context=False, seed=seed, silence_char_out=True)

    # Level 2: Varied amplitude ideal code input
    l2_amp = {}
    for sc in (0.5, 0.75, 1.0, 1.25):
        amp_items = [(tid, sub.in_table[tid] * sc, sub.in_table[tid]) for tid in ascii_ids]
        l2_amp[f"scale_{sc}"] = _score_v128_items(sub, amp_items, in_context=False, seed=seed)

    # Level 3: Real single-shot write + oracle index recovery (norm_off vs norm_on)
    l3_oracle = {}
    test_chars = ["r", "b", "g", "p", "a", "o", "u", "e", "k", "f"]
    for use_norm in (False, True):
        hip = sub.hip
        old_n = hip.cfg.use_energy_norm
        hip.cfg.use_energy_norm = use_norm
        hip.reset_episodic_transient(reset_wk_to_init=True, reset_keys=True)
        items = []
        for idx_i, ch in enumerate(test_chars):
            tid = sub.codec.tok_to_id[ch]
            y_128 = sub.in_table[tid]
            gk = torch.Generator(device=sub.device)
            gk.manual_seed(seed * 100 + idx_i)
            ck = torch.randn(cfg.d_key, generator=gk, device=sub.device)
            ck = ck / (ck.norm() + 1e-8)
            hip.enqueue_retrieval_burst_tick6(ck)
            hip.encode_step_enc_window(y_128, torch.zeros_like(y_128), force_write_plateau=1.0)
            hip.enqueue_retrieval_burst_tick6(ck)
            hip.step_retrieval_interneuron_tick7()
            items.append((tid, hip.readout_hip_val_tick8().clone(), y_128))
        hip.cfg.use_energy_norm = old_n
        l3_oracle["norm_on" if use_norm else "norm_off"] = _score_v128_items(sub, items, in_context=False, seed=seed)

    # Level 4: Real context autonomous retrieval (single fact, 0 distractors)
    pairs_l4 = [("dax", "fep"), ("niv", "kal"), ("bop", "red"), ("zuk", "blu"), ("miv", "gre"), ("tor", "pin")]
    items_l4 = []
    for ent, attr in pairs_l4:
        sub.reset_for_new_prompt(keep_memories=False, new_time=True)
        for tid in sub.codec.encode_ids(f"A {ent} is {attr}."):
            sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True, ret_gain=2.0)
        sub.reset_for_new_prompt(keep_memories=True, new_time=False)
        for tid in sub.codec.encode_ids(f"A {ent} is "):
            sub.step_char_frame(tid, allow_hip_write=False, allow_hip_read=True, ret_gain=2.0)
        t0 = sub.codec.tok_to_id[attr[0]]
        items_l4.append((t0, sub.hip.last_v_hat.clone(), sub.in_table[t0]))
    l4_single = _score_v128_items(sub, items_l4, in_context=True, seed=seed)

    # Level 5: Real context autonomous retrieval WITH interference (2 facts + 3 distractors)
    items_l5 = []
    shadow_diags = []
    for i in range(0, len(pairs_l4), 2):
        (e1, a1), (e2, a2) = pairs_l4[i], pairs_l4[i + 1]
        sub.reset_for_new_prompt(keep_memories=False, new_time=True)
        for s_txt in (
            f"A {e1} is {a1}.",
            f"A {e2} is {a2}.",
            "the wind blows softly.",
            "a river runs south.",
            "night falls quietly.",
        ):
            sub.reset_for_new_prompt(keep_memories=True, new_time=False)
            for tid in sub.codec.encode_ids(s_txt):
                sub.step_char_frame(tid, allow_hip_write=True, allow_hip_read=True, ret_gain=2.0)
        for q_ent, q_attr in ((e1, a1), (e2, a2)):
            sub.reset_for_new_prompt(keep_memories=True, new_time=False)
            q_ids = sub.codec.encode_ids(f"A {q_ent} is ")
            for qi, tid in enumerate(q_ids):
                if qi == len(q_ids) - 1:
                    # P0-A shadow cortex diagnostic at the exact query bifurcation!
                    shadow_diags.append(sub.shadow_cortex_diagnostic(tid, ret_gain=2.0))
                else:
                    sub.step_char_frame(tid, allow_hip_write=False, allow_hip_read=True, ret_gain=2.0)
            t0 = sub.codec.tok_to_id[q_attr[0]]
            items_l5.append((t0, sub.hip.last_v_hat.clone(), sub.in_table[t0]))
    l5_interf = _score_v128_items(sub, items_l5, in_context=True, seed=seed)

    p0a = {
        k: float(np.mean([d[k] for d in shadow_diags]))
        for k in ("tv_early_vs_true", "l1_early_vs_true", "kl_early_vs_true", "surprisal_abs_diff", "hip_shift_tv_true")
    }
    sub.assert_long_term_frozen(lt_snap, atol=0.0)
    return {
        "seed": seed,
        "train_echo_final": float(train_info["echo_acc"]),
        "l1_ideal_blank": l1_blank,
        "l1_ideal_inctx": l1_inctx,
        "l1_cut_ctx_to_out": l1_cut["e2e_emit_acc"],
        "l1_silence_char_out": l1_sil["e2e_emit_acc"],
        "l2_varied_amp": l2_amp,
        "l3_oracle": l3_oracle,
        "l4_single_fact": l4_single,
        "l5_interference": l5_interf,
        "p0a_shadow": p0a,
    }


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seeds = [201, 202, 203, 204, 205]
    rows = []
    for s in seeds:
        r = run_e1_seed(s, device=device, n_epochs=90)
        print(
            f"[E1] s={s} | L1 blank={r['l1_ideal_blank']['e2e_emit_acc']:.3f} inctx={r['l1_ideal_inctx']['e2e_emit_acc']:.3f} "
            f"(cut={r['l1_cut_ctx_to_out']:.2f} sil={r['l1_silence_char_out']:.2f}) | "
            f"L3 off={r['l3_oracle']['norm_off']['e2e_emit_acc']:.2f} on={r['l3_oracle']['norm_on']['e2e_emit_acc']:.2f} "
            f"(gain={r['l3_oracle']['norm_on']['proj_gain']:.3f}) | "
            f"L4 t1={r['l4_single_fact']['hip128_top1']:.2f} em={r['l4_single_fact']['e2e_emit_acc']:.2f} | "
            f"L5 t1={r['l5_interference']['hip128_top1']:.2f} em={r['l5_interference']['e2e_emit_acc']:.2f} | "
            f"P0A tv={r['p0a_shadow']['tv_early_vs_true']:.3f} ds={r['p0a_shadow']['surprisal_abs_diff']:.3f}",
            flush=True,
        )
        rows.append(r)

    def m(path_fn):
        return float(np.mean([path_fn(r) for r in rows]))

    summary = {
        "l1_blank_emit": m(lambda r: r["l1_ideal_blank"]["e2e_emit_acc"]),
        "l1_inctx_emit": m(lambda r: r["l1_ideal_inctx"]["e2e_emit_acc"]),
        "l2_s050_emit": m(lambda r: r["l2_varied_amp"]["scale_0.5"]["e2e_emit_acc"]),
        "l2_s075_emit": m(lambda r: r["l2_varied_amp"]["scale_0.75"]["e2e_emit_acc"]),
        "l2_s100_emit": m(lambda r: r["l2_varied_amp"]["scale_1.0"]["e2e_emit_acc"]),
        "l2_s125_emit": m(lambda r: r["l2_varied_amp"]["scale_1.25"]["e2e_emit_acc"]),
        "l3_norm_off_gain": m(lambda r: r["l3_oracle"]["norm_off"]["proj_gain"]),
        "l3_norm_off_emit": m(lambda r: r["l3_oracle"]["norm_off"]["e2e_emit_acc"]),
        "l3_norm_on_gain": m(lambda r: r["l3_oracle"]["norm_on"]["proj_gain"]),
        "l3_norm_on_cos": m(lambda r: r["l3_oracle"]["norm_on"]["cos_128"]),
        "l3_norm_on_emit": m(lambda r: r["l3_oracle"]["norm_on"]["e2e_emit_acc"]),
        "l4_hip_top1": m(lambda r: r["l4_single_fact"]["hip128_top1"]),
        "l4_emit": m(lambda r: r["l4_single_fact"]["e2e_emit_acc"]),
        "l5_hip_top1": m(lambda r: r["l5_interference"]["hip128_top1"]),
        "l5_emit": m(lambda r: r["l5_interference"]["e2e_emit_acc"]),
        "p0a_tv_early_vs_true": m(lambda r: r["p0a_shadow"]["tv_early_vs_true"]),
        "p0a_kl_early_vs_true": m(lambda r: r["p0a_shadow"]["kl_early_vs_true"]),
        "p0a_surprisal_abs_diff": m(lambda r: r["p0a_shadow"]["surprisal_abs_diff"]),
        "p0a_hip_shift_tv": m(lambda r: r["p0a_shadow"]["hip_shift_tv_true"]),
    }
    print(f"[E1 SUMMARY] {summary}", flush=True)
    out_dir = ROOT / "results" / "bio_0.5.1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e1_5level_results.json"
    out_path.write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 2), "device": device, "summary": summary, "per_seed": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_path} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
