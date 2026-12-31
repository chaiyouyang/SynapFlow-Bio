"""Bio 0.5 E1: Sensorimotor Echo Alignment & Oracle-Index 128-dim Recovery (Spec §8, BIO-0057)."""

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


@torch.no_grad()
def run_e1_seed(seed: int, device: str = "cuda:0") -> dict[str, object]:
    cfg = Bio05Config(seed=seed, device=device, readout_mode="cortical_128")
    sub = Bio05CorticoIndexSubstrate(cfg, device=device)

    # 1) Cold-start sensorimotor echo alignment (task-free random single ASCII chars)
    echo_before = sub.eval_echo_alignment()
    train_info = sub.train_echo_alignment(n_epochs=60, seed=seed)
    echo_after = sub.eval_echo_alignment()
    echo_cut = sub.eval_echo_alignment(cut_ctx_to_out=True)
    echo_sil = sub.eval_echo_alignment(silence_char_out=True)

    # Freeze long-term state strictly after E1 echo alignment (BIO-0057 Fix #3)
    lt_snap = sub.snapshot_long_term()

    # 2) Oracle-index single-shot write + recovery: energy_norm=True vs False
    test_chars = ["r", "b", "g", "p", "a", "o", "u", "e", "k", "f"]
    norm_results: dict[str, dict[str, float]] = {}
    for use_norm in (False, True):
        c_cfg = Bio05Config(seed=seed, device=device, use_energy_norm=use_norm, eta_v_imm=0.75)
        hip = sub.hip
        hip.cfg = c_cfg
        hip.reset_episodic_transient(reset_wk_to_init=True, reset_keys=True)

        cos_list = []
        gain_list = []
        items_for_echo: list[tuple[int, torch.Tensor]] = []
        for idx_i, ch in enumerate(test_chars):
            tid = sub.codec.tok_to_id[ch]
            y_128 = sub.in_table[tid]
            # Independent random oracle key per char (isolates E1 write/recovery from E0!)
            gen_k = torch.Generator(device=sub.device)
            gen_k.manual_seed(seed * 100 + idx_i)
            c_key = torch.randn(c_cfg.d_key, generator=gen_k, device=sub.device)
            c_key = c_key / (c_key.norm() + 1e-8)

            # Encode: single-shot write using oracle-retrieved index h*
            hip.enqueue_retrieval_burst_tick6(c_key)
            hip.encode_step_enc_window(y_128, torch.zeros_like(y_128), force_write_plateau=1.0)

            # Retrieve with the exact same oracle key c_key
            hip.enqueue_retrieval_burst_tick6(c_key)
            hip.step_retrieval_interneuron_tick7()
            v_hat = hip.readout_hip_val_tick8()

            v_norm = float(v_hat.norm().item())
            y_norm = float(y_128.norm().item())
            cos_v = float(torch.dot(v_hat, y_128).item() / (v_norm * y_norm)) if v_norm > 1e-6 else 0.0
            gain_v = float((v_hat * y_128).sum().item() / (y_128.sum().item() + 1e-8))
            cos_list.append(cos_v)
            gain_list.append(gain_v)
            items_for_echo.append((tid, v_hat.clone()))

        e2e_acc = sub.eval_echo_alignment(custom_v128_list=items_for_echo)
        e2e_cut = sub.eval_echo_alignment(cut_ctx_to_out=True, custom_v128_list=items_for_echo)
        norm_results["norm_on" if use_norm else "norm_off"] = {
            "mean_cos_128": float(np.mean(cos_list)),
            "mean_proj_gain": float(np.mean(gain_list)),
            "e2e_cortical_emit_acc": float(e2e_acc),
            "e2e_cut_ctx_to_out": float(e2e_cut),
        }

    # Verify zero long-term drift during E1 episodic tests
    drifts = sub.assert_long_term_frozen(lt_snap, atol=0.0)
    return {
        "seed": seed,
        "echo_before": float(echo_before),
        "echo_train_final": float(train_info["echo_acc"]),
        "echo_after": float(echo_after),
        "echo_cut_ctx_to_out": float(echo_cut),
        "echo_silence_char_out": float(echo_sil),
        "n_c2o_syn": int(train_info["n_c2o_syn"]),
        "oracle_recovery": norm_results,
        "lt_drifts": drifts,
    }


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seeds = [201, 202, 203]
    rows = []
    for s in seeds:
        r = run_e1_seed(s, device=device)
        no = r["oracle_recovery"]["norm_off"]
        on = r["oracle_recovery"]["norm_on"]
        print(
            f"[E1] seed={s} | echo: {r['echo_before']:.2f}->{r['echo_after']:.2f} "
            f"(cut={r['echo_cut_ctx_to_out']:.2f} sil={r['echo_silence_char_out']:.2f}) | "
            f"norm_off: gain={no['mean_proj_gain']:.3f} cos={no['mean_cos_128']:.3f} emit={no['e2e_cortical_emit_acc']:.2f} | "
            f"norm_on: gain={on['mean_proj_gain']:.3f} cos={on['mean_cos_128']:.3f} emit={on['e2e_cortical_emit_acc']:.2f}"
        )
        rows.append(r)

    summary = {
        "echo_after_mean": float(np.mean([r["echo_after"] for r in rows])),
        "norm_off_gain": float(np.mean([r["oracle_recovery"]["norm_off"]["mean_proj_gain"] for r in rows])),
        "norm_off_cos": float(np.mean([r["oracle_recovery"]["norm_off"]["mean_cos_128"] for r in rows])),
        "norm_off_emit": float(np.mean([r["oracle_recovery"]["norm_off"]["e2e_cortical_emit_acc"] for r in rows])),
        "norm_on_gain": float(np.mean([r["oracle_recovery"]["norm_on"]["mean_proj_gain"] for r in rows])),
        "norm_on_cos": float(np.mean([r["oracle_recovery"]["norm_on"]["mean_cos_128"] for r in rows])),
        "norm_on_emit": float(np.mean([r["oracle_recovery"]["norm_on"]["e2e_cortical_emit_acc"] for r in rows])),
    }
    print(f"[E1 SUMMARY] {summary}")
    out_dir = ROOT / "results" / "bio_0.5"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e1_echo_recovery_results.json"
    out_path.write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 2), "device": device, "summary": summary, "per_seed": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
