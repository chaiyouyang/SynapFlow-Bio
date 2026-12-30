"""Bio 0.4.5 Stage 2: P0-C per-character representation-to-generation bottleneck diagnosis (bg=0.24 vs bg=0.0, Dev Seeds [201..205])."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio045 import (
    Provenance,
    SynapGenesis045Config,
    SynapGenesis045Substrate,
    cosine_sim_np,
    eval_ridge_probe,
    fit_ridge_weights,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.5"
LEVELS = {
    "Level_A": [("cat ", "red"), ("dog ", "blue")],
    "Level_B": [("cat ", "is red."), ("dog ", "is blue.")],
    "Level_C": [("a cat", " is red."), ("a dog", " is blue.")],
}
# Index of the first target char that depends on entity identity ('r' vs 'b')
BIFURCATION_POS = {"Level_A": 0, "Level_B": 3, "Level_C": 4}


def train_level(net: SynapGenesis045Substrate, items: list[tuple[str, str]], epochs: int, seed: int) -> None:
    rng = np.random.default_rng(seed + 42)
    for ep in range(epochs):
        for idx in rng.permutation(len(items)):
            pfx, sfx = items[int(idx)]
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_mode="no_wm", add_noise=True, sample_idx=ep * 10 + int(idx), step_idx=pos)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, wm_mode="no_wm", reset_wm_traces=(pos == len(ids) - 2))


def diagnose_level_seed(bg_drive: float, level_name: str, seed: int, device: str) -> dict[str, object]:
    items = LEVELS[level_name]
    bpos = BIFURCATION_POS[level_name]
    epochs = {"Level_A": 120, "Level_B": 150, "Level_C": 160}[level_name]
    cfg = SynapGenesis045Config(seed=seed, device=device, t_frame=12, bg_drive=bg_drive, wm_mode="no_wm")
    net = SynapGenesis045Substrate(cfg)
    train_level(net, items, epochs=epochs, seed=seed)

    # Fit diagnostic-only linear probe on wrapped prompts (train: {"", "the "}, test: {"big ", "my "})
    tr_x, tr_y, te_x, te_y = [], [], [], []
    with net.eval_context():
        for ei, (pfx, _sfx) in enumerate(items):
            for wrap in ("", "the ", "big ", "my "):
                ids = net.codec.encode_ids(wrap + pfx)
                net.reset_dynamics(reset_wm=True)
                seal = None
                for pos, tid in enumerate(ids):
                    seal = net.step_frame_with_wm(tid, wm_mode="no_wm", add_noise=False, sample_idx=ei, step_idx=pos)
                assert seal is not None
                vec = seal.ctx_act.detach().cpu().numpy()
                if wrap in ("", "the "):
                    tr_x.append(vec); tr_y.append(ei)
                else:
                    te_x.append(vec); te_y.append(ei)
    mu, w_prb = fit_ridge_weights(np.stack(tr_x), np.array(tr_y, dtype=np.int64), n_classes=2, l2=1.0)
    prompt_probe_acc = eval_ridge_probe(np.stack(tr_x), np.array(tr_y, dtype=np.int64), np.stack(te_x), np.array(te_y, dtype=np.int64), n_classes=2)["test_acc"]

    # Trace TF vs Free-Gen per character
    id_r = net.codec.encode_ids("r")[0]
    id_b = net.codec.encode_ids("b")[0]
    exact_hits = 0
    bif_hits = 0
    bif_margins: list[float] = []
    first_err_pos: list[int] = []
    eos_errors = 0
    tie_rate_list: list[float] = []
    drift_l2_by_step: list[list[float]] = []
    drift_cos_by_step: list[list[float]] = []
    probe_ok_by_step: list[list[int]] = []

    with net.eval_context():
        for ei, (pfx, sfx) in enumerate(items):
            # Teacher-forced trace
            ids = net.codec.encode_ids(pfx + sfx, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True)
            tf_ctx = []
            for pos in range(len(ids) - 1):
                seal = net.step_frame_with_wm(ids[pos], wm_mode="no_wm", add_noise=False, sample_idx=ei, step_idx=pos)
                if pos >= start:
                    tf_ctx.append(seal.ctx_act.detach().cpu().numpy())

            # Free-generation trace
            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 5, add_noise=False, wm_mode="no_wm", sample_idx=ei)
            txt = str(g["text"])
            exact = (txt == sfx and g["stop_reason"] == "eos")
            exact_hits += int(exact)
            tie_rate_list.append(float(g["tie_steps"]) / max(1.0, float(g["total_gen_steps"])))  # type: ignore[arg-type]

            # First error position
            fe = -1
            for ci in range(max(len(txt), len(sfx))):
                if ci >= len(txt) or ci >= len(sfx) or txt[ci] != sfx[ci]:
                    fe = ci
                    break
            first_err_pos.append(fe)
            if (not exact) and g["stop_reason"] == "eos" and len(txt) < len(sfx):
                eos_errors += 1

            # Bifurcation char ('r' vs 'b') accuracy & spike margin
            tok_tr = g["tok_counts_trace"]
            if bpos < len(tok_tr):  # type: ignore[arg-type]
                tc = tok_tr[bpos]  # type: ignore[index]
                true_id, alt_id = (id_r, id_b) if ei == 0 else (id_b, id_r)
                bif_margins.append(float(tc[true_id] - tc[alt_id]))
                bif_hits += int(bpos < len(txt) and txt[bpos] == sfx[bpos])

            # Per-step drift & probe decodability
            fg_ctx = g["ctx_trace"]
            n_cmp = min(len(tf_ctx), len(fg_ctx))  # type: ignore[arg-type]
            d_l2, d_cos, p_ok = [], [], []
            for st in range(n_cmp):
                d_l2.append(float(np.linalg.norm(tf_ctx[st] - fg_ctx[st])))  # type: ignore[index]
                d_cos.append(cosine_sim_np(tf_ctx[st], fg_ctx[st]))  # type: ignore[index]
                pred_e = int(np.argmax((fg_ctx[st] - mu[0]) @ w_prb))  # type: ignore[index]
                p_ok.append(int(pred_e == ei))
            drift_l2_by_step.append(d_l2)
            drift_cos_by_step.append(d_cos)
            probe_ok_by_step.append(p_ok)

    max_s = max((len(x) for x in drift_l2_by_step), default=0)
    mean_drift_l2 = [float(np.mean([x[s] for x in drift_l2_by_step if s < len(x)])) for s in range(max_s)]
    mean_drift_cos = [float(np.mean([x[s] for x in drift_cos_by_step if s < len(x)])) for s in range(max_s)]
    mean_probe_curve = [float(np.mean([x[s] for x in probe_ok_by_step if s < len(x)])) for s in range(max_s)]

    # Classify primary bottleneck
    ex_r = exact_hits / len(items)
    bif_r = bif_hits / len(items)
    b_margin = float(np.mean(bif_margins)) if bif_margins else 0.0
    if prompt_probe_acc < 0.70:
        bottleneck = "encoding_failure"
    elif bpos < len(mean_probe_curve) and mean_probe_curve[bpos] < 0.70:
        bottleneck = "maintenance_failure"
    elif bif_r < 0.70 and b_margin <= 0.5:
        bottleneck = "readout_or_output_competition_failure"
    elif ex_r < 0.70 and bif_r >= 0.70:
        bottleneck = "autoregressive_error_accumulation"
    else:
        bottleneck = "none_or_mild"

    return {
        "bg_drive": bg_drive, "level": level_name, "seed": seed,
        "exact_rate": ex_r, "prompt_probe_acc": float(prompt_probe_acc),
        "bifurcation_acc": bif_r, "bifurcation_margin": b_margin,
        "eos_premature_rate": eos_errors / len(items),
        "tie_rate": float(np.mean(tie_rate_list)),
        "first_err_positions": first_err_pos,
        "drift_l2_curve": mean_drift_l2,
        "drift_cos_curve": mean_drift_cos,
        "gen_probe_curve": mean_probe_curve,
        "primary_bottleneck": bottleneck,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seeds", default="201,202,203,204,205")
    parser.add_argument("--out", default=str(OUT_DIR / "s2_char_diag_results.json"))
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
    t0 = time.perf_counter()

    results, summaries = {}, {}
    for bg in (0.24, 0.0):
        for lvl in ("Level_A", "Level_B", "Level_C"):
            key = f"bg_{bg:.2f}__{lvl}"
            rows = [diagnose_level_seed(bg, lvl, s, dev) for s in seeds]
            results[key] = rows
            bns = [str(r["primary_bottleneck"]) for r in rows]
            sm = {
                "exact_mean": float(np.mean([float(r["exact_rate"]) for r in rows])),
                "prompt_probe_mean": float(np.mean([float(r["prompt_probe_acc"]) for r in rows])),
                "bifurcation_acc_mean": float(np.mean([float(r["bifurcation_acc"]) for r in rows])),
                "bifurcation_margin_mean": float(np.mean([float(r["bifurcation_margin"]) for r in rows])),
                "eos_premature_mean": float(np.mean([float(r["eos_premature_rate"]) for r in rows])),
                "tie_rate_mean": float(np.mean([float(r["tie_rate"]) for r in rows])),
                "bottleneck_counts": {k: bns.count(k) for k in sorted(set(bns))},
            }
            summaries[key] = sm
            print(f"  {key:18s} | ex={sm['exact_mean']:.2f} prb={sm['prompt_probe_mean']:.2f} bif={sm['bifurcation_acc_mean']:.2f} (margin={sm['bifurcation_margin_mean']:+.2f}) tie={sm['tie_rate_mean']:.2f} eos_pre={sm['eos_premature_mean']:.2f} | {sm['bottleneck_counts']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "S2_P0C_char_diag",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds, "elapsed_s": float(time.perf_counter() - t0),
        "summaries": summaries, "raw": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
