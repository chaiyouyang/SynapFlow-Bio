"""Bio 0.4.1 Stage M3: pure-spike autoregressive English generation (4 separated columns + CI audit)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio041 import Bio041Config, Provenance, SpikingSubstrate041

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.1" / "m3_results.json"
SEEDS = [301, 302, 303]

# Small unambiguous pure-English training sentences (<EOS> terminates autoregressively)
TRAIN_SENTENCES = [
    "dax is a fruit.",
    "wug is red.",
    "blick is a tool.",
    "zorp is green.",
]

SEEN_EVAL = [
    ("dax", " is a fruit."),
    ("wug", " is red."),
    ("blick", " is a tool."),
    ("zorp", " is green."),
]

UNSEEN_PREFIX_EVAL = [
    ("ax is ", "a fruit."),
    ("ug is ", "red."),
    ("ick is ", "a tool."),
    ("orp is ", "green."),
]

UNSEEN_ENTITY_EVAL = [
    ("mip is ", ""),
    ("fep is ", ""),
    ("dax and wug ", ""),
]


def char_prefix_match(pred: str, target: str) -> float:
    if not target:
        return 0.0
    hits = sum(1 for a, b in zip(pred, target) if a == b)
    return hits / len(target)


def run_seed(seed: int, epochs: int = 90) -> dict[str, object]:
    cfg = Bio041Config(
        seed=seed,
        device="cuda:0",
        ei_profile="balanced_80_20",
        brunel_calibrated=True,
        t_frame=10,
        g_inh=1.0,
        bg_drive=0.24,
        bg_noise_std=0.04,
        eta_readout=0.24,
        eta_hidden=0.045,
        eta_inh=0.012,
        temp_sm=1.8,
        max_gen_len=24,
    )
    net = SpikingSubstrate041(cfg)
    rng = np.random.default_rng(seed + 77)

    # Pure teacher-forced next-char local e-prop training (ZERO string templates, ZERO external matrices)
    losses: list[float] = []
    for _ in range(epochs):
        order = rng.permutation(len(TRAIN_SENTENCES))
        ep_loss = 0.0
        n_steps = 0
        for idx in order:
            sent = TRAIN_SENTENCES[int(idx)]
            ids = net.codec.encode_ids(sent, add_bos=False, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal, _ = net.run_frame_char(ids[pos], add_noise=True, reset_elig_on_start=False)
                st = net.apply_eprop_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)
                ep_loss += st["loss_ce"]
                n_steps += 1
        losses.append(ep_loss / max(1, n_steps))

    # 1. Seen replay (autoregressive P_char_out -> P_char_in)
    seen_rows = []
    for prompt, expected in SEEN_EVAL:
        gen = net.generate_from_spikes(prompt, max_len=20, add_noise=False)
        seen_rows.append(
            {
                **gen,
                "expected": expected,
                "exact_match": gen["text"] == expected,
                "char_acc": char_prefix_match(str(gen["text"]), expected),
            }
        )

    # 2. Unseen prefix continuation
    pref_rows = []
    for prompt, expected in UNSEEN_PREFIX_EVAL:
        gen = net.generate_from_spikes(prompt, max_len=20, add_noise=False)
        pref_rows.append(
            {
                **gen,
                "expected": expected,
                "exact_match": gen["text"] == expected,
                "char_acc": char_prefix_match(str(gen["text"]), expected),
            }
        )

    # 3. Unseen entity composition (no expected string — honest qualitative + stop logging)
    ent_rows = []
    for prompt, _ in UNSEEN_ENTITY_EVAL:
        gen = net.generate_from_spikes(prompt, max_len=20, add_noise=False)
        ent_rows.append(gen)

    # 4. CI silence audit on ALL seen prompts (theta[P_char_out] = 1e6 -> MUST emit empty + silent)
    sil_ok = 0
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        for prompt, _ in SEEN_EVAL:
            g_sil = net.generate_from_spikes(prompt, max_len=20, add_noise=False)
            if g_sil["text"] == "" and g_sil["stop_reason"] == "silent":
                sil_ok += 1

    # Separate stop breakdown across ALL seen + unseen_prefix + unseen_entity generations
    all_gens = seen_rows + pref_rows + ent_rows
    stop_counts = {"eos": 0, "silent": 0, "hard_cutoff": 0}
    for g in all_gens:
        stop_counts[str(g["stop_reason"])] += 1

    return {
        "seed": seed,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "seen_exact_match": float(np.mean([r["exact_match"] for r in seen_rows])),
        "seen_char_acc": float(np.mean([r["char_acc"] for r in seen_rows])),
        "unseen_prefix_exact_match": float(np.mean([r["exact_match"] for r in pref_rows])),
        "unseen_prefix_char_acc": float(np.mean([r["char_acc"] for r in pref_rows])),
        "autonomous_stop_counts": stop_counts,
        "eos_stop_frac": stop_counts["eos"] / max(1, len(all_gens)),
        "silent_stop_frac": stop_counts["silent"] / max(1, len(all_gens)),
        "hard_cutoff_frac": stop_counts["hard_cutoff"] / max(1, len(all_gens)),
        "ci_silence_audit_pass_frac": sil_ok / len(SEEN_EVAL),
        "seen_samples": seen_rows,
        "unseen_prefix_samples": pref_rows,
        "unseen_entity_samples": ent_rows,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for M3"
    torch.cuda.set_device(0)
    t0 = time.perf_counter()

    runs = []
    for seed in SEEDS:
        r = run_seed(seed)
        runs.append(r)
        sc = r["autonomous_stop_counts"]
        print(
            f"seed={seed} | loss {r['loss_first']:.3f}->{r['loss_last']:.3f} "
            f"| seen_exact={r['seen_exact_match']:.2f} seen_ch={r['seen_char_acc']:.2f} "
            f"| pref_exact={r['unseen_prefix_exact_match']:.2f} pref_ch={r['unseen_prefix_char_acc']:.2f} "
            f"| stop(eos={sc['eos']}, sil={sc['silent']}, cut={sc['hard_cutoff']}) "  # type: ignore[index]
            f"| ci_sil={r['ci_silence_audit_pass_frac']:.2f}"
        )
        for s in r["seen_samples"]:  # type: ignore[attr-defined]
            print(f"    [seen] {s['prompt']!r} -> {s['text']!r} (exp={s['expected']!r}, stop={s['stop_reason']})")
        for s in r["unseen_entity_samples"]:  # type: ignore[attr-defined]
            print(f"    [unseen_ent] {s['prompt']!r} -> {s['text']!r} (stop={s['stop_reason']})")

    summary = {
        "loss_first": float(np.mean([r["loss_first"] for r in runs])),
        "loss_last": float(np.mean([r["loss_last"] for r in runs])),
        "seen_exact_match": float(np.mean([r["seen_exact_match"] for r in runs])),
        "seen_char_acc": float(np.mean([r["seen_char_acc"] for r in runs])),
        "unseen_prefix_exact_match": float(np.mean([r["unseen_prefix_exact_match"] for r in runs])),
        "unseen_prefix_char_acc": float(np.mean([r["unseen_prefix_char_acc"] for r in runs])),
        "eos_stop_frac": float(np.mean([r["eos_stop_frac"] for r in runs])),
        "silent_stop_frac": float(np.mean([r["silent_stop_frac"] for r in runs])),
        "hard_cutoff_frac": float(np.mean([r["hard_cutoff_frac"] for r in runs])),
        "ci_silence_audit_pass_frac": float(np.mean([r["ci_silence_audit_pass_frac"] for r in runs])),
    }
    peak_vram_mib = float(torch.cuda.max_memory_allocated(0) / (1024 * 1024))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "M3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "peak_vram_mib": peak_vram_mib,
        "elapsed_s": float(time.perf_counter() - t0),
        "summary": summary,
        "runs": runs,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s, peak VRAM {peak_vram_mib:.1f} MiB)")


if __name__ == "__main__":
    main()
