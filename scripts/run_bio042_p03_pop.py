"""Bio 0.4.2 Stage P0-3: population coding (k=1,4,8) x lateral WTA x output homeostasis ablation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio042 import Provenance, SynapGenesisConfig, SynapGenesisSubstrate

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.2" / "p03_pop_results.json"
SEEDS = [301, 302, 303]

BAL_12 = [
    ("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"),
    ("i", "j"), ("k", "l"), ("m", "n"), ("o", "p"),
    ("q", "r"), ("s", "t"), ("u", "v"), ("w", "x"),
]
SENT_4 = ["a cat is red.", "a dog is blue.", "a bird is green.", "a fish is gray."]


def eval_bal(net: SynapGenesisSubstrate, pairs: list[tuple[int, int]], tie_seed: int) -> dict[str, float]:
    rng = np.random.default_rng(tie_seed)
    hits = zeros = ties = 0
    margins: list[float] = []
    ctx_rates: list[float] = []
    sat_fracs: list[float] = []
    t0 = time.perf_counter()
    with net.eval_context():
        for x, y in pairs:
            net.reset_dynamics(reset_wm=True)
            seal = net.run_frame_char(x, add_noise=False, tie_mode="ttfs_tie", tie_rng=rng)
            dec = seal.decode
            margins.append(dec.margin)
            r_ctx = float(seal.ctx_act.mean().item())
            ctx_rates.append(r_ctx)
            sat_fracs.append(float((seal.frame_act[: net.n_exc] >= 0.425).float().mean().item()))
            if dec.is_zero:
                zeros += 1
            elif dec.is_tie:
                ties += 1
            if (not dec.is_zero) and dec.token_id == y:
                hits += 1
    dt = time.perf_counter() - t0
    n = len(pairs)
    return {
        "acc": hits / n,
        "zero_spike_rate": zeros / n,
        "tie_rate": ties / n,
        "mean_win_margin": float(np.mean(margins)),
        "e_rate_ctx": float(np.mean(ctx_rates)),
        "sat_frac": float(np.mean(sat_fracs)),
        "ms_per_tick": float(dt * 1000.0 / (n * net.cfg.t_frame)),
    }


def eval_sent_tf(net: SynapGenesisSubstrate, tie_seed: int) -> dict[str, float]:
    rng = np.random.default_rng(tie_seed)
    hits = ties = zeros = tot = 0
    with net.eval_context():
        for s in SENT_4:
            ids = net.codec.encode_ids(s, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=False, tie_mode="ttfs_tie", tie_rng=rng)
                tot += 1
                if seal.decode.is_zero:
                    zeros += 1
                elif seal.decode.is_tie:
                    ties += 1
                if (not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1]:
                    hits += 1
    return {
        "sent_tf_acc": hits / max(1, tot),
        "sent_tf_tie_rate": ties / max(1, tot),
        "sent_tf_zero_rate": zeros / max(1, tot),
    }


def run_combo(
    pop_k: int,
    expand_diag: bool,
    use_wta: bool,
    use_homeo: bool,
    seed: int,
) -> dict[str, object]:
    cfg = SynapGenesisConfig(
        seed=seed,
        device="cuda:0",
        pop_k=pop_k,
        expand_out_diag=expand_diag,
        t_frame=12,
        tau_min=2.0,
        tau_max=32.0,
        g_inh=1.0,
        bg_drive=0.24,
        bg_noise_std=0.04,
        eta_readout=0.24,
        eta_hidden=0.045,
        eta_inh=0.012,
        temp_sm=2.0,
        use_out_wta=use_wta,
        w_out_wta=0.28,
        use_out_homeo=use_homeo,
        eta_out_homeo=0.015,
        center_out_bias=use_homeo,
    )
    net = SynapGenesisSubstrate(cfg)
    pairs = [(net.codec.encode_ids(a)[0], net.codec.encode_ids(b)[0]) for a, b in BAL_12]
    rng = np.random.default_rng(seed + 101)

    # 1. Balanced 12-pair learning
    losses_b: list[float] = []
    for _ in range(45):
        ep_l = 0.0
        for idx in rng.permutation(len(pairs)):
            x, y = pairs[int(idx)]
            net.reset_dynamics(reset_wm=True)
            seal = net.run_frame_char(x, add_noise=True, tie_mode="ttfs_tie")
            st = net.apply_synapgenesis_update(seal, y, mode="hybrid", provenance=Provenance.REAL_ENV)
            ep_l += st["loss_ce"]
        losses_b.append(ep_l / len(pairs))
    bal_res = eval_bal(net, pairs, tie_seed=seed + 303)

    # 2. 4-sentence next-char teacher-forced learning (fresh network of same config)
    net_s = SynapGenesisSubstrate(cfg)
    rng_s = np.random.default_rng(seed + 202)
    losses_s: list[float] = []
    for _ in range(40):
        ep_l = 0.0
        ns = 0
        for idx in rng_s.permutation(len(SENT_4)):
            ids = net_s.codec.encode_ids(SENT_4[int(idx)], add_eos=True)
            net_s.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net_s.run_frame_char(ids[pos], add_noise=True, tie_mode="ttfs_tie")
                st = net_s.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)
                ep_l += st["loss_ce"]
                ns += 1
        losses_s.append(ep_l / max(1, ns))
    sent_res = eval_sent_tf(net_s, tie_seed=seed + 404)

    return {
        "pop_k": pop_k,
        "expand_diag": expand_diag,
        "n_total": net.n_total,
        "n_ctx": net.cfg.n_ctx,
        "use_wta": use_wta,
        "use_homeo": use_homeo,
        "seed": seed,
        "bal_loss_first": losses_b[0],
        "bal_loss_last": losses_b[-1],
        "sent_loss_first": losses_s[0],
        "sent_loss_last": losses_s[-1],
        **bal_res,
        **sent_res,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.set_device(0)
    t0 = time.perf_counter()

    grid: list[tuple[int, bool, bool, bool, str]] = []
    for k in (1, 4, 8):
        grid.append((k, False, False, False, f"eq_k{k}_pop_only"))
        grid.append((k, False, True, False, f"eq_k{k}_pop_wta"))
        grid.append((k, False, False, True, f"eq_k{k}_pop_homeo"))
        grid.append((k, False, True, True, f"eq_k{k}_pop_wta_homeo"))
    # Diagnostic fixed n_ctx=1708 expanded-output controls
    grid.append((4, True, True, True, "diag_k4_pop_wta_homeo"))
    grid.append((8, True, True, True, "diag_k8_pop_wta_homeo"))

    raw: dict[str, list[dict[str, object]]] = {}
    summaries: list[dict[str, object]] = []
    for k, exp_d, wta, homeo, label in grid:
        rows = [run_combo(k, exp_d, wta, homeo, s) for s in SEEDS]
        raw[label] = rows
        summ = {
            "label": label,
            "pop_k": k,
            "expand_diag": exp_d,
            "n_total": int(rows[0]["n_total"]),
            "n_ctx": int(rows[0]["n_ctx"]),
            "use_wta": wta,
            "use_homeo": homeo,
            "bal_acc": float(np.mean([float(r["acc"]) for r in rows])),
            "bal_loss_last": float(np.mean([float(r["bal_loss_last"]) for r in rows])),
            "bal_tie_rate": float(np.mean([float(r["tie_rate"]) for r in rows])),
            "bal_zero_rate": float(np.mean([float(r["zero_spike_rate"]) for r in rows])),
            "win_margin": float(np.mean([float(r["mean_win_margin"]) for r in rows])),
            "sent_tf_acc": float(np.mean([float(r["sent_tf_acc"]) for r in rows])),
            "sent_tf_tie_rate": float(np.mean([float(r["sent_tf_tie_rate"]) for r in rows])),
            "sent_loss_last": float(np.mean([float(r["sent_loss_last"]) for r in rows])),
            "e_rate_ctx": float(np.mean([float(r["e_rate_ctx"]) for r in rows])),
            "sat_frac": float(np.mean([float(r["sat_frac"]) for r in rows])),
            "ms_per_tick": float(np.mean([float(r["ms_per_tick"]) for r in rows])),
        }
        summaries.append(summ)
        print(
            f"{label:24s} | n={summ['n_total']}(ctx={summ['n_ctx']}) "
            f"| bal={summ['bal_acc']:.3f}(tie={summ['bal_tie_rate']:.3f},m={summ['win_margin']:.2f},l={summ['bal_loss_last']:.2f}) "
            f"| sent_tf={summ['sent_tf_acc']:.3f}(tie={summ['sent_tf_tie_rate']:.3f},l={summ['sent_loss_last']:.2f}) "
            f"| E={summ['e_rate_ctx']:.3f} sat={summ['sat_frac']:.3f}"
        )

    eq_summaries = [s for s in summaries if not s["expand_diag"]]
    best_eq = max(eq_summaries, key=lambda s: (float(s["sent_tf_acc"]) + float(s["bal_acc"]), -float(s["bal_tie_rate"])))
    print(f"\nBEST EQUAL-BUDGET CONFIG: {best_eq['label']}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(0) / (1024 * 1024)),
        "best_equal_budget": best_eq,
        "summaries": summaries,
        "raw": raw,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
