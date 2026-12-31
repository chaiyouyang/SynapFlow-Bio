"""Bio 0.5 E0: Index Consistency & Separation Diagnostic (Spec §8 P0-1, BIO-0057)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synapflow_bio.bio05 import Bio05Config, Bio05CorticoIndexSubstrate, build_e0_benchmark


def jaccard_and_overlap(a: set[int], b: set[int]) -> tuple[int, float]:
    if not a and not b:
        return 0, 0.0
    ov = len(a.intersection(b))
    union = len(a.union(b))
    return ov, (ov / union if union > 0 else 0.0)


@torch.no_grad()
def encode_prompt_key_and_idx(sub: Bio05CorticoIndexSubstrate, prompt: str) -> tuple[torch.Tensor, set[int], int]:
    sub.reset_for_new_prompt(keep_memories=False, new_time=False)
    ids = sub.codec.encode_ids(prompt)
    for tid in ids:
        sub.step_char_frame(tid, allow_hip_write=False, allow_hip_read=False)
    c_key = sub.hip.last_c_key.clone()
    nz = torch.nonzero(sub.hip.h_prev > 0, as_tuple=False).squeeze(-1)
    idx_set = set(nz.tolist()) if nz.numel() > 0 else set()
    return c_key, idx_set, len(idx_set)


@torch.no_grad()
def eval_e0_config(
    seed: int,
    key_mode: str,
    fan_split: tuple[int, int, int],
    comp_mode: str,
    device: str = "cuda:0",
    n_random_pairs: int = 40,
) -> dict[str, object]:
    cfg = Bio05Config(
        seed=seed,
        device=device,
        key_mode=key_mode,
        fan_in_sal=fan_split[0],
        fan_in_frame=fan_split[1],
        fan_in_time=fan_split[2],
        competition_mode=comp_mode,
        # Keep c_time fixed across single-prompt E0 diagnostic probes
        gamma_time=(0.0 if fan_split[2] == 0 else 0.35),
        lambda_time=1.0,
    )
    sub = Bio05CorticoIndexSubstrate(cfg, device=device)
    lt = sub.snapshot_long_term()
    bench = build_e0_benchmark(seed=seed, n_random_pairs=n_random_pairs)

    # Canonical Tier-P
    canon: dict[str, tuple[torch.Tensor, set[int], int]] = {}
    for s in bench["tier_p"]:
        canon[s.name] = encode_prompt_key_and_idx(sub, s.prompt)

    enc_k, enc_s, enc_n = canon["enc_cat"]
    def pair_metrics(name: str) -> dict[str, float]:
        qk, qs, qn = canon[name]
        rho = float(torch.dot(enc_k, qk).item())
        ov, jacc = jaccard_and_overlap(enc_s, qs)
        return {"rho": rho, "overlap": float(ov), "jaccard": jacc, "k_act": float(qn)}

    tier_p = {
        "enc_k_act": enc_n,
        "the_cat": pair_metrics("q_the_cat"),
        "my_cat": pair_metrics("q_my_cat"),
        "a_dog": pair_metrics("q_a_dog"),
        "a_bat": pair_metrics("q_a_bat"),
        "a_rat": pair_metrics("q_a_rat"),
    }

    # Separate Tier-Q (questions — NOT merged into Tier-P!)
    tier_q = {}
    for s in bench["tier_q"]:
        qk, qs, qn = encode_prompt_key_and_idx(sub, s.prompt)
        ov, jacc = jaccard_and_overlap(enc_s, qs)
        tier_q[s.name] = {"rho": float(torch.dot(enc_k, qk).item()), "overlap": float(ov), "jaccard": jacc, "k_act": float(qn)}

    # Random unseen entity pairs (cross-prefix A vs The/My) + 1-NN retrieval accuracy
    enc_keys = []
    enc_sets = []
    q_keys = []
    q_sets = []
    q_k_acts = []
    for i in range(n_random_pairs):
        se = bench["random_pairs"][2 * i]
        sq = bench["random_pairs"][2 * i + 1]
        ek, es, _ = encode_prompt_key_and_idx(sub, se.prompt)
        qk, qs, qn = encode_prompt_key_and_idx(sub, sq.prompt)
        enc_keys.append(ek)
        enc_sets.append(es)
        q_keys.append(qk)
        q_sets.append(qs)
        q_k_acts.append(qn)

    ek_mat = torch.stack(enc_keys, dim=0)
    qk_mat = torch.stack(q_keys, dim=0)
    sim_mat = (qk_mat @ ek_mat.T).cpu().numpy()
    rho_same = float(np.diag(sim_mat).mean())
    off_mask = ~np.eye(n_random_pairs, dtype=bool)
    rho_diff = float(sim_mat[off_mask].mean())
    nn_key_acc = float((sim_mat.argmax(axis=1) == np.arange(n_random_pairs)).mean())

    same_j, diff_j, nn_idx_hits = [], [], 0
    for i in range(n_random_pairs):
        _, sj = jaccard_and_overlap(q_sets[i], enc_sets[i])
        same_j.append(sj)
        best_j = -1.0
        best_idx = -1
        for j in range(n_random_pairs):
            _, jv = jaccard_and_overlap(q_sets[i], enc_sets[j])
            if j != i:
                diff_j.append(jv)
            if jv > best_j:
                best_j = jv
                best_idx = j
        if best_idx == i:
            nn_idx_hits += 1

    # Verify strict long-term freeze
    sub.assert_long_term_frozen(lt, atol=0.0)

    return {
        "seed": seed,
        "key_mode": key_mode,
        "fan_split": list(fan_split),
        "competition_mode": comp_mode,
        "tier_p": tier_p,
        "tier_q": tier_q,
        "random_pairs": {
            "n_pairs": n_random_pairs,
            "rho_same": rho_same,
            "rho_diff": rho_diff,
            "rho_margin": rho_same - rho_diff,
            "jaccard_same": float(np.mean(same_j)),
            "jaccard_diff": float(np.mean(diff_j)),
            "jaccard_margin": float(np.mean(same_j) - np.mean(diff_j)),
            "nn_key_acc": nn_key_acc,
            "nn_idx_acc": nn_idx_hits / float(n_random_pairs),
            "mean_k_act": float(np.mean(q_k_acts)),
            "zero_fire_rate": float(np.mean([k == 0 for k in q_k_acts])),
        },
    }


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    seeds = [201, 202, 203]
    configs = [
        ("naive_decay", (18, 10, 4), "lif_wta"),
        ("dual_fixed_decay", (18, 10, 4), "lif_wta"),
        ("dual_surprisal", (18, 10, 4), "lif_wta"),
        ("dual_surprisal", (24, 8, 0), "lif_wta"),
        ("dual_surprisal", (16, 16, 0), "lif_wta"),
        ("dual_surprisal", (18, 10, 4), "continuous_topk"),
    ]
    rows = []
    for km, fs, cm in configs:
        seed_rows = [eval_e0_config(s, km, fs, cm, device=device, n_random_pairs=40) for s in seeds]
        agg = {
            "key_mode": km,
            "fan_split": list(fs),
            "competition_mode": cm,
            "rho_same": float(np.mean([r["random_pairs"]["rho_same"] for r in seed_rows])),
            "rho_diff": float(np.mean([r["random_pairs"]["rho_diff"] for r in seed_rows])),
            "rho_margin": float(np.mean([r["random_pairs"]["rho_margin"] for r in seed_rows])),
            "jaccard_same": float(np.mean([r["random_pairs"]["jaccard_same"] for r in seed_rows])),
            "jaccard_diff": float(np.mean([r["random_pairs"]["jaccard_diff"] for r in seed_rows])),
            "jaccard_margin": float(np.mean([r["random_pairs"]["jaccard_margin"] for r in seed_rows])),
            "nn_key_acc": float(np.mean([r["random_pairs"]["nn_key_acc"] for r in seed_rows])),
            "nn_idx_acc": float(np.mean([r["random_pairs"]["nn_idx_acc"] for r in seed_rows])),
            "mean_k_act": float(np.mean([r["random_pairs"]["mean_k_act"] for r in seed_rows])),
            "zero_fire_rate": float(np.mean([r["random_pairs"]["zero_fire_rate"] for r in seed_rows])),
            "cat_the_rho": float(np.mean([r["tier_p"]["the_cat"]["rho"] for r in seed_rows])),
            "cat_bat_rho": float(np.mean([r["tier_p"]["a_bat"]["rho"] for r in seed_rows])),
            "cat_dog_rho": float(np.mean([r["tier_p"]["a_dog"]["rho"] for r in seed_rows])),
            "tier_q_color_rho": float(np.mean([r["tier_q"]["tier_q_color"]["rho"] for r in seed_rows])),
        }
        print(
            f"[E0] {km:16s} {str(fs):12s} {cm:15s} | "
            f"rho={agg['rho_same']:.3f}/{agg['rho_diff']:.3f}(m={agg['rho_margin']:.3f}) | "
            f"J={agg['jaccard_same']:.3f}/{agg['jaccard_diff']:.3f}(m={agg['jaccard_margin']:.3f}) | "
            f"1NN_key={agg['nn_key_acc']:.3f} 1NN_idx={agg['nn_idx_acc']:.3f} | "
            f"k={agg['mean_k_act']:.1f} z={agg['zero_fire_rate']:.2f} | "
            f"cat/the={agg['cat_the_rho']:.3f} bat={agg['cat_bat_rho']:.3f} dog={agg['cat_dog_rho']:.3f} Q={agg['tier_q_color_rho']:.3f}"
        )
        rows.append({"summary": agg, "per_seed": seed_rows})

    out_dir = ROOT / "results" / "bio_0.5"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e0_index_results.json"
    out_path.write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 2), "device": device, "seeds": seeds, "results": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
