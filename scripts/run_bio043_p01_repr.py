"""Bio 0.4.3 Stage P0-1: 5-group multi-entity representation collapse diagnostics & de-collapse ablation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio043 import (
    Provenance,
    SynapGenesis043Config,
    SynapGenesis043Substrate,
    compute_repr_metrics,
)

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.3" / "p01_repr_results.json"
SEEDS = [301, 302, 303, 304, 305]

SENT_4 = ["a cat is red.", "a dog is blue.", "a bird is green.", "a fish is gray."]
DIAG_GROUPS: dict[str, list[tuple[str, str]]] = {
    "same_prefix_diff_entity": [("a cat", "cat"), ("a dog", "dog"), ("a bird", "bird"), ("a fish", "fish")],
    "diff_prefix_same_entity": [("a cat", "cat"), ("x cat", "cat"), ("m cat", "cat"), ("a dog", "dog"), ("x dog", "dog"), ("m dog", "dog")],
    "no_prefix_rand_entity": [("qzv", "qzv"), ("mwp", "mwp"), ("kbt", "kbt"), ("nrj", "nrj")],
    "same_entity_diff_attr": [("cat is red", "cat"), ("cat is blue", "cat"), ("dog is red", "dog"), ("dog is blue", "dog")],
    "same_attr_diff_entity": [("cat is red", "cat"), ("dog is red", "dog"), ("bird is red", "bird"), ("fish is red", "fish")],
}

CONFIGS: dict[str, dict[str, object]] = {
    "baseline": {"use_ctx_decorr": False, "use_ctx_sparse_comp": False, "use_ctx_fast_slow": False},
    "decorr": {"use_ctx_decorr": True, "use_ctx_sparse_comp": False, "use_ctx_fast_slow": False},
    "sparse_comp": {"use_ctx_decorr": False, "use_ctx_sparse_comp": True, "use_ctx_fast_slow": False},
    "fast_slow": {"use_ctx_decorr": False, "use_ctx_sparse_comp": False, "use_ctx_fast_slow": True},
    "combined_all": {"use_ctx_decorr": True, "use_ctx_sparse_comp": True, "use_ctx_fast_slow": True},
}


def measure_diag(net: SynapGenesis043Substrate) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with net.eval_context():
        for gname, items in DIAG_GROUPS.items():
            vecs = []
            labels = []
            for text, ent in items:
                net.reset_dynamics(reset_wm=True)
                seal = None
                for tid in net.codec.encode_ids(text):
                    seal = net.run_frame_char(tid, add_noise=False)
                assert seal is not None
                vecs.append(seal.ctx_act.cpu().numpy())
                labels.append(ent)
            out[gname] = compute_repr_metrics(np.stack(vecs), labels=labels)
    return out


def measure_entity_by_pos(net: SynapGenesis043Substrate) -> dict[str, dict[str, float]]:
    """Measure raw/centered cosine & entity LOO across shared tail ' is ' positions after entity words."""
    prompts = [("a cat is ", "cat"), ("a dog is ", "dog"), ("a bird is ", "bird"), ("a fish is ", "fish")]
    out: dict[str, dict[str, float]] = {}
    with net.eval_context():
        for pos_label, take_offset in [("after_entity", -4), ("after_space", -3), ("after_i", -2), ("after_s", -1)]:
            vecs = []
            labels = []
            for text, ent in prompts:
                sub = text[: len(text) + take_offset + 1] if take_offset < -1 else text
                net.reset_dynamics(reset_wm=True)
                seal = None
                for tid in net.codec.encode_ids(sub):
                    seal = net.run_frame_char(tid, add_noise=False)
                assert seal is not None
                vecs.append(seal.ctx_act.cpu().numpy())
                labels.append(ent)
            out[pos_label] = compute_repr_metrics(np.stack(vecs), labels=labels)
    return out


def eval_tf(net: SynapGenesis043Substrate, tie_seed: int) -> float:
    rng = np.random.default_rng(tie_seed)
    hits = tot = 0
    with net.eval_context():
        for s in SENT_4:
            ids = net.codec.encode_ids(s, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=False, tie_rng=rng)
                tot += 1
                hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])
    return hits / max(1, tot)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.set_device(0)
    t0 = time.perf_counter()

    summaries: dict[str, dict[str, object]] = {}
    raw: dict[str, list[dict[str, object]]] = {}

    for cname, flags in CONFIGS.items():
        print(f"\n=== P0-1 Config: {cname} ===")
        rows = []
        for seed in SEEDS:
            cfg = SynapGenesis043Config(seed=seed, device="cuda:0", **flags)  # type: ignore[arg-type]
            net = SynapGenesis043Substrate(cfg)
            rng = np.random.default_rng(seed + 77)

            diag_ep0 = measure_diag(net)
            diag_ep40 = None
            sat_max = 0.0
            for ep in range(1, 121):
                for idx in rng.permutation(len(SENT_4)):
                    ids = net.codec.encode_ids(SENT_4[int(idx)], add_eos=True)
                    net.reset_dynamics(reset_wm=True)
                    for pos in range(len(ids) - 1):
                        seal = net.run_frame_char(ids[pos], add_noise=True)
                        sat = float((seal.frame_act[: net.n_exc] >= 0.425).float().mean().item())
                        if sat > sat_max:
                            sat_max = sat
                        net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)
                if ep == 40:
                    diag_ep40 = measure_diag(net)
            diag_ep120 = measure_diag(net)
            pos_ep120 = measure_entity_by_pos(net)
            tf_acc = eval_tf(net, tie_seed=seed + 505)

            sp = diag_ep120["same_prefix_diff_entity"]
            np_ = diag_ep120["no_prefix_rand_entity"]
            print(
                f"  seed={seed} | tf={tf_acc:.3f} | sat_max={sat_max:.3f} "
                f"| sp_raw={sp['raw_cos']:.3f} sp_cen={sp['centered_cos']:.3f} rank={sp['eff_rank']:.2f} "
                f"| np_raw={np_['raw_cos']:.3f} np_cen={np_['centered_cos']:.3f}"
            )
            rows.append({
                "seed": seed,
                "tf_acc": tf_acc,
                "sat_max": sat_max,
                "diag_ep0": diag_ep0,
                "diag_ep40": diag_ep40,
                "diag_ep120": diag_ep120,
                "pos_ep120": pos_ep120,
            })
        raw[cname] = rows

        sp_raw = [float(r["diag_ep120"]["same_prefix_diff_entity"]["raw_cos"]) for r in rows]  # type: ignore[index]
        sp_cen = [float(r["diag_ep120"]["same_prefix_diff_entity"]["centered_cos"]) for r in rows]  # type: ignore[index]
        sp_rk = [float(r["diag_ep120"]["same_prefix_diff_entity"]["eff_rank"]) for r in rows]  # type: ignore[index]
        dp_loo = [float(r["diag_ep120"]["diff_prefix_same_entity"]["entity_loo_acc"]) for r in rows]  # type: ignore[index]
        tfs = [float(r["tf_acc"]) for r in rows]
        summaries[cname] = {
            "tf_acc_mean": float(np.mean(tfs)), "tf_acc_std": float(np.std(tfs)),
            "sp_raw_cos_mean": float(np.mean(sp_raw)), "sp_raw_cos_std": float(np.std(sp_raw)),
            "sp_cen_cos_mean": float(np.mean(sp_cen)), "sp_cen_cos_std": float(np.std(sp_cen)),
            "sp_eff_rank_mean": float(np.mean(sp_rk)),
            "diff_pfx_entity_loo_mean": float(np.mean(dp_loo)),
            "sat_max": float(max(float(r["sat_max"]) for r in rows)),
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "P0-1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(0) / (1024 * 1024)),
        "summaries": summaries,
        "raw": raw,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({payload['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
