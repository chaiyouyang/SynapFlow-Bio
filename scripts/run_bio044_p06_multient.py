"""Bio 0.4.4 Stage P0-6: 10-seed progressive multi-entity generation (Level A->B->C[->D gated]) with strict category separation."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio044 import (
    Provenance,
    SynapGenesis044Config,
    SynapGenesis044Substrate,
    eval_ridge_probe,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.4"

LEVELS = {
    "Level_A": [("cat ", "red"), ("dog ", "blue")],
    "Level_B": [("cat ", "is red."), ("dog ", "is blue.")],
    "Level_C": [("a cat", " is red."), ("a dog", " is blue.")],
    "Level_D": [("a cat", " is red."), ("a dog", " is blue."), ("a bird", " is green."), ("a fish", " is gray.")],
}
UNSEEN_CTX = {
    "Level_A": [("the cat ", "red"), ("the dog ", "blue")],
    "Level_B": [("the cat ", "is red."), ("the dog ", "is blue.")],
    "Level_C": [("the cat", " is red."), ("the dog", " is blue.")],
    "Level_D": [("the cat", " is red."), ("the dog", " is blue."), ("the bird", " is green."), ("the fish", " is gray.")],
}
REBIND_SWAPPED = {
    "Level_A": [("cat ", "blue"), ("dog ", "red")],
    "Level_B": [("cat ", "is blue."), ("dog ", "is red.")],
    "Level_C": [("a cat", " is blue."), ("a dog", " is red.")],
}


def ci95(vals: list[float]) -> list[float]:
    arr = np.array(vals, dtype=np.float64)
    if len(arr) < 2:
        m = float(arr.mean())
        return [m, m]
    se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    m = float(arr.mean())
    return [m - 1.96 * se, m + 1.96 * se]


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def train_level(net: SynapGenesis044Substrate, items: list[tuple[str, str]], epochs: int, seed: int) -> None:
    rng = np.random.default_rng(seed + 42)
    for _ep in range(epochs):
        order = rng.permutation(len(items))
        for idx in order:
            pfx, sfx = items[int(idx)]
            full = pfx + sfx
            ids = net.codec.encode_ids(full, add_eos=True)
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=True)
                net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV)


def eval_level_items(net: SynapGenesis044Substrate, items: list[tuple[str, str]], seed: int) -> dict[str, object]:
    tie_rng = np.random.default_rng(seed + 111)
    exact_hits = 0
    tf_hits = 0
    tf_tot = 0
    tie_steps = 0
    gen_steps = 0
    eos_stops = 0
    pfx_lens: list[int] = []
    outputs: list[dict[str, object]] = []

    with net.eval_context():
        for pfx, sfx in items:
            full = pfx + sfx
            ids = net.codec.encode_ids(full, add_eos=True)
            start = len(pfx) - 1
            net.reset_dynamics(reset_wm=True)
            for pos in range(len(ids) - 1):
                seal = net.run_frame_char(ids[pos], add_noise=False, tie_rng=tie_rng)
                if pos >= start:
                    tf_tot += 1
                    tf_hits += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])

            g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, tie_rng=tie_rng)
            txt = str(g["text"])
            exact = (txt == sfx) and (g["stop_reason"] == "eos")
            exact_hits += int(exact)
            tie_steps += int(g["tie_steps"])  # type: ignore[arg-type]
            gen_steps += int(g["total_gen_steps"])  # type: ignore[arg-type]
            eos_stops += int(g["stop_reason"] == "eos")
            pfx_lens.append(common_prefix_len(txt, sfx))
            outputs.append({
                "prompt": pfx, "target": sfx, "pred": txt,
                "stop": g["stop_reason"], "exact": bool(exact),
                "prefix_match": common_prefix_len(txt, sfx),
            })

    # theta=1e6 silence audit
    with net.eval_context():
        net.theta[net.sl_char_out] = 1e6
        gs = net.generate_from_spikes(items[0][0], max_len=12, add_noise=False)
        silence_ok = (gs["text"] == "" and gs["stop_reason"] == "silent")

    # Causal ablations: cut_ctx_to_out & disable_wm
    def _ablation_exact(kind: str) -> float:
        ab_hits = 0
        ab_rng = np.random.default_rng(seed + 222)
        with net.eval_context():
            if kind == "cut_ctx_to_out":
                net.syn_w[net.mask_src_ctx & net.mask_dst_out] = 0.0
            elif kind == "disable_wm":
                net.wm_rec_enabled = False
            for pfx, sfx in items:
                g = net.generate_from_spikes(pfx, max_len=len(sfx) + 6, add_noise=False, tie_rng=ab_rng)
                ab_hits += int((str(g["text"]) == sfx) and (g["stop_reason"] == "eos"))
        return float(ab_hits / len(items))

    cut_ctx_exact = _ablation_exact("cut_ctx_to_out")
    disable_wm_exact = _ablation_exact("disable_wm")

    return {
        "exact_rate": float(exact_hits / len(items)),
        "all_exact": bool(exact_hits == len(items)),
        "tf_acc": float(tf_hits / max(1, tf_tot)),
        "tie_rate": float(tie_steps / max(1, gen_steps)),
        "eos_rate": float(eos_stops / len(items)),
        "mean_prefix": float(np.mean(pfx_lens)),
        "silence_audit_ok": bool(silence_ok),
        "cut_ctx_to_out_exact": float(cut_ctx_exact),
        "disable_wm_exact": float(disable_wm_exact),
        "outputs": outputs,
    }


def eval_unseen_composition(net: SynapGenesis044Substrate, level_name: str, seed: int) -> dict[str, object]:
    """Honestly test novel two-entity composition prompts never seen in training (expected 0.0 without compositional mechanism)."""
    if level_name in ("Level_A", "Level_B", "Level_C"):
        comp_items = [("cat and dog ", "red and blue"), ("dog and cat ", "blue and red")]
    else:
        comp_items = [("cat and bird ", "red and green"), ("dog and fish ", "blue and gray")]
    tie_rng = np.random.default_rng(seed + 333)
    exact_hits = 0
    outs = []
    with net.eval_context():
        for pfx, tgt in comp_items:
            g = net.generate_from_spikes(pfx, max_len=len(tgt) + 4, add_noise=False, tie_rng=tie_rng)
            txt = str(g["text"])
            ex = (txt == tgt) and (g["stop_reason"] == "eos")
            exact_hits += int(ex)
            outs.append({"prompt": pfx, "target": tgt, "pred": txt, "stop": g["stop_reason"], "exact": bool(ex)})
    return {"exact_rate": float(exact_hits / len(comp_items)), "outputs": outs}


def run_level_seed(
    level_name: str,
    seed: int,
    device: str,
    use_pre_centered: bool,
    use_ff_dc: bool,
) -> dict[str, object]:
    items = LEVELS[level_name]
    epochs = {"Level_A": 120, "Level_B": 150, "Level_C": 160, "Level_D": 180}[level_name]
    cfg = SynapGenesis044Config(
        seed=seed,
        device=device,
        pop_k=8,
        t_frame=12,
        use_ctx_sparse_comp=True,
        use_ctx_decorr=True,
        use_ctx_fast_slow=True,
        use_pre_centered_elig=use_pre_centered,
        use_ff_dc_cancel=use_ff_dc,
        use_out_homeo=True,
    )
    net = SynapGenesis044Substrate(cfg)
    train_level(net, items, epochs=epochs, seed=seed)

    seen_res = eval_level_items(net, items, seed)
    unseen_res = eval_level_items(net, UNSEEN_CTX[level_name], seed)
    comp_res = eval_unseen_composition(net, level_name, seed)

    # Entity probe at end of prompt (read-only)
    probe_x = []
    probe_y = []
    with net.eval_context():
        for ei, (pfx, _sfx) in enumerate(items):
            for wrap in ("", "the ", "big ", "my "):
                ids = net.codec.encode_ids(wrap + pfx)
                net.reset_dynamics(reset_wm=True)
                seal = None
                for tid in ids:
                    seal = net.run_frame_char(tid, add_noise=False)
                assert seal is not None
                probe_x.append(seal.ctx_act.detach().cpu().numpy())
                probe_y.append(ei)
    px = np.stack(probe_x)
    py = np.array(probe_y, dtype=np.int64)
    # Train on wrap in {"", "the "}, test on {"big ", "my "}
    tr_mask = np.array([(i % 4) in (0, 1) for i in range(len(py))])
    pr = eval_ridge_probe(px[tr_mask], py[tr_mask], px[~tr_mask], py[~tr_mask], n_classes=len(items), l2=1.0)

    # Counterfactual attribute rebinding (retrain swapped attributes from fresh identical init)
    rebind_res = None
    if level_name in REBIND_SWAPPED:
        net_rb = SynapGenesis044Substrate(cfg)
        train_level(net_rb, REBIND_SWAPPED[level_name], epochs=epochs, seed=seed + 500)
        rebind_res = eval_level_items(net_rb, REBIND_SWAPPED[level_name], seed)

    return {
        "level": level_name,
        "seed": seed,
        "seen_replay": seen_res,
        "unseen_context_gen": unseen_res,
        "unseen_composition": comp_res,
        "prompt_end_probe_acc": float(pr["test_acc"]),
        "counterfactual_rebinding": rebind_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", default="301,302,303,304,305,306,307,308,309,310")
    parser.add_argument("--p02-json", default=str(OUT_DIR / "p02_wm_results.json"))
    parser.add_argument("--pre-centered", action="store_true")
    parser.add_argument("--ff-dc", action="store_true")
    parser.add_argument("--out", default=str(OUT_DIR / "p06_multient_results.json"))
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))

    pause_level_d = False
    p02_path = Path(args.p02_json)
    if p02_path.exists():
        p02_data = json.loads(p02_path.read_text(encoding="utf-8"))
        pause_level_d = bool(p02_data.get("bio0035_stopping_gate", {}).get("pause_level_d", False))

    t0 = time.perf_counter()
    active_levels = ["Level_A", "Level_B", "Level_C"]
    if not pause_level_d:
        active_levels.append("Level_D")

    raw: dict[str, list[dict[str, object]]] = {}
    summaries: dict[str, dict[str, object]] = {}
    for lvl in active_levels:
        print(f"\n=== P0-6 {lvl} ({dev}, seeds={seeds}) ===")
        rows = []
        for s in seeds:
            r = run_level_seed(lvl, s, dev, args.pre_centered, args.ff_dc)
            rows.append(r)
            sr = r["seen_replay"]
            ur = r["unseen_context_gen"]
            print(
                f"  seed={s} | seen_ex={sr['exact_rate']:.2f} all={sr['all_exact']} tf={sr['tf_acc']:.3f} "  # type: ignore[index]
                f"tie={sr['tie_rate']:.2f} eos={sr['eos_rate']:.2f} | uns_ex={ur['exact_rate']:.2f} "  # type: ignore[index]
                f"| prb={r['prompt_end_probe_acc']:.2f} | sil={sr['silence_audit_ok']} "  # type: ignore[index]
                f"| outs={[(o['prompt'], o['pred'], o['stop']) for o in sr['outputs']]}"  # type: ignore[index]
            )
        raw[lvl] = rows
        ex_rates = [float(r["seen_replay"]["exact_rate"]) for r in rows]  # type: ignore[index]
        all_ex = [float(r["seen_replay"]["all_exact"]) for r in rows]  # type: ignore[index]
        tfs = [float(r["seen_replay"]["tf_acc"]) for r in rows]  # type: ignore[index]
        uns = [float(r["unseen_context_gen"]["exact_rate"]) for r in rows]  # type: ignore[index]
        comps = [float(r["unseen_composition"]["exact_rate"]) for r in rows]  # type: ignore[index]
        cut_ex = [float(r["seen_replay"]["cut_ctx_to_out_exact"]) for r in rows]  # type: ignore[index]
        dwm_ex = [float(r["seen_replay"]["disable_wm_exact"]) for r in rows]  # type: ignore[index]
        rb_rates = [float(r["counterfactual_rebinding"]["exact_rate"]) for r in rows if r["counterfactual_rebinding"] is not None]  # type: ignore[index]
        summaries[lvl] = {
            "seen_exact_mean": float(np.mean(ex_rates)),
            "seen_exact_std": float(np.std(ex_rates)),
            "seen_exact_ci95": ci95(ex_rates),
            "seen_all_exact_rate": float(np.mean(all_ex)),
            "seen_tf_mean": float(np.mean(tfs)),
            "unseen_ctx_exact_mean": float(np.mean(uns)),
            "unseen_composition_exact_mean": float(np.mean(comps)),
            "rebinding_exact_mean": float(np.mean(rb_rates)) if rb_rates else None,
            "cut_ctx_to_out_exact_mean": float(np.mean(cut_ex)),
            "disable_wm_exact_mean": float(np.mean(dwm_ex)),
            "prompt_probe_mean": float(np.mean([float(r["prompt_end_probe_acc"]) for r in rows])),
            "silence_audit_all_ok": bool(all(bool(r["seen_replay"]["silence_audit_ok"]) for r in rows)),  # type: ignore[index]
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_idx = int(dev.split(":")[1]) if dev.startswith("cuda:") else 0
    payload = {
        "stage": "P0-6",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(dev_idx) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "use_pre_centered_elig": bool(args.pre_centered),
        "use_ff_dc_cancel": bool(args.ff_dc),
        "level_d_status": "PAUSED_PER_BIO0035_GATE" if pause_level_d else "EXECUTED",
        "elapsed_s": float(time.perf_counter() - t0),
        "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024)) if torch.cuda.is_available() else 0.0,
        "summaries": summaries,
        "raw": raw,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['elapsed_s']:.2f}s) | level_d_status={payload['level_d_status']}")


if __name__ == "__main__":
    main()
