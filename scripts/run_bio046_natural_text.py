"""Independent Natural Text Learning track (T0-T5) using public-domain English novel text stored outside git (BIO-0043 §3 / BIO-D24).

NEVER stores or prints copyrighted passages or long reproduced text.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from synapflow_bio.bio046 import (
    Provenance,
    SynapGenesis046Config,
    SynapGenesis046Substrate,
    cosine_sim_np,
    ngram_baseline_bpc,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "bio_0.4.6"
CORPORA_DIR = Path("/data/synapflow-bio/corpora")
CKPT_DIR = Path("/data/synapflow-bio/runs/bio046_natural_text")


def eval_stream_bpc(net: SynapGenesis046Substrate, text: str, reset_every: int = 0) -> dict[str, float]:
    ids = net.codec.encode_ids(text)
    if len(ids) < 2:
        return {"bpc": 0.0, "acc": 0.0, "n_chars": 0, "ep_active_frac": 0.0, "sat_frac": 0.0}
    bits_tot = 0.0
    hits = 0
    ep_active = 0
    sat_sum = 0.0
    n = len(ids) - 1
    with net.eval_context():
        net.reset_dynamics(reset_wm=True)
        for pos in range(n):
            if reset_every > 0 and pos > 0 and (pos % reset_every == 0):
                net.reset_dynamics(reset_wm=True)
            seal = net.step_frame_with_wm(ids[pos], wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=1, step_idx=pos)
            bpc, h = net.score_next_char_bpc(seal, ids[pos + 1])
            bits_tot += bpc
            hits += h
            ep_active += int(seal.ep_active_count > 0)
            sat_sum += float((seal.frame_act[: net.n_exc] >= 0.45).float().mean().item())
    return {
        "bpc": float(bits_tot / n),
        "acc": float(hits / n),
        "n_chars": int(n),
        "ep_active_frac": float(ep_active / n),
        "sat_frac": float(sat_sum / n),
    }


def eval_short_generation(net: SynapGenesis046Substrate, prompts: list[str], max_len: int = 12) -> dict[str, object]:
    """Short-prompt free generation stats (max_len=12; NEVER records long passages)."""
    n_words = 0
    n_rep_pairs = 0
    n_pairs = 0
    nonempty = 0
    samples = []
    with net.eval_context():
        for i, p in enumerate(prompts):
            g = net.generate_from_spikes(p, max_len=max_len, add_noise=False, wm_policy_mode="no_wm", sample_idx=100 + i)
            txt = str(g["text"])[:max_len]
            if txt:
                nonempty += 1
            if re.search(r"[A-Za-z]{2,}[ .,!?;:]", txt):
                n_words += 1
            for k in range(len(txt) - 1):
                n_pairs += 1
                if txt[k] == txt[k + 1]:
                    n_rep_pairs += 1
            samples.append({"prompt": p, "gen_len": len(txt), "stop": g["stop_reason"], "preview": txt[:10]})
    return {
        "nonempty_rate": float(nonempty / max(1, len(prompts))),
        "word_boundary_rate": float(n_words / max(1, len(prompts))),
        "char_repeat_rate": float(n_rep_pairs / max(1, n_pairs)),
        "samples": samples,
    }


def eval_word_freq_representations(net: SynapGenesis046Substrate, train_text: str) -> dict[str, float]:
    """Compare internal P_ctx representations of high-freq vs low-freq English words."""
    words = re.findall(r"[A-Za-z]{3,}", train_text.lower())
    cnt = Counter(words)
    hi_words = [w for w, c in cnt.most_common(40) if len(w) >= 3][:8]
    lo_words = [w for w, c in cnt.items() if 1 <= c <= 2 and len(w) >= 4][:8]
    if len(hi_words) < 4 or len(lo_words) < 4:
        return {"hi_internal_cos": 0.0, "lo_internal_cos": 0.0, "cross_cos": 0.0, "n_hi": len(hi_words), "n_lo": len(lo_words)}

    def _encode_word(w: str, idx: int) -> np.ndarray:
        ids = net.codec.encode_ids(" " + w)
        net.reset_dynamics(reset_wm=True)
        seal = None
        for pos, tid in enumerate(ids):
            seal = net.step_frame_with_wm(tid, wm_policy_mode="no_wm", add_noise=False, explore=False, sample_idx=idx, step_idx=pos)
        assert seal is not None
        return seal.ctx_act.detach().cpu().numpy()

    with net.eval_context():
        hi_v = [_encode_word(w, 200 + i) for i, w in enumerate(hi_words)]
        lo_v = [_encode_word(w, 300 + i) for i, w in enumerate(lo_words)]

    def _mean_pair(vs: list[np.ndarray]) -> float:
        cs = [cosine_sim_np(vs[i], vs[j]) for i in range(len(vs)) for j in range(i + 1, len(vs))]
        return float(np.mean(cs)) if cs else 0.0

    cross = [cosine_sim_np(a, b) for a in hi_v for b in lo_v]
    return {
        "hi_internal_cos": _mean_pair(hi_v),
        "lo_internal_cos": _mean_pair(lo_v),
        "cross_cos": float(np.mean(cross)) if cross else 0.0,
        "n_hi": len(hi_words),
        "n_lo": len(lo_words),
    }


def train_natural_stream(
    net: SynapGenesis046Substrate,
    text: str,
    reset_every: int = 0,
    log_every: int = 2000,
) -> dict[str, object]:
    ids = net.codec.encode_ids(text)
    n = len(ids) - 1
    w0 = net.syn_w.clone()
    t0 = time.perf_counter()
    bits_win = 0.0
    hits_win = 0
    cnt_win = 0
    curve = []
    region_snap = {}

    net.reset_dynamics(reset_wm=True)
    for pos in range(n):
        if reset_every > 0 and pos > 0 and (pos % reset_every == 0):
            net.reset_dynamics(reset_wm=True)
        seal = net.step_frame_with_wm(ids[pos], wm_policy_mode="no_wm", add_noise=True, explore=False, sample_idx=0, step_idx=pos)
        upd = net.apply_synapgenesis_update(seal, ids[pos + 1], mode="hybrid", provenance=Provenance.REAL_ENV, update_wm_gate=False)
        bits_win += float(upd["bpc"])  # type: ignore[arg-type]
        hits_win += int((not seal.decode.is_zero) and seal.decode.token_id == ids[pos + 1])
        cnt_win += 1
        if (pos + 1) % log_every == 0 or (pos + 1) == n:
            elapsed = time.perf_counter() - t0
            region_snap = net.region_diagnostics(seal.frame_act)
            curve.append({
                "chars": pos + 1,
                "online_bpc": float(bits_win / max(1, cnt_win)),
                "online_acc": float(hits_win / max(1, cnt_win)),
                "s_per_1k": float(elapsed / ((pos + 1) / 1000.0)),
            })
            bits_win = 0.0
            hits_win = 0
            cnt_win = 0

    elapsed_tot = time.perf_counter() - t0
    dw = torch.abs(net.syn_w - w0)
    syn_util = float((dw > 1e-4).float().mean().item())
    return {
        "elapsed_s": float(elapsed_tot),
        "s_per_1k_chars": float(elapsed_tot / max(1e-6, n / 1000.0)),
        "proj_143k_min": float((elapsed_tot / max(1e-6, n)) * 142861 / 60.0),
        "proj_500k_min": float((elapsed_tot / max(1e-6, n)) * 500000 / 60.0),
        "synapse_util_gt_1e4": syn_util,
        "curve": curve,
        "regions": region_snap,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=601)
    parser.add_argument("--t-frame", type=int, default=8)
    parser.add_argument("--bg-drive", type=float, default=0.0)
    parser.add_argument("--region-bg-mode", default="global_zero")
    parser.add_argument("--eta-readout", type=float, default=0.28)
    parser.add_argument("--eta-hidden", type=float, default=0.055)
    parser.add_argument("--mode", choices=["t0_t2", "t4_t5"], default="t0_t2")
    parser.add_argument("--out", default=str(OUT_DIR / "natural_text_t0_t2.json"))
    args = parser.parse_args()

    dev = args.device
    if dev.startswith("cuda:") and torch.cuda.is_available():
        torch.cuda.set_device(int(dev.split(":")[1]))
        torch.cuda.reset_peak_memory_stats()

    train_full = (CORPORA_DIR / "alice_train.txt").read_text(encoding="utf-8")
    val_text = (CORPORA_DIR / "alice_val.txt").read_text(encoding="utf-8")[:1000]
    held_text = (CORPORA_DIR / "alice_heldout.txt").read_text(encoding="utf-8")[:1000]
    first_para = train_full[:500]
    prompts = ["the ", "and ", "she ", "was ", "Alice ", "said "]

    results: dict[str, object] = {
        "mode": args.mode,
        "corpus": "Alice's Adventures in Wonderland (Project Gutenberg #11, public domain, stored outside git)",
        "train_total_chars": len(train_full),
        "val_eval_chars": len(val_text),
        "heldout_eval_chars": len(held_text),
        "device": torch.cuda.get_device_name(int(dev.split(":")[1])) if dev.startswith("cuda:") and torch.cuda.is_available() else "cpu",
        "config": {"seed": args.seed, "t_frame": args.t_frame, "bg_drive": args.bg_drive, "region_bg_mode": args.region_bg_mode, "eta_readout": args.eta_readout, "eta_hidden": args.eta_hidden, "pre_centered_elig": True},
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages": {},
    }

    if args.mode == "t0_t2":
        # T0 (1k) & T1 (10k): compare continuous vs fixed-window reset (64 chars)
        # T2 (100k): continuous only (keep runtime bounded)
        stage_specs = [
            ("T0_1k_continuous", 1000, 0),
            ("T0_1k_reset64", 1000, 64),
            ("T1_10k_continuous", 10000, 0),
            ("T1_10k_reset64", 10000, 64),
            ("T2_100k_continuous", 100000, 0),
        ]
        # Fresh single network for T0->T1->T2 continuous stream + separate reset64 comparison networks
        net_cont = SynapGenesis046Substrate(SynapGenesis046Config(
            seed=args.seed, device=dev, t_frame=args.t_frame, bg_drive=args.bg_drive,
            region_bg_mode=args.region_bg_mode, use_pre_centered_elig=True, wm_policy_mode="no_wm",
            eta_readout=args.eta_readout, eta_hidden=args.eta_hidden,
        ))
        prev_pos = 0
        for name, limit, reset_every in stage_specs:
            if reset_every == 0:
                seg = train_full[prev_pos:limit]
                prev_pos = limit
                net = net_cont
                print(f"\n=== Natural Text {name} (continuing stream to {limit} chars) ===")
                tr = train_natural_stream(net, seg, reset_every=0, log_every=max(500, len(seg) // 5))
            else:
                seg = train_full[:limit]
                net = SynapGenesis046Substrate(SynapGenesis046Config(
                    seed=args.seed, device=dev, t_frame=args.t_frame, bg_drive=args.bg_drive,
                    region_bg_mode=args.region_bg_mode, use_pre_centered_elig=True, wm_policy_mode="no_wm",
                    eta_readout=args.eta_readout, eta_hidden=args.eta_hidden,
                ))
                print(f"\n=== Natural Text {name} (independent reset64 network, {limit} chars) ===")
                tr = train_natural_stream(net, seg, reset_every=reset_every, log_every=max(500, len(seg) // 5))

            ng_val = ngram_baseline_bpc(train_full[:limit], val_text)
            ng_held = ngram_baseline_bpc(train_full[:limit], held_text)
            ev_fp = eval_stream_bpc(net, first_para, reset_every=reset_every)
            ev_val = eval_stream_bpc(net, val_text, reset_every=reset_every)
            ev_held = eval_stream_bpc(net, held_text, reset_every=reset_every)
            gen = eval_short_generation(net, prompts, max_len=12)
            wf = eval_word_freq_representations(net, train_full[:limit])

            row = {
                "chars_seen": limit,
                "reset_every": reset_every,
                "train_stats": tr,
                "first_para_retention": ev_fp,
                "val_eval": ev_val,
                "heldout_eval": ev_held,
                "seen_unseen_bpc_gap": float(ev_held["bpc"] - ev_fp["bpc"]),
                "ngram_val": ng_val,
                "ngram_heldout": ng_held,
                "short_gen": gen,
                "word_freq_repr": wf,
            }
            results["stages"][name] = row  # type: ignore[index]
            print(
                f"  [{name}] s/1k={tr['s_per_1k_chars']:.2f} | fp_bpc={ev_fp['bpc']:.3f} acc={ev_fp['acc']:.3f} | "
                f"val_bpc={ev_val['bpc']:.3f} acc={ev_val['acc']:.3f} | held_bpc={ev_held['bpc']:.3f} acc={ev_held['acc']:.3f} | "
                f"uni={ng_held['unigram']['bpc']:.3f} bi={ng_held['bigram']['bpc']:.3f} tri={ng_held['trigram']['bpc']:.3f} | "
                f"sat={ev_held['sat_frac']:.4f} ep_act={ev_held['ep_active_frac']:.3f} | proj_143k={tr['proj_143k_min']:.1f}m"
            )
            if reset_every == 0:
                CKPT_DIR.mkdir(parents=True, exist_ok=True)
                net.save_checkpoint(CKPT_DIR / "latest_t0_t2.pt")
    else:
        # T4 (full novel Ch 1-10) + T5 (Pass-2 re-reading & forgetting)
        net = SynapGenesis046Substrate(SynapGenesis046Config(
            seed=args.seed, device=dev, t_frame=args.t_frame, bg_drive=args.bg_drive,
            region_bg_mode=args.region_bg_mode, use_pre_centered_elig=True, wm_policy_mode="no_wm",
            eta_readout=args.eta_readout, eta_hidden=args.eta_hidden,
        ))
        ng_val = ngram_baseline_bpc(train_full, val_text)
        ng_held = ngram_baseline_bpc(train_full, held_text)
        for p_idx in (1, 2):
            name = f"T{3 + p_idx}_full_novel_pass{p_idx}"
            print(f"\n=== Natural Text {name} ({len(train_full)} chars) ===")
            tr = train_natural_stream(net, train_full, reset_every=0, log_every=20000)
            ev_fp = eval_stream_bpc(net, first_para)
            ev_val = eval_stream_bpc(net, val_text)
            ev_held = eval_stream_bpc(net, held_text)
            gen = eval_short_generation(net, prompts, max_len=12)
            wf = eval_word_freq_representations(net, train_full)
            results["stages"][name] = {  # type: ignore[index]
                "pass": p_idx,
                "chars_per_pass": len(train_full),
                "train_stats": tr,
                "first_para_retention": ev_fp,
                "val_eval": ev_val,
                "heldout_eval": ev_held,
                "seen_unseen_bpc_gap": float(ev_held["bpc"] - ev_fp["bpc"]),
                "ngram_val": ng_val,
                "ngram_heldout": ng_held,
                "short_gen": gen,
                "word_freq_repr": wf,
            }
            print(
                f"  [{name}] elapsed={tr['elapsed_s']:.1f}s | fp_bpc={ev_fp['bpc']:.3f} acc={ev_fp['acc']:.3f} | "
                f"val_bpc={ev_val['bpc']:.3f} acc={ev_val['acc']:.3f} | held_bpc={ev_held['bpc']:.3f} acc={ev_held['acc']:.3f} | "
                f"uni={ng_held['unigram']['bpc']:.3f} bi={ng_held['bigram']['bpc']:.3f} tri={ng_held['trigram']['bpc']:.3f}"
            )
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            net.save_checkpoint(CKPT_DIR / f"latest_pass{p_idx}.pt")

    if dev.startswith("cuda:") and torch.cuda.is_available():
        results["peak_vram_mib"] = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
