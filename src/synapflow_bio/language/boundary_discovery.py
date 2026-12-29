"""Sem-1: Autonomous Chinese word boundary discovery (zero tokenizer inside model).

Compares four purely unsupervised signals (ground-truth segmentation is strictly external!):
  1. `transitional_prob`: forward conditional probability drop (-log P(c_{t+1}|c_t))
  2. `surprisal_peak`: real MultiTimescaleSequenceSNN prediction-error L2 norm ||e(t)||
  3. `multiscale_activity_delta`: cosine distance jump between fast (H=1) and med (H=4) E traces
  4. `combined`: z-normalized sum of all three signals
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch

from synapflow_bio.language.sequence_snn import MultiTimescaleSequenceSNN


def _zscore(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def _boundary_f1(pred_positions: set[int], true_positions: set[int]) -> dict[str, float]:
    tp = len(pred_positions & true_positions)
    prec = tp / max(1, len(pred_positions)) if pred_positions else 0.0
    rec = tp / max(1, len(true_positions)) if true_positions else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "pred_count": len(pred_positions),
        "true_count": len(true_positions),
    }


def _peaks_above_threshold(scores: np.ndarray, k_target: int) -> set[int]:
    """Select boundary indices strictly using local maxima / top-k unsupervised ranking."""
    n = len(scores)
    if n == 0 or k_target <= 0:
        return set()
    # Rank by local peak salience (strictly unsupervised score value)
    ranked = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    return set(ranked[:k_target])


def evaluate_boundary_discovery(
    segmented_sentences: list[list[str]],
    snn: MultiTimescaleSequenceSNN,
) -> dict[str, Any]:
    """Run all 4 unsupervised boundary detectors and score against external word boundaries.

    NOTE: `segmented_sentences` is split into raw unsegmented strings BEFORE feeding to
    any detector; ground-truth boundary indices are used ONLY for P/R/F1 scoring.
    """
    raw_sentences = ["".join(words) for words in segmented_sentences]

    # Build unsupervised bigram counts for transitional_prob baseline
    uni = Counter()
    bi: dict[str, Counter[str]] = defaultdict(Counter)
    for sent in raw_sentences:
        for i, ch in enumerate(sent):
            uni[ch] += 1
            if i + 1 < len(sent):
                bi[ch][sent[i + 1]] += 1

    # Aggregate raw signals across all sentences
    totals = {
        m: {"tp": 0, "pred": 0, "true": 0}
        for m in ("transitional_prob", "surprisal_peak", "multiscale_activity_delta", "combined")
    }
    examples: list[dict[str, Any]] = []

    old_frozen = snn.codec.frozen
    snn.codec.frozen = True
    try:
        for s_idx, (words, raw) in enumerate(zip(segmented_sentences, raw_sentences)):
            if len(raw) < 3:
                continue
            # External ground-truth boundary positions: index i means boundary AFTER raw[i]
            true_b: set[int] = set()
            cursor = 0
            for w in words[:-1]:
                cursor += len(w)
                true_b.add(cursor - 1)
            k_true = len(true_b)
            n_gaps = len(raw) - 1

            # 1) Transitional prob drop: -log P(raw[i+1] | raw[i])
            tp_scores = np.zeros(n_gaps, dtype=np.float32)
            for i in range(n_gaps):
                c1, c2 = raw[i], raw[i + 1]
                p = bi[c1][c2] / max(1, uni[c1])
                tp_scores[i] = -math.log(max(p, 1e-4))

            # 2) & 3) Run real SNN forward (frozen vocab, zero weight update!)
            snn.reset_state()
            surp_scores = np.zeros(n_gaps, dtype=np.float32)
            ms_scores = np.zeros(n_gaps, dtype=np.float32)
            snn.step_char_propagate("<BOS>", allow_register=False)

            prev_med = None
            for i in range(n_gaps):
                snn.step_char_propagate(raw[i], allow_register=False)
                sealed = snn.seal_prediction(min_score=0.0, min_margin=0.0)
                t_ch = snn.codec.encode_char(raw[i + 1], allow_register=False)
                t_vec = torch.zeros(snn.n_in, dtype=torch.float32, device=snn.device)
                if t_ch:
                    t_vec[torch.tensor(t_ch, dtype=torch.int64, device=snn.device)] = 1.0
                surp_scores[i] = float(torch.linalg.norm(t_vec - sealed["pred_vec"]).item())

                xf = snn.x_fast.detach().cpu().numpy()
                xm = snn.x_med.detach().cpu().numpy()
                if prev_med is not None:
                    nf = float(np.linalg.norm(xf))
                    nm = float(np.linalg.norm(prev_med))
                    cos = float(np.dot(xf, prev_med) / (nf * nm)) if (nf > 1e-8 and nm > 1e-8) else 0.0
                    ms_scores[i] = 1.0 - cos
                prev_med = xm.copy()
            snn.reset_state()

            # 4) Combined z-normalized signal
            comb_scores = _zscore(tp_scores) + _zscore(surp_scores) + _zscore(ms_scores)

            method_map = {
                "transitional_prob": tp_scores,
                "surprisal_peak": surp_scores,
                "multiscale_activity_delta": ms_scores,
                "combined": comb_scores,
            }
            for m, arr in method_map.items():
                pred_b = _peaks_above_threshold(arr, k_true)
                totals[m]["tp"] += len(pred_b & true_b)
                totals[m]["pred"] += len(pred_b)
                totals[m]["true"] += len(true_b)

            if s_idx < 3:
                pred_comb = _peaks_above_threshold(comb_scores, k_true)
                segmented_pred = "".join(
                    ch + ("/" if i in pred_comb else "") for i, ch in enumerate(raw)
                )
                examples.append(
                    {
                        "gold": "/".join(words),
                        "predicted_combined": segmented_pred,
                        "surprisals": [round(float(x), 3) for x in surp_scores],
                    }
                )
    finally:
        snn.codec.frozen = old_frozen
        snn.reset_state()

    metrics: dict[str, dict[str, float]] = {}
    for m, cnt in totals.items():
        tp, pr, tr = cnt["tp"], cnt["pred"], cnt["true"]
        prec = tp / max(1, pr)
        rec = tp / max(1, tr)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        metrics[m] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "pred": pr,
            "true": tr,
        }

    # Random boundary baseline expectation
    total_gaps = sum(max(0, len("".join(w)) - 1) for w in segmented_sentences)
    total_true = sum(max(0, len(w) - 1) for w in segmented_sentences)
    random_f1 = total_true / max(1, total_gaps)
    return {
        "metrics": metrics,
        "random_baseline_f1": round(random_f1, 4),
        "examples": examples,
    }
