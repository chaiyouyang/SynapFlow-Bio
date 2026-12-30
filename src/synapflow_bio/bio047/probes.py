"""Read-only diagnostic probes, strict 2AFC scorer, cosine LR schedule, hard P_ep separability guard, bounded CIs, and n-gram BPC baselines for Bio 0.4.7."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import torch

from .substrate import EpCueRecord047, SynapGenesis047Substrate

PREFIX_POOL: tuple[str, ...] = (
    "a ", "the ", "one ", "my ", "our ", "this ", "that ", "each ",
    "some ", "old ", "new ", "big ", "tiny ", "wild ", "calm ", "fast ",
    "here a ", "look a ", "see the ", "watch a ", "meet my ", "note the ", "by a ", "near the ",
    "with a ", "past the ", "from a ", "to the ", "yes that ", "oh this ", "now our ", "still a ",
)

SUFFIX_POOL: tuple[str, ...] = (
    " is actually very calm.",
    " was quietly seen near.",
    " stays mostly in shade.",
    " moves softly by dusk.",
    " sits calmly on grass.",
    " looks bright in light.",
    " sleeps gently at home.",
    " waits patiently today.",
    " runs freely out west.",
    " jumps quickly up high.",
    " rests nicely near ice.",
    " walks slowly on sand.",
    " hides under dry wood.",
    " plays happily all day.",
    " turns around very fast.",
    " remains safe for now.",
)


def cosine_lr_scale(step: int, total_steps: int, min_ratio: float = 0.1875) -> float:
    """Smooth cosine decay multiplier in [min_ratio, 1.0]."""
    if total_steps <= 1:
        return 1.0
    p = min(1.0, max(0.0, float(step) / float(total_steps - 1)))
    return float(min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * p)))


def score_2afc_from_counts(
    tok_counts: torch.Tensor | np.ndarray,
    id_target: int,
    id_foil: int,
    tie_rng: np.random.Generator | None = None,
) -> dict[str, float | int | bool]:
    """Strict 2-alternative forced choice (exact 50% chance) between target & foil tokens."""
    arr = tok_counts.detach().float().cpu().numpy() if isinstance(tok_counts, torch.Tensor) else np.asarray(tok_counts, dtype=np.float32)
    c_t = float(arr[int(id_target)])
    c_f = float(arr[int(id_foil)])
    margin = c_t - c_f
    is_tie = bool(abs(margin) <= 1e-9)
    both_zero = bool(c_t <= 0.0 and c_f <= 0.0)
    if is_tie:
        if tie_rng is not None:
            correct = bool(int(tie_rng.integers(0, 2)) == 1)
        else:
            correct = False  # deterministic conservative fallback when no RNG supplied
        soft_acc = 0.5
    else:
        correct = bool(c_t > c_f)
        soft_acc = 1.0 if correct else 0.0
    return {
        "c_target": c_t,
        "c_foil": c_f,
        "margin": margin,
        "is_tie": is_tie,
        "both_zero": both_zero,
        "correct": correct,
        "soft_acc": soft_acc,
    }


def wilson_ci(hits: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = float(hits) / float(total)
    n = float(total)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def cluster_bootstrap_ci(
    seed_vals: list[float],
    n_boot: int = 2000,
    seed: int = 4700,
    clamp_unit: bool = True,
) -> list[float]:
    arr = np.asarray(seed_vals, dtype=np.float64)
    if len(arr) < 2:
        m = float(arr.mean()) if len(arr) == 1 else 0.0
        return [m, m]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
    if clamp_unit:
        lo, hi = max(0.0, lo), min(1.0, hi)
    return [lo, hi]


def build_disjoint_prefix_suffix_templates(seed: int = 2026) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    p_ord = rng.permutation(len(PREFIX_POOL))
    s_ord = rng.permutation(len(SUFFIX_POOL))
    tr_p = [PREFIX_POOL[int(i)] for i in p_ord[:16]]
    te_p = [PREFIX_POOL[int(i)] for i in p_ord[16:]]
    tr_s = [SUFFIX_POOL[int(i)] for i in s_ord[:8]]
    te_s = [SUFFIX_POOL[int(i)] for i in s_ord[8:]]
    assert len(set(tr_p) & set(te_p)) == 0
    assert len(set(tr_s) & set(te_s)) == 0
    return [(p, s) for p in tr_p for s in tr_s], [(p, s) for p in te_p for s in te_s]


def exact_entity_end_index(prefix: str, entity: str) -> int:
    return len(prefix) + len(entity) - 1


@torch.no_grad()
def extract_entity_states(
    net: SynapGenesis047Substrate,
    templates: list[tuple[str, str]],
    entities: list[str],
    offsets: list[int],
    add_noise: bool = False,
    wm_policy_mode: str = "no_wm",
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    n_samples = len(templates) * len(entities)
    d = net.cfg.n_ctx
    by_off: dict[int, np.ndarray] = {o: np.zeros((n_samples, d), dtype=np.float32) for o in offsets}
    labels = np.zeros(n_samples, dtype=np.int64)
    max_off = max(offsets)

    row = 0
    with net.eval_context():
        for pfx, sfx in templates:
            for e_idx, ent in enumerate(entities):
                text = pfx + ent + sfx
                end_i = exact_entity_end_index(pfx, ent)
                want_stop = min(len(text), end_i + max_off + 1)
                ids = net.codec.encode_ids(text[:want_stop])
                net.reset_dynamics(reset_wm=True, reset_fast=True)
                wanted = {end_i + o: o for o in offsets if end_i + o < len(ids)}
                for pos, tid in enumerate(ids):
                    seal = net.step_frame_with_wm(
                        tid, wm_policy_mode=wm_policy_mode, add_noise=add_noise,
                        explore=False, sample_idx=row, step_idx=pos, allow_fast_write=False,
                    )
                    if pos in wanted:
                        by_off[wanted[pos]][row] = seal.ctx_act.detach().cpu().numpy()
                labels[row] = e_idx
                row += 1
    return by_off, labels


def fit_ridge_weights(x_train: np.ndarray, y_train: np.ndarray, n_classes: int = 4, l2: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    mu = x_train.mean(axis=0, keepdims=True)
    xtr = x_train - mu
    y_oh = np.eye(n_classes, dtype=np.float32)[y_train]
    n_tr, d = xtr.shape
    if n_tr < d:
        gram = xtr @ xtr.T + l2 * np.eye(n_tr, dtype=np.float32)
        w = xtr.T @ np.linalg.solve(gram, y_oh)
    else:
        gram = xtr.T @ xtr + l2 * np.eye(d, dtype=np.float32)
        w = np.linalg.solve(gram, xtr.T @ y_oh)
    return mu, w


def eval_ridge_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int = 4,
    l2: float = 1.0,
) -> dict[str, float]:
    mu, w = fit_ridge_weights(x_train, y_train, n_classes=n_classes, l2=l2)
    pred_tr = np.argmax((x_train - mu) @ w, axis=1)
    pred_te = np.argmax((x_test - mu) @ w, axis=1)
    return {
        "train_acc": float(np.mean(pred_tr == y_train)),
        "test_acc": float(np.mean(pred_te == y_test)),
        "chance": float(1.0 / n_classes),
    }


def cosine_sim_np(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def effective_rank_np(vecs: np.ndarray) -> float:
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    ss = float(s.sum())
    if ss < 1e-10:
        return 1.0
    p = s / ss
    p = p[p > 1e-12]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def evaluate_ep_separability(
    cues: list[EpCueRecord047 | None],
    item_labels: list[int],
    n_ep_pop: int = 512,
    min_valid_coverage: float = 0.90,
) -> dict[str, object]:
    """Hard P_ep validity guard: refuses to fabricate cosine/rank from silent zero vectors."""
    n_total = len(cues)
    if n_total == 0:
        return {"status": "INVALID_SILENT_ENCODING", "valid": False, "non_zero_cue_coverage": 0.0, "n_total": 0, "n_valid": 0}

    valid_vecs: list[np.ndarray] = []
    valid_labels: list[int] = []
    active_neuron_hits = np.zeros(n_ep_pop, dtype=np.int64)
    byte_sizes: list[int] = []

    for rec, lbl in zip(cues, item_labels):
        if rec is None or len(rec.indices) == 0 or float(rec.values.sum()) <= 0.0:
            continue
        v = np.zeros(n_ep_pop, dtype=np.float32)
        v[rec.indices.astype(np.int64)] = rec.values.astype(np.float32) / 255.0
        if float(np.linalg.norm(v)) <= 1e-8:
            continue
        valid_vecs.append(v)
        valid_labels.append(int(lbl))
        active_neuron_hits[rec.indices.astype(np.int64)] += 1
        byte_sizes.append(rec.byte_size())

    n_valid = len(valid_vecs)
    coverage = float(n_valid / max(1, n_total))
    if coverage < float(min_valid_coverage) or n_valid < 2:
        return {
            "status": "INVALID_SILENT_ENCODING",
            "valid": False,
            "non_zero_cue_coverage": coverage,
            "n_total": n_total,
            "n_valid": n_valid,
            "unique_active_neurons": int((active_neuron_hits > 0).sum()),
            "pairwise_cos_diff": None,
            "same_item_repeat_cos": None,
            "effective_rank": None,
            "detached_loo_acc": None,
            "bytes_per_cue": float(np.mean(byte_sizes)) if byte_sizes else 0.0,
        }

    mat = np.stack(valid_vecs)
    lbl_arr = np.asarray(valid_labels, dtype=np.int64)
    same_cos, diff_cos = [], []
    for i in range(n_valid):
        for j in range(i + 1, n_valid):
            c = cosine_sim_np(mat[i], mat[j])
            if lbl_arr[i] == lbl_arr[j]:
                same_cos.append(c)
            else:
                diff_cos.append(c)

    loo_hits = 0
    for i in range(n_valid):
        best_j, best_c = -1, -2.0
        for j in range(n_valid):
            if i == j:
                continue
            c = cosine_sim_np(mat[i], mat[j])
            if c > best_c:
                best_c = c
                best_j = j
        if best_j >= 0 and lbl_arr[best_j] == lbl_arr[i]:
            loo_hits += 1

    n_classes = max(1, len(set(valid_labels)))
    return {
        "status": "VALID",
        "valid": True,
        "non_zero_cue_coverage": coverage,
        "n_total": n_total,
        "n_valid": n_valid,
        "unique_active_neurons": int((active_neuron_hits > 0).sum()),
        "pairwise_cos_diff": float(np.mean(diff_cos)) if diff_cos else None,
        "same_item_repeat_cos": float(np.mean(same_cos)) if same_cos else None,
        "effective_rank": float(effective_rank_np(mat)),
        "detached_loo_acc": float(loo_hits / n_valid),
        "chance": float(1.0 / n_classes),
        "bytes_per_cue": float(np.mean(byte_sizes)) if byte_sizes else 0.0,
    }


def ngram_baseline_bpc(train_text: str, eval_text: str, vocab_size: int = 101, alpha: float = 0.5) -> dict[str, dict[str, float]]:
    """Compute exact unigram, bigram, and trigram add-alpha smoothed BPC & accuracy on eval_text.

    Caller MUST pass Alice train split ONLY as train_text (never refit on Sherlock, BIO-0047 §5).
    """
    uni = Counter(train_text)
    uni_tot = sum(uni.values())
    bi: dict[str, Counter[str]] = defaultdict(Counter)
    bi_tot: dict[str, int] = defaultdict(int)
    tri: dict[str, Counter[str]] = defaultdict(Counter)
    tri_tot: dict[str, int] = defaultdict(int)

    for i in range(len(train_text) - 1):
        c1, c2 = train_text[i], train_text[i + 1]
        bi[c1][c2] += 1
        bi_tot[c1] += 1
    for i in range(len(train_text) - 2):
        ctx, c3 = train_text[i : i + 2], train_text[i + 2]
        tri[ctx][c3] += 1
        tri_tot[ctx] += 1

    v = float(vocab_size)
    out: dict[str, dict[str, float]] = {}

    u_bits, u_hits, u_n = 0.0, 0, 0
    u_top = uni.most_common(1)[0][0] if uni else " "
    for ch in eval_text:
        p = (uni[ch] + alpha) / (uni_tot + alpha * v)
        u_bits += -math.log2(max(p, 1e-12))
        u_hits += int(ch == u_top)
        u_n += 1
    out["unigram"] = {"bpc": float(u_bits / max(1, u_n)), "acc": float(u_hits / max(1, u_n))}

    b_bits, b_hits, b_n = 0.0, 0, 0
    bi_top = {k: cnt.most_common(1)[0][0] for k, cnt in bi.items()}
    for i in range(len(eval_text) - 1):
        c1, c2 = eval_text[i], eval_text[i + 1]
        cnt = bi.get(c1)
        tot = bi_tot.get(c1, 0)
        p = ((cnt[c2] if cnt else 0) + alpha) / (tot + alpha * v)
        b_bits += -math.log2(max(p, 1e-12))
        pred = bi_top.get(c1, u_top)
        b_hits += int(c2 == pred)
        b_n += 1
    out["bigram"] = {"bpc": float(b_bits / max(1, b_n)), "acc": float(b_hits / max(1, b_n))}

    t_bits, t_hits, t_n = 0.0, 0, 0
    tri_top = {k: cnt.most_common(1)[0][0] for k, cnt in tri.items()}
    for i in range(len(eval_text) - 2):
        ctx, c3 = eval_text[i : i + 2], eval_text[i + 2]
        cnt = tri.get(ctx)
        tot = tri_tot.get(ctx, 0)
        if tot > 0 and cnt is not None:
            p = (cnt[c3] + alpha) / (tot + alpha * v)
            pred = tri_top[ctx]
        else:
            c1 = eval_text[i + 1]
            bcnt = bi.get(c1)
            btot = bi_tot.get(c1, 0)
            p = ((bcnt[c3] if bcnt else 0) + alpha) / (btot + alpha * v)
            pred = bi_top.get(c1, u_top)
        t_bits += -math.log2(max(p, 1e-12))
        t_hits += int(c3 == pred)
        t_n += 1
    out["trigram"] = {"bpc": float(t_bits / max(1, t_n)), "acc": float(t_hits / max(1, t_n))}
    return out
