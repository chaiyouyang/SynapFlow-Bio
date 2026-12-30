"""Read-only diagnostic probes, disjoint prefix+suffix templates, and bounded CIs for Bio 0.4.5 (BIO-0039)."""

from __future__ import annotations

import math

import numpy as np
import torch

from .substrate import SynapGenesis045Substrate

PREFIX_POOL: tuple[str, ...] = (
    "a ", "the ", "one ", "my ", "our ", "this ", "that ", "each ",
    "some ", "old ", "new ", "big ", "tiny ", "wild ", "calm ", "fast ",
    "here a ", "look a ", "see the ", "watch a ", "meet my ", "note the ", "by a ", "near the ",
    "with a ", "past the ", "from a ", "to the ", "yes that ", "oh this ", "now our ", "still a ",
)

# 16 distinct suffix families (8 train / 8 held-out test -> ZERO prefix AND suffix overlap!)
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


def wilson_ci(hits: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Bounded [0, 1] Wilson score confidence interval for binomial proportions."""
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
    seed: int = 4500,
    clamp_unit: bool = True,
) -> list[float]:
    """Seed-cluster bootstrap 95% CI (clamped to [0, 1] for rates; unclamped for paired diffs)."""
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
    """Split strictly into disjoint train (16 pfx x 8 sfx = 128) and held-out test (16 pfx x 8 sfx = 128)."""
    rng = np.random.default_rng(seed)
    p_ord = rng.permutation(len(PREFIX_POOL))
    s_ord = rng.permutation(len(SUFFIX_POOL))
    tr_p = [PREFIX_POOL[int(i)] for i in p_ord[:16]]
    te_p = [PREFIX_POOL[int(i)] for i in p_ord[16:]]
    tr_s = [SUFFIX_POOL[int(i)] for i in s_ord[:8]]
    te_s = [SUFFIX_POOL[int(i)] for i in s_ord[8:]]
    assert len(set(tr_p) & set(te_p)) == 0
    assert len(set(tr_s) & set(te_s)) == 0
    tr = [(p, s) for p in tr_p for s in tr_s]
    te = [(p, s) for p in te_p for s in te_s]
    return tr, te


def exact_entity_end_index(prefix: str, entity: str) -> int:
    return len(prefix) + len(entity) - 1


@torch.no_grad()
def extract_entity_states(
    net: SynapGenesis045Substrate,
    templates: list[tuple[str, str]],
    entities: list[str],
    offsets: list[int],
    add_noise: bool = False,
    wm_mode: str = "no_wm",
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
                net.reset_dynamics(reset_wm=True)
                wanted = {end_i + o: o for o in offsets if end_i + o < len(ids)}
                for pos, tid in enumerate(ids):
                    seal = net.step_frame_with_wm(tid, wm_mode=wm_mode, add_noise=add_noise, explore=False, sample_idx=row, step_idx=pos)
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
