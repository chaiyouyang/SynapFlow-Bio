"""Read-only diagnostic probes for Bio 0.4.4 (BIO-0035 §3 & §4.4).

Strictly detached from generation and plasticity: never modifies network weights or states.
"""

from __future__ import annotations

import numpy as np
import torch

from .substrate import SynapGenesis044Substrate

PREFIX_POOL: tuple[str, ...] = (
    "a ",
    "the ",
    "one ",
    "my ",
    "our ",
    "this ",
    "that ",
    "each ",
    "some ",
    "old ",
    "new ",
    "big ",
    "tiny ",
    "wild ",
    "calm ",
    "fast ",
    "here a ",
    "look a ",
    "see the ",
    "watch a ",
    "meet my ",
    "note the ",
    "by a ",
    "near the ",
    "with a ",
    "past the ",
    "from a ",
    "to the ",
    "yes that ",
    "oh this ",
    "now our ",
    "still a ",
)

SUFFIX_POOL: tuple[str, ...] = (
    " is actually very calm.",
    " was quietly seen near.",
)


def build_64_entity_templates(seed: int = 2026) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return strictly disjoint (32 train, 32 held-out test) (prefix, suffix) template families.

    Every template wraps ALL four entities, preventing template/length/position leakage.
    """
    all_templates: list[tuple[str, str]] = []
    for pfx in PREFIX_POOL:
        for sfx in SUFFIX_POOL:
            all_templates.append((pfx, sfx))
    assert len(all_templates) == 64
    rng = np.random.default_rng(seed)
    order = rng.permutation(64)
    # Split strictly by prefix family so no prefix repeats across train/test!
    pfx_order = rng.permutation(len(PREFIX_POOL))
    train_pfx = set(pfx_order[:16].tolist())
    train_t = [(PREFIX_POOL[pi], sfx) for pi in range(len(PREFIX_POOL)) if pi in train_pfx for sfx in SUFFIX_POOL]
    test_t = [(PREFIX_POOL[pi], sfx) for pi in range(len(PREFIX_POOL)) if pi not in train_pfx for sfx in SUFFIX_POOL]
    assert len(train_t) == 32 and len(test_t) == 32
    _ = order
    return train_t, test_t


def exact_entity_end_index(prefix: str, entity: str) -> int:
    """Exact 0-based index of the final character of `entity` inside `prefix + entity + suffix`."""
    return len(prefix) + len(entity) - 1


@torch.no_grad()
def extract_entity_states(
    net: SynapGenesis044Substrate,
    templates: list[tuple[str, str]],
    entities: list[str],
    offsets: list[int],
    add_noise: bool = False,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Extract read-only P_ctx activity vectors at exact `entity_end + offset` indices."""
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
                    seal = net.run_frame_char(tid, add_noise=add_noise)
                    if pos in wanted:
                        o = wanted[pos]
                        by_off[o][row] = seal.ctx_act.detach().cpu().numpy()
                labels[row] = e_idx
                row += 1
    return by_off, labels


def eval_ridge_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int = 4,
    l2: float = 1.0,
) -> dict[str, float]:
    """Fit diagnostic-only L2 ridge linear probe using train-only centering."""
    mu = x_train.mean(axis=0, keepdims=True)
    xtr = x_train - mu
    xte = x_test - mu

    y_oh = np.eye(n_classes, dtype=np.float32)[y_train]
    n_tr, d = xtr.shape
    if n_tr < d:
        gram = xtr @ xtr.T + l2 * np.eye(n_tr, dtype=np.float32)
        alpha = np.linalg.solve(gram, y_oh)
        w = xtr.T @ alpha
    else:
        gram = xtr.T @ xtr + l2 * np.eye(d, dtype=np.float32)
        w = np.linalg.solve(gram, xtr.T @ y_oh)

    pred_tr = np.argmax(xtr @ w, axis=1)
    pred_te = np.argmax(xte @ w, axis=1)
    return {
        "train_acc": float(np.mean(pred_tr == y_train)),
        "test_acc": float(np.mean(pred_te == y_test)),
        "chance": float(1.0 / n_classes),
    }


def diagnose_wm_5way(
    cue_write_cos_0: float,
    cue_cos_at_gap: float,
    probe_acc_at_gap: float,
    auto_acc_at_gap: float,
    auto_acc_gap4: float,
    shuffled_fb_acc_at_gap: float,
    ideal_gate_acc_at_gap: float,
) -> dict[str, object]:
    """Classify the dominant failure mode among the 5 BIO-0035 §3 failure categories."""
    write_ok = cue_write_cos_0 >= 0.45
    maint_ok = cue_cos_at_gap >= 0.35
    readout_ok = probe_acc_at_gap >= 0.70
    gen_drive_ok = ideal_gate_acc_at_gap >= 0.70
    credit_ok = (auto_acc_at_gap - shuffled_fb_acc_at_gap) >= 0.08

    if not gen_drive_ok:
        primary = "generation_drive_or_carrier_failure"
    elif not write_ok:
        primary = "write_failure"
    elif not maint_ok:
        primary = "maintenance_failure"
    elif not readout_ok:
        primary = "readout_failure"
    elif not credit_ok and (auto_acc_gap4 > auto_acc_at_gap + 0.10):
        primary = "temporal_credit_assignment_failure"
    elif auto_acc_at_gap < 0.70:
        primary = "temporal_credit_assignment_failure"
    else:
        primary = "none_passed"

    return {
        "primary_failure": primary,
        "write_ok": bool(write_ok),
        "maintenance_ok": bool(maint_ok),
        "readout_ok": bool(readout_ok),
        "generation_drive_ok": bool(gen_drive_ok),
        "temporal_credit_ok": bool(credit_ok),
        "metrics": {
            "cue_write_cos_0": float(cue_write_cos_0),
            "cue_cos_at_gap": float(cue_cos_at_gap),
            "probe_acc_at_gap": float(probe_acc_at_gap),
            "auto_acc_at_gap": float(auto_acc_at_gap),
            "auto_acc_gap4": float(auto_acc_gap4),
            "shuffled_fb_acc_at_gap": float(shuffled_fb_acc_at_gap),
            "ideal_gate_acc_at_gap": float(ideal_gate_acc_at_gap),
        },
    }
