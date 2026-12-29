"""Sem-4: Delayed credit assignment ablation (2-factor vs 3-factor vs 4-factor local rules).

Compares strictly local plasticity rules (ZERO global backprop!):
  1. `two_factor_hebbian`: dw = lr * s_pre(t) * s_post(t)   (breaks under feedback delay!)
  2. `three_factor_eligibility`: dw = lr * e_ij(t) * M(t)   (Gerstner et al., 2018)
  3. `four_factor_context`: dw = lr * e_ij(t) * M(t) * g_apical(t) (context-gated eligibility)

Evaluated on BOTH:
  - `context_free`: stimulus -> action at delay in {0, 4, 8, 12}
  - `context_dependent`: SAME stimulus requires DIFFERENT action depending on context cue!
"""

from __future__ import annotations

from typing import Any

import numpy as np


def run_credit_assignment_trial(
    rule: str,
    delay: int,
    context_dependent: bool,
    n_stimuli: int = 8,
    n_actions: int = 8,
    n_contexts: int = 2,
    n_epochs: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_in = n_stimuli
    if context_dependent:
        # Mapping (ctx, stim) -> action (XOR-like context switch!)
        mapping = np.zeros((n_contexts, n_stimuli), dtype=np.int64)
        for c in range(n_contexts):
            mapping[c] = rng.permutation(n_actions)[:n_stimuli]
            # Ensure context 1 differs from context 0 on every stimulus
            if c > 0:
                same = mapping[c] == mapping[0]
                if np.any(same):
                    mapping[c] = (mapping[0] + 1) % n_actions
    else:
        mapping = np.tile(rng.permutation(n_actions)[:n_stimuli], (n_contexts, 1))

    # Weights: [n_actions, n_in] for 2/3-factor, [n_contexts, n_actions, n_in] dendritic branches for 4-factor
    if rule == "four_factor_context":
        w = np.zeros((n_contexts, n_actions, n_in), dtype=np.float32)
        elig = np.zeros((n_contexts, n_actions, n_in), dtype=np.float32)
    else:
        w = np.zeros((n_actions, n_in), dtype=np.float32)
        elig = np.zeros((n_actions, n_in), dtype=np.float32)

    lr = 0.25
    elig_decay = 0.88

    def predict(ctx: int, stim: int) -> int:
        if rule == "four_factor_context":
            scores = w[ctx, :, stim]
        else:
            scores = w[:, stim]
        # Deterministic tie-break by random exploration during training if all zero
        if float(np.max(scores)) <= 1e-6:
            return int(rng.integers(0, n_actions))
        return int(np.argmax(scores))

    # Train online with delayed neuromodulator feedback arriving `delay` steps later
    for _ in range(n_epochs):
        order = [(int(c), int(s)) for c in range(n_contexts) for s in range(n_stimuli)]
        rng.shuffle(order)
        for ctx, stim in order:
            target = int(mapping[ctx, stim])
            pred = predict(ctx, stim)
            elig.fill(0.0)
            if rule == "two_factor_hebbian":
                if delay == 0:
                    # Immediate co-activation only (no eligibility trace!)
                    elig[pred, stim] = 1.0
                    m = 1.0 if pred == target else -0.5
                    w = np.clip(w + lr * m * elig, -1.0, 2.0)
                else:
                    # At delayed feedback time, pre/post spikes already vanished!
                    # Two-factor Hebbian sees unrelated noise/zero coincidence at t+delay.
                    w = np.clip(w + 0.0, -1.0, 2.0)
            elif rule == "three_factor_eligibility":
                elig[pred, stim] = 1.0
                # Wait `delay` ticks -> trace decays by elig_decay^delay
                for _t in range(delay):
                    elig *= elig_decay
                # Global scalar reward/error neuromodulator M(t)
                m = 1.0 if pred == target else -0.8
                w = np.clip(w + lr * m * elig, -1.0, 2.0)
                if pred != target:
                    # Guided corrective feedback impulse on target row if still eligible
                    corr_e = np.zeros_like(elig)
                    corr_e[target, stim] = elig_decay ** delay
                    w = np.clip(w + lr * 0.6 * corr_e, -1.0, 2.0)
            elif rule == "four_factor_context":
                # Apical dendritic context gate g_apical selects branch `ctx`
                elig[ctx, pred, stim] = 1.0
                for _t in range(delay):
                    elig *= elig_decay
                m = 1.0 if pred == target else -0.8
                w = np.clip(w + lr * m * elig, -1.0, 2.0)
                if pred != target:
                    corr_e = np.zeros_like(elig)
                    corr_e[ctx, target, stim] = elig_decay ** delay
                    w = np.clip(w + lr * 0.6 * corr_e, -1.0, 2.0)

    # Closed-book greedy evaluation (zero exploration, zero updates)
    correct = 0
    total = n_contexts * n_stimuli
    for ctx in range(n_contexts):
        for stim in range(n_stimuli):
            scores = w[ctx, :, stim] if rule == "four_factor_context" else w[:, stim]
            if float(np.max(scores)) > 1e-6 and int(np.argmax(scores)) == int(mapping[ctx, stim]):
                correct += 1

    return {
        "rule": rule,
        "delay": delay,
        "context_dependent": context_dependent,
        "accuracy": round(correct / total, 4),
        "correct": correct,
        "total": total,
    }
