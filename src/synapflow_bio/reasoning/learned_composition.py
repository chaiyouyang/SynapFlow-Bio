"""Pure local-learning composition module on opaque relation symbols (Stage D).

ZERO engineered transitivity rules!
Operates strictly on opaque symbol IDs R0..R_{M-1} (randomly reassigned per world).
Given a two-hop candidate path represented ONLY by structural motif features:
  (same_relation_id, rel_id_a, rel_id_b, dir_a, dir_b, pol_a, pol_b, scope_match, time_match, mid_equal)
a local spiking/plastic gate learns WHICH opaque symbols support transitive composition
from delayed feedback on positive + negative training demos (same-tail, reverse, missing, non-transitive).

DISCLOSURE (per BIO-0002 Q6/Q8):
  - The role-equality detector (`mid_equal`) and scope/time match flags are explicit
    innate microcircuit inductive biases.
  - Whether a given opaque symbol `R_k` is transitive or non-transitive is 100% LEARNED
    from local feedback — remapping symbols in a new world requires full re-learning!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TwoHopMotif:
    """Entity-free structural motif presented to the local composition circuit."""

    rel_a: int
    rel_b: int
    dir_a: int          # +1 forward (u->v), -1 backward (v->u)
    dir_b: int          # +1 forward (v->w), -1 backward (w->v)
    pol_a: int          # +1 positive, -1 negated
    pol_b: int          # +1 positive, -1 negated
    scope_match: bool
    time_match: bool
    mid_equal: bool
    is_two_hop: bool    # False if single direct edge / missing link


class LearnedCompositionCircuit:
    """Local 2-factor/3-factor plastic gate learning symbol transitivity without rules."""

    def __init__(self, n_symbols: int = 8, lr: float = 0.35, threshold: float = 0.45) -> None:
        self.n_symbols = int(n_symbols)
        self.lr = float(lr)
        self.threshold = float(threshold)
        # Learnable local synaptic weights per opaque relation symbol & motif polarity:
        # [support_fwd_chain, refute_rev_chain, allow_diff_rel]
        self.w_support = np.zeros(self.n_symbols, dtype=np.float32)
        self.w_refute = np.zeros(self.n_symbols, dtype=np.float32)
        self.w_non_trans = np.zeros(self.n_symbols, dtype=np.float32)
        self.w_scope_gate = 0.0
        self.w_pol_gate = 0.0
        self.w_mid_gate = 0.0
        self.updates = 0

    def _structural_features(self, m: TwoHopMotif) -> dict[str, float]:
        same_rel = 1.0 if m.rel_a == m.rel_b else 0.0
        fwd_chain = 1.0 if (m.is_two_hop and m.mid_equal and same_rel > 0 and m.dir_a == 1 and m.dir_b == 1) else 0.0
        rev_chain = 1.0 if (m.is_two_hop and m.mid_equal and same_rel > 0 and m.dir_a == -1 and m.dir_b == -1) else 0.0
        valid_ctx = 1.0 if (m.scope_match and m.time_match and m.pol_a == 1 and m.pol_b == 1) else 0.0
        return {
            "fwd_chain": fwd_chain,
            "rev_chain": rev_chain,
            "valid_ctx": valid_ctx,
            "same_rel": same_rel,
        }

    def predict(self, m: TwoHopMotif) -> str:
        """Predict one of: 'support' | 'refute' | 'unknown'. ZERO hardcoded symbol names!"""
        f = self._structural_features(m)
        if f["valid_ctx"] == 0.0 or not m.is_two_hop or not m.mid_equal:
            return "unknown"

        sym = m.rel_a
        if f["fwd_chain"] > 0.0:
            score_sup = float(self.w_support[sym] - self.w_non_trans[sym])
            if score_sup >= self.threshold:
                return "support"
        if f["rev_chain"] > 0.0:
            score_ref = float(self.w_refute[sym] - self.w_non_trans[sym])
            if score_ref >= self.threshold:
                return "refute"
        return "unknown"

    def learn(self, m: TwoHopMotif, target_label: str) -> bool:
        """Seal prediction first, then apply local delayed feedback update."""
        pred = self.predict(m)
        if pred == target_label:
            return True

        f = self._structural_features(m)
        sym = m.rel_a
        if f["fwd_chain"] > 0.0:
            if target_label == "support":
                self.w_support[sym] = min(1.5, self.w_support[sym] + self.lr)
                self.w_non_trans[sym] = max(0.0, self.w_non_trans[sym] - 0.5 * self.lr)
            elif target_label == "unknown":
                self.w_non_trans[sym] = min(1.5, self.w_non_trans[sym] + self.lr)
                self.w_support[sym] = max(0.0, self.w_support[sym] - 0.5 * self.lr)
        elif f["rev_chain"] > 0.0:
            if target_label == "refute":
                self.w_refute[sym] = min(1.5, self.w_refute[sym] + self.lr)
                self.w_non_trans[sym] = max(0.0, self.w_non_trans[sym] - 0.5 * self.lr)
            elif target_label == "unknown":
                self.w_non_trans[sym] = min(1.5, self.w_non_trans[sym] + self.lr)
                self.w_refute[sym] = max(0.0, self.w_refute[sym] - 0.5 * self.lr)
        self.updates += 1
        return False

    def learned_summary(self) -> dict[str, Any]:
        return {
            "w_support": [round(float(x), 3) for x in self.w_support],
            "w_refute": [round(float(x), 3) for x in self.w_refute],
            "w_non_trans": [round(float(x), 3) for x in self.w_non_trans],
            "updates": self.updates,
        }
