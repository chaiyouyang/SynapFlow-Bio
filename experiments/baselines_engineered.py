"""ISOLATED non-learning / engineered control baselines for Bio 0.2 benchmarks.

IMPORTANT:
  Everything in this file lives under `experiments/` (NOT `src/synapflow_bio/`).
  Engineered rule baselines are strictly tagged `is_engineered_rule=True` and are
  NEVER counted toward autonomous neural/semantic learning scores.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np


class RawNearestPrototype:
    """Faithful unhandicapped nearest-prototype cosine classifier on raw sparse cues."""

    def __init__(self, n_channels: int = 256) -> None:
        self.n_channels = int(n_channels)
        self.prototypes: dict[int, np.ndarray] = {}

    def teach(self, cue_channels: list[int], label_id: int) -> None:
        vec = np.zeros(self.n_channels, dtype=np.float32)
        if cue_channels:
            vec[cue_channels] = 1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
        self.prototypes[label_id] = vec

    def predict(
        self,
        cue_channels: list[int],
        min_score: float = 0.45,
        min_margin: float = 0.05,
    ) -> tuple[int | None, float, float]:
        if not self.prototypes or not cue_channels:
            return None, 0.0, 0.0
        q = np.zeros(self.n_channels, dtype=np.float32)
        q[cue_channels] = 1.0
        q /= float(np.linalg.norm(q))
        scores = sorted(
            ((lid, float(np.dot(q, proto))) for lid, proto in self.prototypes.items()),
            key=lambda kv: (-kv[1], kv[0]),
        )
        s1_id, s1 = scores[0]
        s2 = scores[1][1] if len(scores) > 1 else 0.0
        margin = s1 - s2
        if s1 < min_score or margin < min_margin:
            return None, s1, margin
        return s1_id, s1, margin


class RandomENearestPrototype:
    """Nearest-prototype classifier on fixed random E spike features (isolates encoding)."""

    def __init__(self, n_in: int = 256, n_e: int = 512, seed: int = 100) -> None:
        rng = np.random.default_rng(seed)
        self.w_in_e = np.zeros((n_e, n_in), dtype=np.float32)
        for ch in range(n_in):
            tgt = rng.choice(n_e, size=24, replace=False)
            self.w_in_e[tgt, ch] = 0.42
        self.prototypes: dict[int, np.ndarray] = {}

    def _feat(self, cue_channels: list[int]) -> np.ndarray:
        x = np.zeros(self.w_in_e.shape[1], dtype=np.float32)
        if cue_channels:
            x[cue_channels] = 1.0
        sp = (self.w_in_e @ x >= 1.0).astype(np.float32)
        n = float(np.linalg.norm(sp))
        return sp / n if n > 0 else sp

    def teach(self, cue_channels: list[int], label_id: int) -> None:
        self.prototypes[label_id] = self._feat(cue_channels)

    def predict(
        self,
        cue_channels: list[int],
        min_score: float = 0.35,
        min_margin: float = 0.03,
    ) -> tuple[int | None, float, float]:
        if not self.prototypes:
            return None, 0.0, 0.0
        q = self._feat(cue_channels)
        if float(np.linalg.norm(q)) < 1e-8:
            return None, 0.0, 0.0
        scores = sorted(
            ((lid, float(np.dot(q, proto))) for lid, proto in self.prototypes.items()),
            key=lambda kv: (-kv[1], kv[0]),
        )
        s1_id, s1 = scores[0]
        s2 = scores[1][1] if len(scores) > 1 else 0.0
        margin = s1 - s2
        if s1 < min_score or margin < min_margin:
            return None, s1, margin
        return s1_id, s1, margin


class NgramBaseline:
    """Exact n-gram baseline (n=1..5) for Stage C / 0.2-B comparison."""

    def __init__(self, n: int = 2) -> None:
        self.n = int(n)
        self.counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)

    def train_sentence(self, text: str) -> None:
        toks = ["<BOS>"] + list(text) + ["<EOS>"]
        for i in range(len(toks) - 1):
            ctx_start = max(0, i - (self.n - 1) + 1)
            ctx = tuple(toks[ctx_start : i + 1]) if self.n > 1 else ()
            self.counts[ctx][toks[i + 1]] += 1

    def predict_next(self, context: list[str]) -> str | None:
        ctx = tuple(context[-(self.n - 1) :]) if self.n > 1 else ()
        c = self.counts.get(ctx)
        if not c:
            return None
        return c.most_common(1)[0][0]


class CueLatch1BitBaseline:
    """Appendix B sanity baseline: explicitly latches the very first cue character."""

    def __init__(self) -> None:
        self.cue_to_target: dict[str, str] = {}

    def train_pair(self, first_char: str, target_char: str) -> None:
        self.cue_to_target[first_char] = target_char

    def predict(self, first_char: str) -> str | None:
        return self.cue_to_target.get(first_char)


class ExplicitRelationGraphBaseline:
    """ISOLATED ENGINEERED CONTROL (`is_engineered_rule=True`): explicit relation graph.

    Used ONLY to compare exactness, byte cost, and latency against neural approaches.
    NEVER counted as autonomous reasoning!
    """

    is_engineered_rule = True

    def __init__(self) -> None:
        # edge_id -> (scope, time, subj, rel, obj, polarity, active)
        self.edges: dict[str, dict[str, Any]] = {}
        self.next_id = 1
        # Hardcoded engineered transitivity permission table (CONTROL ONLY!)
        self.transitive_rels = {"高于"}
        self.anti_sym_rels = {"高于"}

    def add_fact(
        self,
        subj: str,
        rel: str,
        obj: str,
        scope: str = "S0",
        time_tag: str = "T0",
        polarity: int = 1,
    ) -> str:
        eid = f"E{self.next_id:04d}"
        self.next_id += 1
        self.edges[eid] = {
            "id": eid,
            "scope": scope,
            "time": time_tag,
            "subj": subj,
            "rel": rel,
            "obj": obj,
            "polarity": polarity,
            "active": True,
        }
        return eid

    def revoke(self, eid: str) -> None:
        if eid in self.edges:
            self.edges[eid]["active"] = False

    def query(
        self,
        subj: str,
        rel: str,
        obj: str,
        scope: str = "S0",
        time_tag: str = "T0",
        max_hops: int = 2,
    ) -> dict[str, Any]:
        active = [
            e
            for e in self.edges.values()
            if e["active"] and e["scope"] == scope and e["time"] == time_tag and e["rel"] == rel
        ]

        support_ev: list[list[str]] = []
        refute_ev: list[list[str]] = []

        # Direct edges
        for e in active:
            if e["subj"] == subj and e["obj"] == obj:
                if e["polarity"] == 1:
                    support_ev.append([e["id"]])
                else:
                    refute_ev.append([e["id"]])
            elif e["subj"] == obj and e["obj"] == subj and e["polarity"] == 1 and rel in self.anti_sym_rels:
                refute_ev.append([e["id"]])

        # Bounded 2-hop transitive search (ENGINEERED RULE ONLY)
        if max_hops >= 2 and rel in self.transitive_rels:
            for e1 in active:
                if e1["polarity"] != 1:
                    continue
                for e2 in active:
                    if e2["polarity"] != 1 or e2["id"] == e1["id"]:
                        continue
                    if e1["subj"] == subj and e1["obj"] == e2["subj"] and e2["obj"] == obj:
                        support_ev.append([e1["id"], e2["id"]])
                    if e1["subj"] == obj and e1["obj"] == e2["subj"] and e2["obj"] == subj:
                        refute_ev.append([e1["id"], e2["id"]])

        if support_ev and refute_ev:
            return {"verdict": "conflict", "evidence": support_ev[0] + refute_ev[0]}
        if support_ev:
            return {"verdict": "support", "evidence": support_ev[0]}
        if refute_ev:
            return {"verdict": "refute", "evidence": refute_ev[0]}
        return {"verdict": "unknown", "evidence": []}

    def byte_footprint(self) -> int:
        import json
        return len(json.dumps(self.edges, ensure_ascii=False).encode("utf-8"))
