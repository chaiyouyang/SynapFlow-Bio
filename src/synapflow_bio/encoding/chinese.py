"""Deterministic Chinese sparse spike encoder + output-only LabelRegistry.

STRICT ANTI-CHEATING RULE:
This module NEVER stores any input -> answer mapping. It converts text into
deterministic sparse input channel indices [0..255] via SHA-256 hashing of
character unigrams/bigrams, and maps output neuron IDs [0..31] <-> label names.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any


class ChineseSparseEncoder:
    """Deterministic char unigram/bigram hash -> fixed-k sparse input channels."""

    def __init__(self, n_channels: int = 256, active_k: int = 16, seed: int = 2026) -> None:
        self.n_channels = int(n_channels)
        self.active_k = int(active_k)
        self.seed = int(seed)

    @staticmethod
    def normalize_text(text: str) -> str:
        cleaned = re.sub(r"\s+", "", text.strip())
        # Keep CJK, alphanumeric characters
        return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", cleaned).lower()

    def encode(self, text: str) -> list[int]:
        """Return sorted list of active_k deterministic channel IDs in [0, n_channels)."""
        norm = self.normalize_text(text)
        if not norm:
            return []

        tokens: list[tuple[str, float]] = []
        # Character unigrams
        for ch in norm:
            tokens.append((f"U:{ch}", 1.0))
        # Adjacent bigrams (carry local sequence/phrase identity)
        for i in range(len(norm) - 1):
            tokens.append((f"B:{norm[i:i+2]}", 1.5))

        votes = [0.0] * self.n_channels
        for tok, weight in tokens:
            # 16 independent hash slots per token for sparse distributed representation
            digest = hashlib.sha256(f"{self.seed}:{tok}".encode("utf-8")).digest()
            for j in range(0, 16, 2):
                idx = int.from_bytes(digest[j : j + 2], "big") % self.n_channels
                sign = 1.0 if (digest[(j + 16) % len(digest)] & 1) == 0 else -0.35
                votes[idx] += weight * sign

        # Select top active_k positive-biased channels (deterministic tie-break by channel ID)
        ranked = sorted(range(self.n_channels), key=lambda c: (-votes[c], c))
        return sorted(ranked[: self.active_k])


class LabelRegistry:
    """Output-only registry mapping label strings <-> output neuron IDs [0..n_out-1]."""

    def __init__(self, n_out: int = 32) -> None:
        self.n_out = int(n_out)
        self.label_to_id: dict[str, int] = {}
        self.id_to_label: dict[int, str] = {}

    def get_or_register(self, label: str) -> int:
        clean = label.strip()
        if not clean:
            raise ValueError("Label cannot be empty")
        if clean in self.label_to_id:
            return self.label_to_id[clean]
        if len(self.label_to_id) >= self.n_out:
            raise RuntimeError(f"Output label capacity ({self.n_out}) exhausted")
        out_id = len(self.label_to_id)
        self.label_to_id[clean] = out_id
        self.id_to_label[out_id] = clean
        return out_id

    def get_label(self, out_id: int | None) -> str | None:
        if out_id is None:
            return None
        return self.id_to_label.get(out_id)

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "n_out": self.n_out,
            "labels": [self.id_to_label[i] for i in range(len(self.id_to_label))],
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        self.n_out = int(data["n_out"])
        self.label_to_id = {}
        self.id_to_label = {}
        for i, lbl in enumerate(data.get("labels", [])):
            self.label_to_id[str(lbl)] = i
            self.id_to_label[i] = str(lbl)
