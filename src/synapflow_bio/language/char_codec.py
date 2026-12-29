"""Dynamic collision-checked sparse character codec (16-of-256) for Bio 0.2.

Stores ONLY single-character <-> sparse binary channel mapping.
Special markers: <BOS>, <EOS>, <SPK>, <UNK>, <REFUSE>.
During closed-book tests, vocabulary is strictly frozen (unknown chars map to <UNK>).
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np
import torch

SPECIAL_TOKENS = ("<BOS>", "<EOS>", "<SPK>", "<UNK>", "<REFUSE>")


class DynamicSparseCharCodec:
    """Extensible deterministic sparse 16-of-256 character encoder/decoder."""

    def __init__(
        self,
        n_channels: int = 256,
        active_k: int = 16,
        seed: int = 202602,
    ) -> None:
        self.n_channels = int(n_channels)
        self.active_k = int(active_k)
        self.seed = int(seed)
        self.char_to_channels: dict[str, tuple[int, ...]] = {}
        self.char_order: list[str] = []
        self._code_set: set[tuple[int, ...]] = set()
        self.collisions_resolved: int = 0
        self.frozen: bool = False
        self.unknown_count: int = 0
        self.decode_calls: int = 0
        self.decode_seconds: float = 0.0

        # Pre-register special tokens
        for tok in SPECIAL_TOKENS:
            self.register_char(tok)

    def _hash_code(self, token: str, salt: int = 0) -> tuple[int, ...]:
        digest = hashlib.sha256(f"{self.seed}:{salt}:{token}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        bits = sorted(int(x) for x in rng.choice(self.n_channels, size=self.active_k, replace=False))
        return tuple(bits)

    def register_char(self, ch: str) -> tuple[int, ...]:
        if ch in self.char_to_channels:
            return self.char_to_channels[ch]
        if self.frozen:
            return self.char_to_channels["<UNK>"]

        salt = 0
        while True:
            code = self._hash_code(ch, salt=salt)
            if code not in self._code_set:
                break
            salt += 1
            self.collisions_resolved += 1

        self.char_to_channels[ch] = code
        self._code_set.add(code)
        self.char_order.append(ch)
        return code

    def encode_char(self, ch: str, allow_register: bool = True) -> tuple[int, ...]:
        if ch in self.char_to_channels:
            return self.char_to_channels[ch]
        if allow_register and not self.frozen:
            return self.register_char(ch)
        self.unknown_count += 1
        return self.char_to_channels["<UNK>"]

    def encode_text_tokens(self, text: str, add_bos_eos: bool = True, allow_register: bool = True) -> list[str]:
        tokens = list(text)
        if allow_register and not self.frozen:
            for ch in tokens:
                self.register_char(ch)
        if add_bos_eos:
            return ["<BOS>"] + tokens + ["<EOS>"]
        return tokens

    def build_codebook_tensor(self, device: torch.device | str = "cuda:0") -> tuple[list[str], torch.Tensor]:
        """Build unit-normalized matrix [V, n_channels] for vectorized cosine decoding."""
        labels = list(self.char_order)
        mat = np.zeros((len(labels), self.n_channels), dtype=np.float32)
        inv_norm = 1.0 / np.sqrt(float(self.active_k))
        for i, ch in enumerate(labels):
            for c in self.char_to_channels[ch]:
                mat[i, c] = inv_norm
        return labels, torch.from_numpy(mat).to(device)

    def decode_vector(
        self,
        activity: torch.Tensor,
        labels: list[str],
        codebook: torch.Tensor,
        min_score: float = 0.20,
        min_margin: float = 0.02,
        exclude_tokens: set[str] | None = None,
    ) -> tuple[str | None, float, float, bool]:
        """Match predicted 256-bit vector against registered char codes."""
        t0 = time.perf_counter()
        norm = float(torch.linalg.norm(activity).item())
        if norm < 1e-8 or not labels:
            self.decode_calls += 1
            self.decode_seconds += time.perf_counter() - t0
            return None, 0.0, 0.0, True

        scores = torch.mv(codebook, activity / norm)
        if exclude_tokens:
            for idx, ch in enumerate(labels):
                if ch in exclude_tokens:
                    scores[idx] = -1e9

        k = min(2, scores.numel())
        topv, topi = torch.topk(scores, k=k)
        s1 = float(topv[0].item())
        s2 = float(topv[1].item()) if k > 1 else 0.0
        margin = s1 - s2
        self.decode_calls += 1
        self.decode_seconds += time.perf_counter() - t0

        if s1 < min_score or margin < min_margin:
            return None, s1, margin, True
        return labels[int(topi[0].item())], s1, margin, False

    def overlap_stats(self) -> dict[str, Any]:
        """Compute pairwise overlap stats across registered character codes."""
        n = len(self.char_order)
        if n < 2:
            return {"vocab_size": n, "mean_overlap": 0.0, "max_overlap": 0}
        sets = [set(self.char_to_channels[c]) for c in self.char_order]
        sample_n = min(n, 150)
        overlaps = []
        for i in range(sample_n):
            for j in range(i + 1, sample_n):
                overlaps.append(len(sets[i] & sets[j]))
        return {
            "vocab_size": n,
            "collisions_resolved": self.collisions_resolved,
            "mean_overlap": round(float(np.mean(overlaps)), 3) if overlaps else 0.0,
            "max_overlap": int(np.max(overlaps)) if overlaps else 0,
            "unknown_count": self.unknown_count,
            "codec_version": self.version_hash(),
        }

    def version_hash(self) -> str:
        raw = json.dumps(
            {
                "n_channels": self.n_channels,
                "active_k": self.active_k,
                "seed": self.seed,
                "chars": self.char_order,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "n_channels": self.n_channels,
            "active_k": self.active_k,
            "seed": self.seed,
            "char_order": list(self.char_order),
            "collisions_resolved": self.collisions_resolved,
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> DynamicSparseCharCodec:
        codec = cls(
            n_channels=data["n_channels"],
            active_k=data["active_k"],
            seed=data["seed"],
        )
        for ch in data["char_order"]:
            codec.register_char(ch)
        return codec
