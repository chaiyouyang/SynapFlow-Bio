"""Pure English character-level sparse spike codec (BIO-0023: English Only).

Preserves ALL printable ASCII characters (space 32 .. tilde 126), including
spaces, punctuation, digits, and capitalization. Zero pretrained tokenizer,
zero word dictionary, zero semantic embeddings.
"""

from __future__ import annotations

import numpy as np
import torch

SPECIAL_TOKENS: tuple[str, ...] = ("<BOS>", "<EOS>", "<PAD>", "<REFUSE>", "<SEP>", "<UNK>")
PRINTABLE_ASCII: tuple[str, ...] = tuple(chr(c) for c in range(32, 127))
ALL_TOKENS: tuple[str, ...] = SPECIAL_TOKENS + PRINTABLE_ASCII  # V = 101 tokens


class EnglishCharCodec:
    """Deterministic character <-> sparse spike vector codec (8-of-128)."""

    def __init__(self, n_in_dim: int = 128, n_out_dim: int = 128, active_k: int = 8, seed: int = 4041) -> None:
        self.n_in_dim = int(n_in_dim)
        self.n_out_dim = int(n_out_dim)
        self.active_k = int(active_k)
        self.tokens = list(ALL_TOKENS)
        self.vocab_size = len(self.tokens)
        self.tok_to_id = {t: i for i, t in enumerate(self.tokens)}

        self.bos_id = self.tok_to_id["<BOS>"]
        self.eos_id = self.tok_to_id["<EOS>"]
        self.pad_id = self.tok_to_id["<PAD>"]
        self.refuse_id = self.tok_to_id["<REFUSE>"]
        self.sep_id = self.tok_to_id["<SEP>"]
        self.unk_id = self.tok_to_id["<UNK>"]
        self.space_id = self.tok_to_id[" "]

        # Deterministic random sparse input patterns (fixed sensory receptor mapping)
        rng = np.random.default_rng(seed)
        in_table = np.zeros((self.vocab_size, self.n_in_dim), dtype=np.float32)
        for i in range(self.vocab_size):
            idx = rng.choice(self.n_in_dim, size=self.active_k, replace=False)
            in_table[i, idx] = 1.0
        self._in_table_np = in_table

        # Output basis: direct 1-to-1 dedicated channels [0..vocab_size-1] inside P_char_out
        # so Dale-compliant E/I output spikes read cleanly with zero hash collision.
        assert self.n_out_dim >= self.vocab_size, f"n_out_dim {self.n_out_dim} < vocab_size {self.vocab_size}"
        out_table = np.zeros((self.vocab_size, self.n_out_dim), dtype=np.float32)
        for i in range(self.vocab_size):
            out_table[i, i] = 1.0
        self._out_table_np = out_table

        self._in_cache: dict[str, torch.Tensor] = {}
        self._out_cache: dict[str, torch.Tensor] = {}

    def in_table(self, device: torch.device | str) -> torch.Tensor:
        key = str(device)
        if key not in self._in_cache:
            self._in_cache[key] = torch.from_numpy(self._in_table_np).to(device)
        return self._in_cache[key]

    def out_table(self, device: torch.device | str) -> torch.Tensor:
        key = str(device)
        if key not in self._out_cache:
            self._out_cache[key] = torch.from_numpy(self._out_table_np).to(device)
        return self._out_cache[key]

    def encode_ids(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            ids.append(self.tok_to_id.get(ch, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode_ids(self, ids: list[int], stop_at_eos: bool = True) -> str:
        chars: list[str] = []
        for idx in ids:
            if idx < 0 or idx >= self.vocab_size:
                continue
            tok = self.tokens[idx]
            if tok == "<EOS>":
                if stop_at_eos:
                    break
                continue
            if tok in ("<BOS>", "<PAD>", "<SEP>"):
                continue
            if tok == "<REFUSE>":
                chars.append("<REFUSE>")
                if stop_at_eos:
                    break
                continue
            if tok == "<UNK>":
                chars.append("?")
                continue
            chars.append(tok)
        return "".join(chars)

    def encode_char_spike(self, token_id: int, device: torch.device | str) -> torch.Tensor:
        return self.in_table(device)[int(token_id)]

    def decode_output_activity(self, activity: torch.Tensor) -> tuple[int, float, float]:
        """Return (best_token_id, top1_score, margin_top1_minus_top2) from P_char_out."""
        scores = activity[: self.vocab_size]
        top2 = torch.topk(scores, k=2)
        best_id = int(top2.indices[0].item())
        s1 = float(top2.values[0].item())
        s2 = float(top2.values[1].item())
        return best_id, s1, s1 - s2

    def is_boundary_char(self, token_id: int) -> bool:
        """Raw physical whitespace/punctuation boundary channel (allowed per BIO-0023)."""
        if token_id in (self.space_id, self.eos_id, self.sep_id, self.bos_id):
            return True
        if 0 <= token_id < self.vocab_size:
            return self.tokens[token_id] in (".", "?", "!", ",", ";", ":")
        return False
