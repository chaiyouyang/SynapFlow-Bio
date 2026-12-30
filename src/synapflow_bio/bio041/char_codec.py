"""Pure English character-level sparse spike codec with spike-only decoding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

SPECIAL_TOKENS: tuple[str, ...] = ("<BOS>", "<EOS>", "<PAD>", "<REFUSE>", "<SEP>", "<UNK>")
PRINTABLE_ASCII: tuple[str, ...] = tuple(chr(c) for c in range(32, 127))
ALL_TOKENS: tuple[str, ...] = SPECIAL_TOKENS + PRINTABLE_ASCII  # V = 101


@dataclass(frozen=True)
class SpikeDecodeResult:
    """Output token decoded strictly from discrete P_char_out spike counts."""

    token_id: int
    top1_count: float
    top2_count: float
    margin: float
    is_zero: bool
    is_tie: bool
    total_spikes: float


class EnglishCharCodec041:
    """Deterministic character <-> 8-of-128 sparse spike codec (zero embeddings, zero tokenizer)."""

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

        rng = np.random.default_rng(seed)
        in_table = np.zeros((self.vocab_size, self.n_in_dim), dtype=np.float32)
        for i in range(self.vocab_size):
            idx = rng.choice(self.n_in_dim, size=self.active_k, replace=False)
            in_table[i, idx] = 1.0
        self._in_table_np = in_table
        self._in_cache: dict[str, torch.Tensor] = {}

        if self.n_out_dim < self.vocab_size:
            raise ValueError(f"n_out_dim {self.n_out_dim} < vocab_size {self.vocab_size}")

    def in_table(self, device: torch.device | str) -> torch.Tensor:
        key = str(device)
        if key not in self._in_cache:
            self._in_cache[key] = torch.from_numpy(self._in_table_np).to(device)
        return self._in_cache[key]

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

    def decode_from_output_spikes(
        self,
        spike_counts: torch.Tensor,
        tie_rng: np.random.Generator | None = None,
    ) -> SpikeDecodeResult:
        """Decode strictly from real P_char_out discrete spike counts (zero bypass)."""
        counts = spike_counts[: self.vocab_size].detach().float().cpu().numpy()
        total = float(counts.sum())
        if total <= 0.0:
            return SpikeDecodeResult(
                token_id=-1,
                top1_count=0.0,
                top2_count=0.0,
                margin=0.0,
                is_zero=True,
                is_tie=False,
                total_spikes=0.0,
            )
        order = np.argsort(counts)[::-1]
        top1_val = float(counts[order[0]])
        top2_val = float(counts[order[1]])
        tied = np.flatnonzero(counts == top1_val)
        is_tie = bool(len(tied) > 1)
        if is_tie and tie_rng is not None:
            best_id = int(tie_rng.choice(tied))
        elif is_tie:
            # Deterministic lowest-id tie break when no RNG supplied
            best_id = int(tied[0])
        else:
            best_id = int(order[0])
        return SpikeDecodeResult(
            token_id=best_id,
            top1_count=top1_val,
            top2_count=top2_val,
            margin=top1_val - top2_val,
            is_zero=False,
            is_tie=is_tie,
            total_spikes=total,
        )
