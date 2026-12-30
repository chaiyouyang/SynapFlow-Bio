"""Pure English character codec & position-indexed tie-RNG for Bio 0.4.5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

SPECIAL_TOKENS: tuple[str, ...] = ("<BOS>", "<EOS>", "<PAD>", "<REFUSE>", "<SEP>", "<UNK>")
PRINTABLE_ASCII: tuple[str, ...] = tuple(chr(c) for c in range(32, 127))
BASE_TOKENS: tuple[str, ...] = SPECIAL_TOKENS + PRINTABLE_ASCII  # V = 101


def make_pos_tie_rng(seed: int, sample_idx: int = 0, step_idx: int = 0) -> np.random.Generator:
    """Deterministic position-indexed RNG preventing intact vs ablation stream misalignment (BIO-0039 §3.4)."""
    ss = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(sample_idx) & 0xFFFFFFFF, int(step_idx) & 0xFFFFFFFF, 4501])
    return np.random.default_rng(ss)


@dataclass(frozen=True)
class SpikeDecodeResult045:
    token_id: int
    top1_count: float
    top2_count: float
    margin: float
    is_zero: bool
    is_tie: bool
    total_spikes: float
    eos_sole_win: bool
    eos_in_tie: bool
    eos_tie_selected: bool


class EnglishCharCodec045:
    """Deterministic character <-> 8-of-128 sparse spike codec (zero embeddings, zero tokenizer)."""

    def __init__(self, n_in_dim: int = 128, active_k: int = 8, seed: int = 4041) -> None:
        self.n_in_dim = int(n_in_dim)
        self.active_k = int(active_k)
        self.tokens = list(BASE_TOKENS)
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
        pop_k: int = 8,
        first_ticks: torch.Tensor | None = None,
        tie_rng: np.random.Generator | None = None,
    ) -> SpikeDecodeResult045:
        used = self.vocab_size * int(pop_k)
        tok_counts = spike_counts[:used].detach().float().cpu().numpy().reshape(self.vocab_size, int(pop_k)).sum(axis=1)
        total = float(tok_counts.sum())
        if total <= 0.0:
            return SpikeDecodeResult045(-1, 0.0, 0.0, 0.0, True, False, 0.0, False, False, False)

        order = np.argsort(tok_counts)[::-1]
        top1_val = float(tok_counts[order[0]])
        top2_val = float(tok_counts[order[1]])
        tied = np.flatnonzero(tok_counts == top1_val)
        is_tie = bool(len(tied) > 1)
        eos_in_tie = bool(is_tie and (self.eos_id in tied))

        if not is_tie:
            best_id = int(order[0])
        elif first_ticks is not None:
            ft_mat = first_ticks[:used].detach().float().cpu().numpy().reshape(self.vocab_size, int(pop_k))
            tok_ft = ft_mat.min(axis=1)
            tied_ft = tok_ft[tied]
            sub = tied[tied_ft == float(tied_ft.min())]
            if len(sub) == 1:
                best_id = int(sub[0])
            else:
                rng = tie_rng if tie_rng is not None else np.random.default_rng(0)
                best_id = int(rng.choice(sub))
        else:
            rng = tie_rng if tie_rng is not None else np.random.default_rng(0)
            best_id = int(rng.choice(tied))

        return SpikeDecodeResult045(
            token_id=best_id,
            top1_count=top1_val,
            top2_count=top2_val,
            margin=top1_val - top2_val,
            is_zero=False,
            is_tie=is_tie,
            total_spikes=total,
            eos_sole_win=bool((not is_tie) and best_id == self.eos_id),
            eos_in_tie=eos_in_tie,
            eos_tie_selected=bool(eos_in_tie and best_id == self.eos_id),
        )
