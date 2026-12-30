"""Pure English character codec with optional fixed ID permutation, population coding, and TTFS tie-breaking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

SPECIAL_TOKENS: tuple[str, ...] = ("<BOS>", "<EOS>", "<PAD>", "<REFUSE>", "<SEP>", "<UNK>")
PRINTABLE_ASCII: tuple[str, ...] = tuple(chr(c) for c in range(32, 127))
BASE_TOKENS: tuple[str, ...] = SPECIAL_TOKENS + PRINTABLE_ASCII  # V = 101


@dataclass(frozen=True)
class SpikeDecodeResult042:
    """Output token decoded strictly from real P_char_out spikes (plus optional first-spike tick)."""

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


class EnglishCharCodec042:
    """Deterministic character <-> 8-of-128 sparse spike codec with consistent ID permutation."""

    def __init__(
        self,
        n_in_dim: int = 128,
        active_k: int = 8,
        seed: int = 4041,
        id_perm_seed: int | None = None,
    ) -> None:
        self.n_in_dim = int(n_in_dim)
        self.active_k = int(active_k)
        self.vocab_size = len(BASE_TOKENS)
        self.id_perm_seed = id_perm_seed

        # Fixed sensory receptor patterns keyed by BASE token index so permuting IDs ONLY moves IDs
        rng_in = np.random.default_rng(seed)
        base_in = np.zeros((self.vocab_size, self.n_in_dim), dtype=np.float32)
        for i in range(self.vocab_size):
            idx = rng_in.choice(self.n_in_dim, size=self.active_k, replace=False)
            base_in[i, idx] = 1.0

        if id_perm_seed is None:
            perm = np.arange(self.vocab_size, dtype=np.int64)
        else:
            perm = np.random.default_rng(id_perm_seed).permutation(self.vocab_size)
            # Ensure <EOS> (base index 1) actually moves away from id 1 for clean P0-1 test
            if int(np.flatnonzero(perm == 1)[0]) <= 5:
                pos_eos = int(np.flatnonzero(perm == 1)[0])
                swap_pos = self.vocab_size - 13
                perm[pos_eos], perm[swap_pos] = perm[swap_pos], perm[pos_eos]

        # perm[new_id] = base_idx
        self.tokens = [BASE_TOKENS[int(b)] for b in perm]
        self.tok_to_id = {t: i for i, t in enumerate(self.tokens)}
        self._in_table_np = base_in[perm]
        self._in_cache: dict[str, torch.Tensor] = {}

        self.bos_id = self.tok_to_id["<BOS>"]
        self.eos_id = self.tok_to_id["<EOS>"]
        self.pad_id = self.tok_to_id["<PAD>"]
        self.refuse_id = self.tok_to_id["<REFUSE>"]
        self.sep_id = self.tok_to_id["<SEP>"]
        self.unk_id = self.tok_to_id["<UNK>"]
        self.space_id = self.tok_to_id[" "]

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
        pop_k: int = 1,
        first_ticks: torch.Tensor | None = None,
        tie_mode: str = "ttfs_tie",
        tie_rng: np.random.Generator | None = None,
    ) -> SpikeDecodeResult042:
        """Decode strictly from real P_char_out discrete spike counts (population-aggregated)."""
        used = self.vocab_size * int(pop_k)
        raw_counts = spike_counts[:used].detach().float().cpu().numpy().reshape(self.vocab_size, int(pop_k))
        tok_counts = raw_counts.sum(axis=1)
        total = float(tok_counts.sum())
        if total <= 0.0:
            return SpikeDecodeResult042(
                token_id=-1,
                top1_count=0.0,
                top2_count=0.0,
                margin=0.0,
                is_zero=True,
                is_tie=False,
                total_spikes=0.0,
                eos_sole_win=False,
                eos_in_tie=False,
                eos_tie_selected=False,
            )

        order = np.argsort(tok_counts)[::-1]
        top1_val = float(tok_counts[order[0]])
        top2_val = float(tok_counts[order[1]])
        tied = np.flatnonzero(tok_counts == top1_val)
        is_tie = bool(len(tied) > 1)
        eos_in_tie = bool(is_tie and (self.eos_id in tied))

        if not is_tie:
            best_id = int(order[0])
        elif tie_mode == "lowest_id":
            best_id = int(tied[0])
        elif tie_mode == "random_tie":
            rng = tie_rng if tie_rng is not None else np.random.default_rng(0)
            best_id = int(rng.choice(tied))
        elif tie_mode == "ttfs_tie" and first_ticks is not None:
            ft_mat = first_ticks[:used].detach().float().cpu().numpy().reshape(self.vocab_size, int(pop_k))
            tok_ft = ft_mat.min(axis=1)
            tied_ft = tok_ft[tied]
            min_ft = float(tied_ft.min())
            sub_tied = tied[tied_ft == min_ft]
            if len(sub_tied) == 1:
                best_id = int(sub_tied[0])
            elif tie_rng is not None:
                best_id = int(tie_rng.choice(sub_tied))
            else:
                # Deterministic unbiased fallback hash? Keep lowest_id explicit if no tie_rng
                best_id = int(sub_tied[0])
        else:
            rng = tie_rng if tie_rng is not None else np.random.default_rng(0)
            best_id = int(rng.choice(tied))

        eos_sole_win = bool((not is_tie) and best_id == self.eos_id)
        eos_tie_selected = bool(eos_in_tie and best_id == self.eos_id)
        return SpikeDecodeResult042(
            token_id=best_id,
            top1_count=top1_val,
            top2_count=top2_val,
            margin=top1_val - top2_val,
            is_zero=False,
            is_tie=is_tie,
            total_spikes=total,
            eos_sole_win=eos_sole_win,
            eos_in_tie=eos_in_tie,
            eos_tie_selected=eos_tie_selected,
        )
