"""GPU multi-timescale E/I sequence SNN for self-supervised Chinese learning.

Key scientific properties:
  - ZERO Transformer, ZERO global backprop (torch.no_grad() everywhere).
  - Shared sparse E/I recurrent reservoir with 3 activity trace timescales H=[1,4,16]:
      x_{i,k} <- 2^(-1/H_k) * x_{i,k} + s_i
  - Dale's law strictly preserved in readout:
      pred = W_exc @ concat(x_fast, x_med, x_slow) - W_inh @ concat(x_fast, x_med, x_slow)
    where W_exc >= 0 (excitatory E->LangOut) and W_inh >= 0 (E->LangInh->LangOut pathway).
    NEVER flips excitatory weights negative!
  - Strict anti-leakage step order per char:
      feed c_t -> propagate T_char ticks -> update traces -> SEAL prediction ->
      score against true c_{t+1} -> local candidate error update (e_j = target_j - pred_j).
  - Exposes prediction-error surprisal curve ||e(t)|| for unsupervised boundary discovery
    and slow-trace signatures for emergent concept clustering.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from synapflow_bio.language.char_codec import DynamicSparseCharCodec


class MultiTimescaleSequenceSNN:
    """Multi-timescale sparse E/I recurrent SNN with Dale-compliant local readout plasticity."""

    def __init__(
        self,
        n_in: int = 256,
        n_e: int = 512,
        n_i: int = 128,
        out_degree: int = 16,
        ticks_per_char: int = 4,
        beta: float = 0.80,
        half_lives: tuple[float, float, float] = (1.0, 4.0, 16.0),
        enable_recurrence: bool = True,
        enable_slow_trace: bool = True,
        enable_med_trace: bool = True,
        lr_local: float = 0.04,
        k_budget_per_char: int = 128,
        delay_max: int = 1,
        seed: int = 100,
        device: str = "cuda:0",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.n_in = int(n_in)
        self.n_e = int(n_e)
        self.n_i = int(n_i)
        self.n_rec = self.n_e + self.n_i
        self.out_degree = int(out_degree)
        self.ticks_per_char = int(ticks_per_char)
        self.beta = float(beta)
        self.half_lives = tuple(float(h) for h in half_lives)
        self.enable_recurrence = bool(enable_recurrence)
        self.enable_slow_trace = bool(enable_slow_trace)
        self.enable_med_trace = bool(enable_med_trace)
        self.lr_local = float(lr_local)
        self.k_budget_per_char = int(k_budget_per_char)
        self.delay_max = max(1, int(delay_max))
        self.seed = int(seed)

        self.codec = DynamicSparseCharCodec(n_channels=n_in, active_k=16, seed=seed + 777)
        self.rng = np.random.default_rng(seed)

        # Trace decay multipliers: 2^(-1/H_k)
        self.decays = [2.0 ** (-1.0 / h) for h in self.half_lives]

        # Fixed sparse random In -> E projection (gain calibrated for ~10-20% active E sparsity)
        w_in_e = np.zeros((self.n_e, self.n_in), dtype=np.float32)
        for ch in range(self.n_in):
            tgt = self.rng.choice(self.n_e, size=min(24, self.n_e), replace=False)
            w_in_e[tgt, ch] = 0.45
        self.w_in_e = torch.from_numpy(w_in_e).to(self.device)

        # Fixed sparse E <-> I recurrent matrices (separate excitatory & inhibitory signs)
        w_ee = np.zeros((self.n_e, self.n_e), dtype=np.float32)
        w_ei = np.zeros((self.n_i, self.n_e), dtype=np.float32)
        w_ie = np.zeros((self.n_e, self.n_i), dtype=np.float32)
        w_ii = np.zeros((self.n_i, self.n_i), dtype=np.float32)
        if self.enable_recurrence:
            e_to_e = max(1, int(out_degree * 0.75))
            e_to_i = max(1, out_degree - e_to_e)
            i_to_e = max(1, int(out_degree * 0.75))
            i_to_i = max(1, out_degree - i_to_e)
            for s in range(self.n_e):
                cand = [j for j in range(self.n_e) if j != s]
                for t in self.rng.choice(cand, size=min(e_to_e, len(cand)), replace=False):
                    w_ee[t, s] = 0.22
                for t in self.rng.choice(self.n_i, size=min(e_to_i, self.n_i), replace=False):
                    w_ei[t, s] = 0.35
            for s in range(self.n_i):
                for t in self.rng.choice(self.n_e, size=min(i_to_e, self.n_e), replace=False):
                    w_ie[t, s] = -0.32
                cand_i = [j for j in range(self.n_i) if j != s]
                for t in self.rng.choice(cand_i, size=min(i_to_i, len(cand_i)), replace=False):
                    w_ii[t, s] = -0.18
        self.w_ee = torch.from_numpy(w_ee).to(self.device)
        self.w_ei = torch.from_numpy(w_ei).to(self.device)
        self.w_ie = torch.from_numpy(w_ie).to(self.device)
        self.w_ii = torch.from_numpy(w_ii).to(self.device)

        # Thresholds
        self.theta_e = torch.full((self.n_e,), 1.0, dtype=torch.float32, device=self.device)
        self.theta_i = torch.full((self.n_i,), 0.90, dtype=torch.float32, device=self.device)

        # Readout feature dimension = 3 * n_e (fast, medium, slow)
        self.feat_dim = 3 * self.n_e
        # Dale-compliant split: W_exc >= 0 (excitatory), W_inh >= 0 (via inhibitory interneurons)
        self.w_exc = torch.zeros((self.n_in, self.feat_dim), dtype=torch.float32, device=self.device)
        self.w_inh = torch.zeros((self.n_in, self.feat_dim), dtype=torch.float32, device=self.device)
        self.w_max = 1.5

        # Local candidate connectivity mask (each output bit only updates reachable subset; here 50% local mask)
        mask_np = (self.rng.random((self.n_in, self.feat_dim)) < 0.5).astype(np.float32)
        self.local_mask = torch.from_numpy(mask_np).to(self.device)

        # Mutable working memory (cleared at <EOS> / between independent samples)
        self.v_e = torch.zeros(self.n_e, dtype=torch.float32, device=self.device)
        self.v_i = torch.zeros(self.n_i, dtype=torch.float32, device=self.device)
        self.ref_e = torch.full((self.n_e,), -1, dtype=torch.int64, device=self.device)
        self.ref_i = torch.full((self.n_i,), -1, dtype=torch.int64, device=self.device)
        self.x_fast = torch.zeros(self.n_e, dtype=torch.float32, device=self.device)
        self.x_med = torch.zeros(self.n_e, dtype=torch.float32, device=self.device)
        self.x_slow = torch.zeros(self.n_e, dtype=torch.float32, device=self.device)
        self.tick_cursor = 0
        self.total_chars_seen = 0
        self.total_deliveries = 0

        # Cached codebook on GPU
        self._cb_labels: list[str] = []
        self._cb_tensor: torch.Tensor | None = None
        self._cb_dirty = True

    @torch.no_grad()
    def reset_state(self) -> None:
        """Clear all short-term working state (called at <EOS> and before every test trial)."""
        self.v_e.zero_()
        self.v_i.zero_()
        self.ref_e.fill_(-1)
        self.ref_i.fill_(-1)
        self.x_fast.zero_()
        self.x_med.zero_()
        self.x_slow.zero_()
        self.tick_cursor = 0

    @torch.no_grad()
    def _refresh_codebook(self) -> None:
        if self._cb_dirty or self._cb_tensor is None:
            self._cb_labels, self._cb_tensor = self.codec.build_codebook_tensor(device=self.device)
            self._cb_dirty = False

    @torch.no_grad()
    def _trace_vector(self) -> torch.Tensor:
        """Concatenate normalized 3-timescale traces [fast, med, slow]."""
        xf = self.x_fast / (torch.linalg.norm(self.x_fast) + 1e-6)
        xm = (self.x_med / (torch.linalg.norm(self.x_med) + 1e-6)) if self.enable_med_trace else torch.zeros_like(xf)
        xs = (self.x_slow / (torch.linalg.norm(self.x_slow) + 1e-6)) if self.enable_slow_trace else torch.zeros_like(xf)
        return torch.cat([xf, xm, xs], dim=0)

    @torch.no_grad()
    def step_char_propagate(self, ch: str, allow_register: bool = True) -> dict[str, Any]:
        """Inject one char and run ticks_per_char LIF propagation + 3-timescale trace update."""
        prev_vocab = len(self.codec.char_order)
        channels = self.codec.encode_char(ch, allow_register=allow_register)
        if len(self.codec.char_order) != prev_vocab:
            self._cb_dirty = True

        x_in = torch.zeros(self.n_in, dtype=torch.float32, device=self.device)
        if channels:
            idx = torch.tensor(channels, dtype=torch.int64, device=self.device)
            x_in[idx] = 1.0
        in_drive = torch.mv(self.w_in_e, x_in)

        e_sum = torch.zeros(self.n_e, dtype=torch.float32, device=self.device)
        i_total = 0
        s_e_prev = torch.zeros(self.n_e, dtype=torch.float32, device=self.device)
        s_i_prev = torch.zeros(self.n_i, dtype=torch.float32, device=self.device)

        for local_t in range(self.ticks_per_char):
            t = self.tick_cursor + local_t
            ext = in_drive if local_t == 0 else 0.0
            rec_e = torch.mv(self.w_ee, s_e_prev) + torch.mv(self.w_ie, s_i_prev)
            rec_i = torch.mv(self.w_ei, s_e_prev) + torch.mv(self.w_ii, s_i_prev)

            upd_e = t > self.ref_e
            upd_i = t > self.ref_i
            self.v_e = torch.where(upd_e, self.v_e * self.beta + ext + rec_e, torch.zeros_like(self.v_e))
            self.v_i = torch.where(upd_i, self.v_i * self.beta + rec_i, torch.zeros_like(self.v_i))

            sp_e = upd_e & (self.v_e >= self.theta_e)
            sp_i = upd_i & (self.v_i >= self.theta_i)

            self.v_e = torch.where(sp_e, torch.zeros_like(self.v_e), self.v_e)
            self.v_i = torch.where(sp_i, torch.zeros_like(self.v_i), self.v_i)
            self.ref_e = torch.where(sp_e, torch.full_like(self.ref_e, t + 1), self.ref_e)
            self.ref_i = torch.where(sp_i, torch.full_like(self.ref_i, t + 1), self.ref_i)

            s_e_prev = sp_e.to(torch.float32)
            s_i_prev = sp_i.to(torch.float32)
            e_sum.add_(s_e_prev)
            i_total += int(sp_i.sum().item())

        self.tick_cursor += self.ticks_per_char
        self.total_chars_seen += 1
        e_spikes = int(e_sum.sum().item())
        self.total_deliveries += e_spikes * self.out_degree + len(channels) * 24

        # Multi-timescale trace update: x_{i,k} <- 2^(-1/H_k) * x_{i,k} + s_i
        self.x_fast = self.x_fast * self.decays[0] + e_sum
        self.x_med = self.x_med * self.decays[1] + e_sum
        self.x_slow = self.x_slow * self.decays[2] + e_sum

        return {
            "char": ch,
            "e_spikes": e_spikes,
            "i_spikes": i_total,
            "active_e_ratio": round(float((e_sum > 0).float().mean().item()), 4),
        }

    @torch.no_grad()
    def seal_prediction(
        self,
        min_score: float = 0.20,
        min_margin: float = 0.01,
        exclude_tokens: set[str] | None = None,
    ) -> dict[str, Any]:
        """Seal next-char prediction BEFORE ground-truth char is revealed."""
        self._refresh_codebook()
        feat = self._trace_vector()
        pred_vec = torch.mv(self.w_exc, feat) - torch.mv(self.w_inh, feat)
        pred_char, score, margin, refused = self.codec.decode_vector(
            pred_vec,
            self._cb_labels,
            self._cb_tensor,
            min_score=min_score,
            min_margin=min_margin,
            exclude_tokens=exclude_tokens,
        )
        return {
            "pred_char": pred_char,
            "score": score,
            "margin": margin,
            "refused": refused,
            "pred_vec": pred_vec,
            "feat": feat,
        }

    @torch.no_grad()
    def apply_local_feedback(
        self,
        target_char: str,
        sealed: dict[str, Any],
        allow_register: bool = True,
    ) -> float:
        """Apply Dale-compliant local error update e_j = target_j - pred_j.

        Positive errors reinforce W_exc (excitatory).
        Negative errors reinforce W_inh (inhibitory interneuron pathway).
        Returns L2 surprisal magnitude ||e|| for unsupervised word-boundary discovery.
        """
        target_channels = self.codec.encode_char(target_char, allow_register=allow_register)
        self._cb_dirty = True

        target_vec = torch.zeros(self.n_in, dtype=torch.float32, device=self.device)
        if target_channels:
            idx = torch.tensor(target_channels, dtype=torch.int64, device=self.device)
            target_vec[idx] = 1.0

        pred_vec: torch.Tensor = sealed["pred_vec"]
        feat: torch.Tensor = sealed["feat"]
        err = target_vec - pred_vec
        surprisal = float(torch.linalg.norm(err).item())

        # Local eligibility update strictly masked by local_mask and split by sign (Dale's law!)
        active_f = feat > 1e-6
        if bool(active_f.any().item()):
            # Limit per-char active updates by selecting strongest feature indices within budget
            f_masked = torch.where(active_f, feat, torch.zeros_like(feat))
            if int(active_f.sum().item()) > self.k_budget_per_char:
                top_vals, top_idx = torch.topk(f_masked, k=self.k_budget_per_char)
                f_step = torch.zeros_like(feat)
                f_step[top_idx] = top_vals
            else:
                f_step = f_masked

            pos_err = torch.clamp(err, min=0.0)
            neg_err = torch.clamp(-err, min=0.0)

            delta_exc = self.lr_local * torch.outer(pos_err, f_step) * self.local_mask
            delta_inh = self.lr_local * torch.outer(neg_err, f_step) * self.local_mask
            self.w_exc = torch.clamp(self.w_exc + delta_exc, 0.0, self.w_max)
            self.w_inh = torch.clamp(self.w_inh + delta_inh, 0.0, self.w_max)

        return surprisal

    @torch.no_grad()
    def learn_sentence(self, text: str, allow_register: bool = True) -> dict[str, Any]:
        """Self-supervised next-char learning on one sentence with strict seal-before-reveal."""
        self.reset_state()
        tokens = self.codec.encode_text_tokens(text, add_bos_eos=True, allow_register=allow_register)
        self._cb_dirty = True

        surprisals: list[float] = []
        correct = 0
        total = 0
        refused = 0
        per_char_records: list[dict[str, Any]] = []

        for idx in range(len(tokens) - 1):
            cur_ch = tokens[idx]
            nxt_ch = tokens[idx + 1]
            dyn = self.step_char_propagate(cur_ch, allow_register=allow_register)
            # 1) Seal prediction BEFORE seeing nxt_ch
            sealed = self.seal_prediction(min_score=0.15, min_margin=0.005)
            is_ok = (not sealed["refused"]) and (sealed["pred_char"] == nxt_ch)
            if sealed["refused"]:
                refused += 1
            if is_ok:
                correct += 1
            total += 1
            # 2) Reveal nxt_ch and apply local feedback
            surp = self.apply_local_feedback(nxt_ch, sealed, allow_register=allow_register)
            surprisals.append(surp)
            per_char_records.append(
                {
                    "pos": idx,
                    "input_char": cur_ch,
                    "target_char": nxt_ch,
                    "pred_char": sealed["pred_char"],
                    "correct": is_ok,
                    "refused": sealed["refused"],
                    "score": round(sealed["score"], 4),
                    "surprisal": round(surp, 4),
                    "e_spikes": dyn["e_spikes"],
                    "i_spikes": dyn["i_spikes"],
                }
            )

        self.reset_state()
        return {
            "text": text,
            "steps": total,
            "correct": correct,
            "accuracy": round(correct / max(1, total), 4),
            "refused": refused,
            "mean_surprisal": round(float(np.mean(surprisals)) if surprisals else 0.0, 4),
            "surprisals": [round(s, 4) for s in surprisals],
            "records": per_char_records,
        }

    @torch.no_grad()
    def eval_sentence(
        self,
        text: str,
        min_score: float = 0.15,
        min_margin: float = 0.005,
        record_slow_traces: bool = False,
    ) -> dict[str, Any]:
        """Closed-book evaluation on one sentence (vocab frozen, zero weight updates)."""
        self.reset_state()
        old_frozen = self.codec.frozen
        self.codec.frozen = True
        try:
            tokens = self.codec.encode_text_tokens(text, add_bos_eos=True, allow_register=False)
            correct = 0
            total = 0
            refused = 0
            surprisals: list[float] = []
            slow_states: list[np.ndarray] = []
            records: list[dict[str, Any]] = []

            for idx in range(len(tokens) - 1):
                cur_ch = tokens[idx]
                nxt_ch = tokens[idx + 1]
                self.step_char_propagate(cur_ch, allow_register=False)
                sealed = self.seal_prediction(min_score=min_score, min_margin=min_margin)
                is_ok = (not sealed["refused"]) and (sealed["pred_char"] == nxt_ch)
                if sealed["refused"]:
                    refused += 1
                if is_ok:
                    correct += 1
                total += 1
                # Compute surprisal WITHOUT modifying weights
                t_ch = self.codec.encode_char(nxt_ch, allow_register=False)
                t_vec = torch.zeros(self.n_in, dtype=torch.float32, device=self.device)
                if t_ch:
                    t_vec[torch.tensor(t_ch, dtype=torch.int64, device=self.device)] = 1.0
                surp = float(torch.linalg.norm(t_vec - sealed["pred_vec"]).item())
                surprisals.append(surp)
                if record_slow_traces:
                    slow_states.append(self.x_slow.detach().cpu().numpy().copy())
                records.append(
                    {
                        "pos": idx,
                        "input_char": cur_ch,
                        "target_char": nxt_ch,
                        "pred_char": sealed["pred_char"],
                        "correct": is_ok,
                        "refused": sealed["refused"],
                        "score": round(sealed["score"], 4),
                        "surprisal": round(surp, 4),
                    }
                )
        finally:
            self.codec.frozen = old_frozen
            self.reset_state()

        res: dict[str, Any] = {
            "steps": total,
            "correct": correct,
            "accuracy": round(correct / max(1, total), 4),
            "refused": refused,
            "surprisals": surprisals,
            "records": records,
        }
        if record_slow_traces:
            res["slow_states"] = slow_states
        return res

    @torch.no_grad()
    def extract_prefix_slow_state(self, prefix: str) -> np.ndarray:
        """Run prefix with frozen vocab and return normalized slow-trace state vector."""
        self.reset_state()
        old_frozen = self.codec.frozen
        self.codec.frozen = True
        try:
            for ch in ["<BOS>"] + list(prefix):
                self.step_char_propagate(ch, allow_register=False)
            vec = self.x_slow.detach().cpu().numpy().copy()
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-8 else vec
        finally:
            self.codec.frozen = old_frozen
            self.reset_state()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_len: int = 32,
        min_score: float = 0.12,
        min_margin: float = 0.002,
    ) -> dict[str, Any]:
        """Autoregressive continuation (learning paused, repetition-loop suppressed)."""
        self.reset_state()
        old_frozen = self.codec.frozen
        self.codec.frozen = True
        generated: list[str] = []
        stop_reason = "max_len"
        seen_bigrams: set[tuple[str, str]] = set()
        exclude = {"<BOS>", "<SPK>", "<UNK>", "<REFUSE>"}

        try:
            tokens = ["<BOS>"] + list(prompt)
            for ch in tokens:
                self.step_char_propagate(ch, allow_register=False)

            last_ch = tokens[-1]
            for _ in range(max_len):
                sealed = self.seal_prediction(
                    min_score=min_score,
                    min_margin=min_margin,
                    exclude_tokens=exclude,
                )
                if sealed["refused"] or sealed["pred_char"] is None:
                    stop_reason = "low_confidence"
                    break
                nxt = sealed["pred_char"]
                if nxt == "<EOS>":
                    stop_reason = "eos"
                    break
                if (last_ch, nxt) in seen_bigrams:
                    stop_reason = "repetition_suppressed"
                    break
                if len(generated) >= 2 and generated[-1] == nxt and generated[-2] == nxt:
                    stop_reason = "repetition_suppressed"
                    break
                seen_bigrams.add((last_ch, nxt))
                generated.append(nxt)
                self.step_char_propagate(nxt, allow_register=False)
                last_ch = nxt
        finally:
            self.codec.frozen = old_frozen
            self.reset_state()

        return {
            "prompt": prompt,
            "generated": "".join(generated),
            "full_text": prompt + "".join(generated),
            "steps": len(generated),
            "stop_reason": stop_reason,
        }

    def weight_fingerprint(self) -> str:
        """SHA-256 checksum of Dale-split readout weights."""
        h = hashlib.sha256()
        h.update(self.w_exc.detach().cpu().numpy().tobytes())
        h.update(self.w_inh.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def save_checkpoint(self, path: str | Path) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        torch.save(
            {
                "config": {
                    "n_in": self.n_in,
                    "n_e": self.n_e,
                    "n_i": self.n_i,
                    "out_degree": self.out_degree,
                    "ticks_per_char": self.ticks_per_char,
                    "beta": self.beta,
                    "half_lives": self.half_lives,
                    "enable_recurrence": self.enable_recurrence,
                    "enable_slow_trace": self.enable_slow_trace,
                    "enable_med_trace": self.enable_med_trace,
                    "lr_local": self.lr_local,
                    "k_budget_per_char": self.k_budget_per_char,
                    "seed": self.seed,
                },
                "codec": self.codec.to_state_dict(),
                "w_in_e": self.w_in_e.cpu(),
                "w_ee": self.w_ee.cpu(),
                "w_ei": self.w_ei.cpu(),
                "w_ie": self.w_ie.cpu(),
                "w_ii": self.w_ii.cpu(),
                "local_mask": self.local_mask.cpu(),
                "w_exc": self.w_exc.cpu(),
                "w_inh": self.w_inh.cpu(),
                "total_chars_seen": self.total_chars_seen,
                "total_deliveries": self.total_deliveries,
            },
            tmp,
        )
        os.replace(tmp, p)
        return p.stat().st_size
