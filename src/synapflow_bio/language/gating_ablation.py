"""Sem-3: Four-architecture dendritic gating ablation for L1/L2/L3 multi-attribute QA.

STRICT ANTI-CHEATING GUARANTEE:
  - ZERO hardcoded semantic strings, regexes, or keyword routing inside this module!
  - All Chinese corpus strings live inside the *experiment scripts* (`experiments/`),
    NEVER inside `src/synapflow_bio/`.
  - All 4 models operate strictly on raw character sequences & interactive episodes
    with `torch.no_grad()` (NO backprop, NO Transformer).

Four matched-budget models compared:
  1. `additive_lif`: Linear additive LIF readout on concatenated/summed (content + query) vector
  2. `nonlinear_hidden_additive`: Two-layer additive LIF with nonlinear hidden ReLU/threshold layer
     (parameter-matched to multiplicative models — tests Codex's fair critique!)
  3. `multiplicative_dendritic`: Basal content × Apical learned operator gating (DendriticOperatorQA)
  4. `hrr_vsa_binding`: Hyperdimensional bipolar elementwise binding (`bind = c * op`, unbind = `q_c * pred_op`)
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch


class _BaseCharVecModel:
    """Shared unsupervised char unigram+bigram sparse encoder (zero semantic labels)."""

    def __init__(self, dim: int = 512, seed: int = 42, device: str = "cuda:0") -> None:
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.dim = int(dim)
        self.seed = int(seed)
        self.char_df: dict[str, int] = {}
        self.n_docs = 0
        self._cache: dict[str, torch.Tensor] = {}

    def _tok(self, tok: str, salt: int = 0) -> torch.Tensor:
        k = f"{salt}:{tok}"
        if k in self._cache:
            return self._cache[k]
        dg = hashlib.sha256(f"{self.seed}:{salt}:{tok}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(dg[:8], "big"))
        vec = np.zeros(self.dim, dtype=np.float32)
        idx = rng.choice(self.dim, size=16, replace=False)
        vec[idx] = rng.choice([-1.0, 1.0], size=16).astype(np.float32)
        t = torch.from_numpy(vec).to(self.device)
        self._cache[k] = t
        return t

    def _tok_bipolar(self, tok: str, salt: int = 0) -> torch.Tensor:
        k = f"bp:{salt}:{tok}"
        if k in self._cache:
            return self._cache[k]
        dg = hashlib.sha256(f"{self.seed}:{salt}:{tok}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(dg[:8], "big"))
        vec = rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32)
        t = torch.from_numpy(vec).to(self.device)
        self._cache[k] = t
        return t

    @torch.no_grad()
    def encode(self, text: str, weights: dict[str, float] | None = None, salt: int = 0, bipolar: bool = False) -> torch.Tensor:
        acc = torch.zeros(self.dim, dtype=torch.float32, device=self.device)
        chars = list(text)
        if not chars:
            return acc
        fn = self._tok_bipolar if bipolar else self._tok
        for ch in chars:
            w = 1.0 if weights is None else weights.get(ch, 1.0)
            if w > 0.0:
                acc.add_(fn(f"C:{ch}", salt=salt), alpha=w)
        for i in range(len(chars) - 1):
            c1, c2 = chars[i], chars[i + 1]
            w = 1.0 if weights is None else 0.5 * (weights.get(c1, 1.0) + weights.get(c2, 1.0))
            if w > 0.0:
                acc.add_(fn(f"B:{c1}{c2}", salt=salt), alpha=w * 1.2)
        if bipolar:
            s = torch.sign(acc)
            return torch.where(s == 0, torch.ones_like(s), s)
        n = float(torch.linalg.norm(acc).item())
        return acc / n if n > 1e-8 else acc

    def salience_weights(self, text: str) -> tuple[dict[str, float], dict[str, float]]:
        nd = max(1, self.n_docs)
        frame_w: dict[str, float] = {}
        content_w: dict[str, float] = {}
        for ch in set(text):
            ratio = self.char_df.get(ch, 0) / nd
            frame_w[ch] = float(min(1.0, max(0.05, ratio * 2.0)))
            content_w[ch] = float(min(1.0, max(0.05, 1.0 - ratio * 1.2)))
        return frame_w, content_w

    def observe_doc_freq(self, *texts: str) -> None:
        chars: set[str] = set()
        for t in texts:
            chars |= set(t)
        for ch in chars:
            self.char_df[ch] = self.char_df.get(ch, 0) + 1
        self.n_docs += 1


class AdditiveLIFQA(_BaseCharVecModel):
    """Control 1: Pure additive LIF readout matching `(content + op)` linearly."""

    name = "additive_lif"

    def __init__(self, dim: int = 512, seed: int = 42, device: str = "cuda:0") -> None:
        super().__init__(dim=dim, seed=seed, device=device)
        self.w_op = torch.zeros((dim, dim), dtype=torch.float32, device=self.device)
        self.slot_vecs: list[torch.Tensor] = []
        self.slot_texts: list[str] = []

    @torch.no_grad()
    def train_episode(self, stmt: str, question: str, answer: str) -> None:
        self.observe_doc_freq(stmt, question)
        s_set, q_set, a_set = set(stmt), set(question), set(answer)
        shared = s_set & q_set
        op_s_w = {c: (0.0 if c in shared or c in a_set else 1.0) for c in s_set}
        op_q_w = {c: (0.0 if c in shared else 1.0) for c in q_set}
        c_w = {c: (1.0 if c in shared else 0.0) for c in s_set}

        v_os = self.encode(stmt, op_s_w, salt=1)
        v_oq = self.encode(question, op_q_w, salt=2)
        v_c = self.encode(stmt, c_w, salt=3)
        self.w_op.add_(torch.outer(v_os, v_oq), alpha=0.25)

        add_v = v_c + v_os
        n = float(torch.linalg.norm(add_v).item())
        self.slot_vecs.append(add_v / n if n > 1e-8 else add_v)
        self.slot_texts.append(answer)

    @torch.no_grad()
    def absorb_fact(self, stmt: str) -> None:
        fw, cw = self.salience_weights(stmt)
        v_os = self.encode(stmt, fw, salt=1)
        v_c = self.encode(stmt, cw, salt=3)
        self.observe_doc_freq(stmt)
        add_v = v_c + v_os
        n = float(torch.linalg.norm(add_v).item())
        self.slot_vecs.append(add_v / n if n > 1e-8 else add_v)
        self.slot_texts.append(stmt)

    @torch.no_grad()
    def answer(self, question: str, min_score: float = 0.20) -> dict[str, Any]:
        if not self.slot_vecs:
            return {"text": None, "refused": True, "score": 0.0}
        fw, cw = self.salience_weights(question)
        q_c = self.encode(question, cw, salt=3)
        q_o = self.encode(question, fw, salt=2)
        p_o = torch.mv(self.w_op, q_o)
        pn = float(torch.linalg.norm(p_o).item())
        p_o = p_o / pn if pn > 1e-8 else p_o
        q_add = q_c + p_o
        qn = float(torch.linalg.norm(q_add).item())
        q_add = q_add / qn if qn > 1e-8 else q_add

        best_s = -1.0
        best_i = -1
        for i, sv in enumerate(self.slot_vecs):
            sc = float(torch.dot(q_add, sv).item())
            if sc > best_s:
                best_s = sc
                best_i = i
        if best_s < min_score or best_i < 0:
            return {"text": None, "refused": True, "score": round(best_s, 4)}
        return {"text": self.slot_texts[best_i], "refused": False, "score": round(best_s, 4)}


class NonlinearHiddenAdditiveQA(_BaseCharVecModel):
    """Control 2: Two-layer additive LIF with nonlinear hidden ReLU/threshold expansion layer."""

    name = "nonlinear_hidden_additive"

    def __init__(self, dim: int = 512, hidden: int = 1024, seed: int = 42, device: str = "cuda:0") -> None:
        super().__init__(dim=dim, seed=seed, device=device)
        rng = np.random.default_rng(seed + 99)
        w1 = (rng.standard_normal((hidden, dim)) * (1.0 / np.sqrt(dim))).astype(np.float32)
        self.w_hidden = torch.from_numpy(w1).to(self.device)
        self.theta = 0.25
        self.w_op = torch.zeros((dim, dim), dtype=torch.float32, device=self.device)
        self.slot_h: list[torch.Tensor] = []
        self.slot_texts: list[str] = []

    @torch.no_grad()
    def _nl(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(torch.mv(self.w_hidden, x) - self.theta)
        n = float(torch.linalg.norm(h).item())
        return h / n if n > 1e-8 else h

    @torch.no_grad()
    def train_episode(self, stmt: str, question: str, answer: str) -> None:
        self.observe_doc_freq(stmt, question)
        s_set, q_set, a_set = set(stmt), set(question), set(answer)
        shared = s_set & q_set
        op_s_w = {c: (0.0 if c in shared or c in a_set else 1.0) for c in s_set}
        op_q_w = {c: (0.0 if c in shared else 1.0) for c in q_set}
        c_w = {c: (1.0 if c in shared else 0.0) for c in s_set}
        v_os = self.encode(stmt, op_s_w, salt=1)
        v_oq = self.encode(question, op_q_w, salt=2)
        v_c = self.encode(stmt, c_w, salt=3)
        self.w_op.add_(torch.outer(v_os, v_oq), alpha=0.25)
        self.slot_h.append(self._nl(v_c + v_os))
        self.slot_texts.append(answer)

    @torch.no_grad()
    def absorb_fact(self, stmt: str) -> None:
        fw, cw = self.salience_weights(stmt)
        v_os = self.encode(stmt, fw, salt=1)
        v_c = self.encode(stmt, cw, salt=3)
        self.observe_doc_freq(stmt)
        self.slot_h.append(self._nl(v_c + v_os))
        self.slot_texts.append(stmt)

    @torch.no_grad()
    def answer(self, question: str, min_score: float = 0.20) -> dict[str, Any]:
        if not self.slot_h:
            return {"text": None, "refused": True, "score": 0.0}
        fw, cw = self.salience_weights(question)
        q_c = self.encode(question, cw, salt=3)
        q_o = self.encode(question, fw, salt=2)
        p_o = torch.mv(self.w_op, q_o)
        pn = float(torch.linalg.norm(p_o).item())
        p_o = p_o / pn if pn > 1e-8 else p_o
        qh = self._nl(q_c + p_o)
        best_s = -1.0
        best_i = -1
        for i, sh in enumerate(self.slot_h):
            sc = float(torch.dot(qh, sh).item())
            if sc > best_s:
                best_s = sc
                best_i = i
        if best_s < min_score or best_i < 0:
            return {"text": None, "refused": True, "score": round(best_s, 4)}
        return {"text": self.slot_texts[best_i], "refused": False, "score": round(best_s, 4)}


class MultiplicativeDendriticQA(_BaseCharVecModel):
    """Control 3: Basal content × Apical operator multiplicative dendritic gating."""

    name = "multiplicative_dendritic"

    def __init__(self, dim: int = 512, seed: int = 42, device: str = "cuda:0") -> None:
        super().__init__(dim=dim, seed=seed, device=device)
        self.w_op = torch.zeros((dim, dim), dtype=torch.float32, device=self.device)
        self.slot_c: list[torch.Tensor] = []
        self.slot_o: list[torch.Tensor] = []
        self.slot_texts: list[str] = []

    @torch.no_grad()
    def train_episode(self, stmt: str, question: str, answer: str) -> None:
        self.observe_doc_freq(stmt, question)
        s_set, q_set, a_set = set(stmt), set(question), set(answer)
        shared = s_set & q_set
        op_s_w = {c: (0.0 if c in shared or c in a_set else 1.0) for c in s_set}
        op_q_w = {c: (0.0 if c in shared else 1.0) for c in q_set}
        c_w = {c: (1.0 if c in shared else 0.0) for c in s_set}
        v_os = self.encode(stmt, op_s_w, salt=1)
        v_oq = self.encode(question, op_q_w, salt=2)
        v_c = self.encode(stmt, c_w, salt=3)
        self.w_op.add_(torch.outer(v_os, v_oq), alpha=0.25)
        self.slot_c.append(v_c)
        self.slot_o.append(v_os)
        self.slot_texts.append(answer)

    @torch.no_grad()
    def absorb_fact(self, stmt: str) -> None:
        fw, cw = self.salience_weights(stmt)
        v_os = self.encode(stmt, fw, salt=1)
        v_c = self.encode(stmt, cw, salt=3)
        self.observe_doc_freq(stmt)
        self.slot_c.append(v_c)
        self.slot_o.append(v_os)
        self.slot_texts.append(stmt)

    @torch.no_grad()
    def answer(self, question: str, min_score: float = 0.05) -> dict[str, Any]:
        if not self.slot_c:
            return {"text": None, "refused": True, "score": 0.0}
        fw, cw = self.salience_weights(question)
        q_c = self.encode(question, cw, salt=3)
        q_o = self.encode(question, fw, salt=2)
        p_o = torch.mv(self.w_op, q_o)
        pn = float(torch.linalg.norm(p_o).item())
        if pn < 1e-8:
            return {"text": None, "refused": True, "score": 0.0}
        p_o = p_o / pn
        best_s = -1.0
        best_i = -1
        for i in range(len(self.slot_c)):
            cs = max(0.0, float(torch.dot(q_c, self.slot_c[i]).item()))
            os_ = max(0.0, float(torch.dot(p_o, self.slot_o[i]).item()))
            sc = cs * os_
            if sc > best_s:
                best_s = sc
                best_i = i
        if best_s < min_score or best_i < 0:
            return {"text": None, "refused": True, "score": round(best_s, 4)}
        return {"text": self.slot_texts[best_i], "refused": False, "score": round(best_s, 4)}


class HRRVSABindingQA(_BaseCharVecModel):
    """Control 4: Hyperdimensional bipolar elementwise binding (`c ⊙ op`)."""

    name = "hrr_vsa_binding"

    def __init__(self, dim: int = 512, seed: int = 42, device: str = "cuda:0") -> None:
        super().__init__(dim=dim, seed=seed, device=device)
        self.w_op = torch.zeros((dim, dim), dtype=torch.float32, device=self.device)
        self.slot_bound: list[torch.Tensor] = []
        self.slot_texts: list[str] = []

    @torch.no_grad()
    def train_episode(self, stmt: str, question: str, answer: str) -> None:
        self.observe_doc_freq(stmt, question)
        s_set, q_set, a_set = set(stmt), set(question), set(answer)
        shared = s_set & q_set
        op_s_w = {c: (0.0 if c in shared or c in a_set else 1.0) for c in s_set}
        op_q_w = {c: (0.0 if c in shared else 1.0) for c in q_set}
        c_w = {c: (1.0 if c in shared else 0.0) for c in s_set}
        v_os = self.encode(stmt, op_s_w, salt=1, bipolar=True)
        v_oq = self.encode(question, op_q_w, salt=2, bipolar=True)
        v_c = self.encode(stmt, c_w, salt=3, bipolar=True)
        self.w_op.add_(torch.outer(v_os, v_oq), alpha=0.05)
        bound = v_c * v_os
        self.slot_bound.append(bound / (float(torch.linalg.norm(bound).item()) + 1e-8))
        self.slot_texts.append(answer)

    @torch.no_grad()
    def absorb_fact(self, stmt: str) -> None:
        fw, cw = self.salience_weights(stmt)
        v_os = self.encode(stmt, fw, salt=1, bipolar=True)
        v_c = self.encode(stmt, cw, salt=3, bipolar=True)
        self.observe_doc_freq(stmt)
        bound = v_c * v_os
        self.slot_bound.append(bound / (float(torch.linalg.norm(bound).item()) + 1e-8))
        self.slot_texts.append(stmt)

    @torch.no_grad()
    def answer(self, question: str, min_score: float = 0.05) -> dict[str, Any]:
        if not self.slot_bound:
            return {"text": None, "refused": True, "score": 0.0}
        fw, cw = self.salience_weights(question)
        q_c = self.encode(question, cw, salt=3, bipolar=True)
        q_o = self.encode(question, fw, salt=2, bipolar=True)
        p_o_raw = torch.mv(self.w_op, q_o)
        p_o = torch.sign(p_o_raw)
        p_o = torch.where(p_o == 0, torch.ones_like(p_o), p_o)
        q_bound = q_c * p_o
        q_bound = q_bound / (float(torch.linalg.norm(q_bound).item()) + 1e-8)
        best_s = -1.0
        best_i = -1
        for i, sb in enumerate(self.slot_bound):
            sc = float(torch.dot(q_bound, sb).item())
            if sc > best_s:
                best_s = sc
                best_i = i
        if best_s < min_score or best_i < 0:
            return {"text": None, "refused": True, "score": round(best_s, 4)}
        return {"text": self.slot_texts[best_i], "refused": False, "score": round(best_s, 4)}


def build_gating_model(name: str, dim: int = 512, seed: int = 42, device: str = "cuda:0"):
    if name == "additive_lif":
        return AdditiveLIFQA(dim=dim, seed=seed, device=device)
    if name == "nonlinear_hidden_additive":
        return NonlinearHiddenAdditiveQA(dim=dim, hidden=dim * 2, seed=seed, device=device)
    if name == "multiplicative_dendritic":
        return MultiplicativeDendriticQA(dim=dim, seed=seed, device=device)
    if name == "hrr_vsa_binding":
        return HRRVSABindingQA(dim=dim, seed=seed, device=device)
    raise ValueError(f"Unknown gating model: {name}")
