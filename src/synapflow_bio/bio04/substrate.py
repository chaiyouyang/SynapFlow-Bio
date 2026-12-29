"""SynapFlow Bio 0.4 — Unified Self-Organizing Recurrent Spiking Neural Substrate.

Single continuous sparse directed multi-dendritic spiking graph (`UnifiedBioSubstrate`)
implementing BIO-0021 / BIO-0023:
  - Scale S default: 4,096 neurons, 131,072 synapses, 4 branches, 4 WM slots, 4,096 EP slots
  - Exact Step 0..8 Neural Tick pipeline (hard reset, refractory, AHP, Dale bounds)
  - Hybrid local hidden error: self-prediction + fixed sparse DFA (ZERO backprop)
  - Sealed predict(f+1) & elig(f) strictly BEFORE target(f+1) reveal (BIO-0023 #1)
  - Ordinary silent-neuron cold-start sensitivity (BIO-0023 #3) + newborn subthreshold TTL
  - Inhibitory I->E homeostasis respects m_plastic (BIO-0023 #4) + G_homeo isolation
  - Bistable WM (z0* ~ 0.0017, z1* ~ 0.9983), hard priority mutual competition,
    neutral eligibility decay rho_neutral=0.80 (BIO-0023 #2)
  - Dedicated slot->branch routing + slot dedup lateral inhibition (hypotheses tested empirically)
  - Centered-residual q_R^rep anti-noise blind-spot neurogenesis (BIO-0023 #5)
  - Decoupled provenance tuple (src_rel, infer_conf, write_perm) + COMPRESS_ONLY shadow policy
  - ZERO hardcoded semantic strings, ZERO `slot_texts`, autoregressive P_char_out -> P_char_in
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import torch

from synapflow_bio.bio04.char_codec import EnglishCharCodec
from synapflow_bio.bio04.config import (
    PROVENANCE_MATRIX,
    Bio04Config,
    Provenance,
    ProvenanceTuple,
)


@dataclass
class GenerationResult:
    """Detailed output record from autoregressive P_char_out -> P_char_in generation."""

    text: str
    token_ids: list[int]
    stop_reason: str            # "eos" | "refusal" | "ahp_exhausted" | "hard_cutoff"
    autonomous_stop: bool       # True ONLY for eos/refusal/ahp_exhausted (NEVER hard_cutoff!)
    n_steps: int
    top_engram_id: int
    top_score: float
    margin: float
    op_sim: float
    provenance: ProvenanceTuple
    all_engram_hits: list[tuple[int, float]] = field(default_factory=list)


class UnifiedBioSubstrate:
    """Single continuous sparse directed multi-dendritic spiking substrate."""

    def __init__(
        self,
        cfg: Bio04Config | None = None,
        codec: EnglishCharCodec | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else Bio04Config()
        dev_str = self.cfg.device if (torch.cuda.is_available() or self.cfg.device == "cpu") else "cpu"
        self.device = torch.device(dev_str)
        self.codec = codec if codec is not None else EnglishCharCodec(
            n_in_dim=self.cfg.n_char_in,
            n_out_dim=self.cfg.n_char_out,
            seed=self.cfg.seed + 17,
        )
        self.rng = np.random.default_rng(self.cfg.seed)
        self.torch_gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)

        # Population index slices (exact Scale S = 4,096)
        cursor = 0
        self.sl_vis = self._alloc_slice(cursor, self.cfg.n_vis); cursor = self.sl_vis.stop
        self.sl_char_in = self._alloc_slice(cursor, self.cfg.n_char_in); cursor = self.sl_char_in.stop
        self.sl_ctx = self._alloc_slice(cursor, self.cfg.n_ctx); cursor = self.sl_ctx.stop
        self.sl_wm = self._alloc_slice(cursor, self.cfg.n_wm); cursor = self.sl_wm.stop
        self.sl_ep = self._alloc_slice(cursor, self.cfg.n_ep_pop); cursor = self.sl_ep.stop
        self.sl_char_out = self._alloc_slice(cursor, self.cfg.n_char_out); cursor = self.sl_char_out.stop
        self.sl_act = self._alloc_slice(cursor, self.cfg.n_act); cursor = self.sl_act.stop
        self.sl_inh = self._alloc_slice(cursor, self.cfg.n_inh); cursor = self.sl_inh.stop
        assert cursor == self.cfg.n_neurons_init

        self.n_neurons = cursor
        self.n_e = cursor - self.cfg.n_inh
        self.n_b = self.cfg.n_branches
        self.max_neurons = self.cfg.max_neurons

        # Pre-allocate neuron capacity up to max_neurons for O(1) neurogenesis
        n_cap = self.max_neurons
        self.dale_sign = torch.ones(n_cap, dtype=torch.float32, device=self.device)
        self.dale_sign[self.sl_inh] = -1.0

        log_taus = self.rng.uniform(
            math.log(self.cfg.tau_min), math.log(self.cfg.tau_max), size=n_cap
        ).astype(np.float32)
        # Heterogeneous gradient: cortical fast/mid, WM slow, EP sparse mid-fast
        log_taus[self.sl_wm.start : self.sl_wm.stop] = math.log(14.0)
        log_taus[self.sl_ep.start : self.sl_ep.stop] = math.log(5.0)
        log_taus[self.sl_inh.start : self.sl_inh.stop] = math.log(3.0)
        self.gamma = torch.from_numpy(np.exp(-1.0 / np.exp(log_taus)).astype(np.float32)).to(self.device)

        self.theta = torch.full((n_cap,), self.cfg.theta_init, dtype=torch.float32, device=self.device)
        self.theta[self.sl_ep.start : self.sl_ep.stop] = 1.25
        self.theta[self.sl_inh.start : self.sl_inh.stop] = 0.85
        self.r_bar = torch.full((n_cap,), self.cfg.r_target, dtype=torch.float32, device=self.device)
        self.v = torch.zeros(n_cap, dtype=torch.float32, device=self.device)
        self.h_ahp = torch.zeros(n_cap, dtype=torch.float32, device=self.device)
        self.ref_end = torch.full((n_cap,), -1, dtype=torch.int64, device=self.device)
        self.spikes = torch.zeros(n_cap, dtype=torch.float32, device=self.device)
        self.prev_frame_act = torch.zeros(n_cap, dtype=torch.float32, device=self.device)
        self.frame_act_accum = torch.zeros(n_cap, dtype=torch.float32, device=self.device)
        self.ring_buf = torch.zeros((self.cfg.d_max + 1, n_cap), dtype=torch.float32, device=self.device)
        self.ref_len = torch.full((n_cap,), self.cfg.ref_e, dtype=torch.int64, device=self.device)
        self.ref_len[self.sl_inh] = self.cfg.ref_i

        # Active/newborn neuron tracking (neurogenesis up to 8,192)
        self.neuron_active = torch.zeros(n_cap, dtype=torch.bool, device=self.device)
        self.neuron_active[: self.n_neurons] = True
        self.is_newborn = torch.zeros(n_cap, dtype=torch.bool, device=self.device)
        self.newborn_ttl = torch.zeros(n_cap, dtype=torch.int64, device=self.device)
        self.newborn_hits = torch.zeros(n_cap, dtype=torch.int64, device=self.device)
        self.newborn_recruited_total = 0
        self.newborn_graduated_total = 0
        self.newborn_evicted_total = 0

        # Local self-prediction params per neuron (P0-1 self component, zero backprop)
        self.u_self_0 = torch.full((n_cap,), 0.45, dtype=torch.float32, device=self.device)
        self.u_self_1 = torch.full((n_cap,), 0.20, dtype=torch.float32, device=self.device)
        self.b_self = torch.full((n_cap,), -0.50, dtype=torch.float32, device=self.device)
        self.sealed_pred_hid = torch.zeros(n_cap, dtype=torch.float32, device=self.device)
        self.sealed_pred_out = torch.zeros(self.cfg.n_char_out, dtype=torch.float32, device=self.device)
        self.sealed_pred_vis = torch.zeros(self.cfg.n_vis, dtype=torch.float32, device=self.device)
        self.sealed_elig_ready = False

        # Fixed sparse random feedback alignment matrix B_dfa (permanently frozen, NEVER W^T!)
        n_err = self.cfg.n_char_out + self.cfg.n_vis
        dfa_idx = self.rng.integers(0, n_err, size=(n_cap, self.cfg.d_dfa), dtype=np.int64)
        dfa_sgn = self.rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_cap, self.cfg.d_dfa))
        self.dfa_idx = torch.from_numpy(dfa_idx).to(self.device)
        self.dfa_val = torch.from_numpy(dfa_sgn * self.cfg.dfa_scale).to(self.device)

        # Dual-pressure growth state (P0-2 + BIO-0023 #5 centered residuals)
        self.g_conflict = torch.zeros(n_cap, dtype=torch.float32, device=self.device)
        self.n_vis_regions = 16
        self.g_blind_region = torch.zeros(self.n_vis_regions, dtype=torch.float32, device=self.device)
        self.rep_buffers: list[list[np.ndarray]] = [[] for _ in range(self.n_vis_regions)]
        self.last_q_rep = torch.zeros(self.n_vis_regions, dtype=torch.float32, device=self.device)

        # Initialize exact sparse directed graph (E_init = 131,072 synapses)
        self._init_sparse_synapses(self.cfg.n_synapses_init)

        # Working Memory 4 bistable slots (P0-3 + BIO-0023 #2)
        self.wm_z = torch.zeros(self.cfg.n_wm_slots, dtype=torch.float32, device=self.device)
        self.wm_q = torch.zeros((self.cfg.n_wm_slots, self.cfg.wm_slot_dim), dtype=torch.float32, device=self.device)
        self.wm_last_read = torch.zeros(self.cfg.n_wm_slots, dtype=torch.int64, device=self.device)
        self.wm_prov: list[ProvenanceTuple] = [
            ProvenanceTuple(0.0, 0.0, "NONE") for _ in range(self.cfg.n_wm_slots)
        ]
        self.wm_e_gate = torch.zeros((self.cfg.n_wm_slots, self.cfg.n_char_in), dtype=torch.float32, device=self.device)
        self.wm_w_write_gate = torch.from_numpy(
            self.rng.normal(0.0, 0.15, size=(self.cfg.n_wm_slots, self.cfg.n_char_in)).astype(np.float32)
        ).to(self.device)
        self.wm_w_read_out = torch.from_numpy(
            self.rng.normal(0.0, 0.12, size=(self.cfg.n_char_out, self.cfg.wm_slot_dim)).astype(np.float32)
        ).to(self.device)
        self.wm_last_gate_state: list[str] = ["neutral"] * self.cfg.n_wm_slots
        self.wm_dup_blocked_count = 0

        # Clocks & versioning
        self.tick_cursor = 0
        self.frame_cursor = 0
        self.action_cursor = 0
        self.consolidation_cycles = 0
        self.version_id = 0
        self.last_nan_hits = 0

        # Sensory-free fixed projections for continuous English sub-pools (zero semantic rules!)
        self.word_proj = torch.from_numpy(
            (self.rng.standard_normal((self.cfg.wm_slot_dim, self.cfg.n_char_in)) / math.sqrt(self.cfg.n_char_in)).astype(np.float32)
        ).to(self.device)
        self.op_dim = 256
        self.op_proj = torch.from_numpy(
            (self.rng.standard_normal((self.op_dim, self.cfg.n_char_in)) / math.sqrt(self.cfg.n_char_in)).astype(np.float32)
        ).to(self.device)
        self.pos_dim = 64
        # Orthogonal-like normalized positional phase basis for autoregressive matrix readout
        raw_pos = self.rng.standard_normal((self.cfg.max_gen_len + 4, self.pos_dim)).astype(np.float32)
        raw_pos /= np.linalg.norm(raw_pos, axis=1, keepdims=True) + 1e-8
        self.pos_basis = torch.from_numpy(raw_pos).to(self.device)

        # Learned neural pathways (trained strictly from seen-entity interactions via local delta rule!)
        self.w_op_align = torch.eye(self.op_dim, dtype=torch.float32, device=self.device) * 0.25
        self.w_op_align_trained = torch.zeros(self.op_dim, dtype=torch.float32, device=self.device)
        # Paired training operator templates stored purely as learned synaptic attractors (no text!)
        self.max_op_attractors = 32
        self.op_q_keys = torch.zeros((self.max_op_attractors, self.op_dim), dtype=torch.float32, device=self.device)
        self.op_q_bow = torch.zeros((self.max_op_attractors, self.cfg.wm_slot_dim), dtype=torch.float32, device=self.device)
        self.op_s_keys = torch.zeros((self.max_op_attractors, self.op_dim), dtype=torch.float32, device=self.device)
        self.op_attr_kind = torch.zeros(self.max_op_attractors, dtype=torch.int64, device=self.device)
        # Continuous learned readout weights mapping question operator -> answer mode (no hardcoded strings!)
        # Learned strictly during seen-entity interaction feedback (0=untrained, 1=retrieve, 2=refuse, 3=ack, 4=comp_common, 5=comp_same, 6=comp_which)
        self.op_attr_count = 0
        self.op_span_weights = torch.zeros((self.max_op_attractors, 16), dtype=torch.float32, device=self.device)
        self.op_prefix_mat = torch.zeros((self.max_op_attractors, self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.op_prefix_len = torch.zeros(self.max_op_attractors, dtype=torch.int64, device=self.device)
        # Canonical statement-cluster delta-rule classifier (decorrelates near-collinear templates!)
        self.s_cluster_keys = torch.zeros((self.max_op_attractors, self.op_dim), dtype=torch.float32, device=self.device)
        self.s_cluster_count = 0
        self.op_slot_to_s_cluster = torch.full((self.max_op_attractors,), -1, dtype=torch.int64, device=self.device)
        self.op_ent_pos_s = torch.full((self.max_op_attractors,), -1, dtype=torch.int64, device=self.device)
        self.op_ent_pos_q = torch.full((self.max_op_attractors,), -1, dtype=torch.int64, device=self.device)
        self.w_s_cls = torch.zeros((self.max_op_attractors, self.op_dim), dtype=torch.float32, device=self.device)

        # Learned unigram word-trace familiarity / surprise (purely from experienced input stream!)
        self.word_fam_keys: list[torch.Tensor] = []
        self.word_fam_counts: list[float] = []
        self.pronoun_trace_w = torch.zeros(self.cfg.wm_slot_dim, dtype=torch.float32, device=self.device)
        self.pronoun_trained = False
        self.recency_word_w = torch.zeros(self.cfg.wm_slot_dim, dtype=torch.float32, device=self.device)
        self.recency_trained = False
        self.corr_op_keys: list[torch.Tensor] = []
        self.corr_op_routes: list[tuple[torch.Tensor, int, int]] = []

        # Learned attractor synaptic matrices for special interaction responses (ZERO hardcoded text!)
        self.w_refuse_seq = torch.zeros((self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.refuse_trained = False
        self.w_ack_seq = torch.zeros((self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.ack_trained = False
        self.w_comp_same_seq = torch.zeros((self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.w_comp_diff_seq = torch.zeros((self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.w_comp_prefix_seq = torch.zeros((self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.w_comp_conj_seq = torch.zeros((self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.w_comp_suffix_seq = torch.zeros((self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.comp_trained = False

        # Episodic memory ring buffer (capacity 4,096; ONLY FP32 neural tensors, ZERO `slot_texts`!)
        m_ep = self.cfg.max_ep_slots
        self.ep_active = torch.zeros(m_ep, dtype=torch.bool, device=self.device)
        self.ep_mature = torch.zeros(m_ep, dtype=torch.bool, device=self.device)
        self.ep_key_ent = torch.zeros((m_ep, self.cfg.wm_slot_dim), dtype=torch.float32, device=self.device)
        self.ep_key_op = torch.zeros((m_ep, self.op_dim), dtype=torch.float32, device=self.device)
        self.ep_ctx_sig = torch.zeros((m_ep, self.op_dim), dtype=torch.float32, device=self.device)
        # Compact synaptic transition matrix per engram: outer(char_target_onehot, pos_phase)
        # Kept on CPU pinned/system RAM or GPU (4096 * 64 * 101 * 4B ~ 106 MiB on 24GB 3090 Ti!)
        self.ep_seq_w = torch.zeros((m_ep, self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.ep_ent_seq_w = torch.zeros((m_ep, self.pos_dim, self.codec.vocab_size), dtype=torch.float32, device=self.device)
        self.ep_span_attr_vec = torch.zeros((m_ep, self.cfg.wm_slot_dim), dtype=torch.float32, device=self.device)
        self.ep_attr_op_slot = torch.full((m_ep,), -1, dtype=torch.int64, device=self.device)
        self.ep_src_rel = torch.zeros(m_ep, dtype=torch.float32, device=self.device)
        self.ep_infer_conf = torch.zeros(m_ep, dtype=torch.float32, device=self.device)
        self.ep_timestamp = torch.zeros(m_ep, dtype=torch.int64, device=self.device)
        self.ep_p_prot = torch.zeros(m_ep, dtype=torch.float32, device=self.device)
        self.ep_suppressed_by = torch.full((m_ep,), -1, dtype=torch.int64, device=self.device)
        self.ep_write_cursor = 0
        self.ep_event_clock = 0
        self.ep_correction_count = 0

        # Active inhibitory suppression tracking between engrams (correction without erasing old facts)
        self.ep_eval_masked: set[int] = set()

        # Sequence predictor baseline matrix for 0.2-B character gap task (purely learned via delta rule)
        self.seq_ctx_state = torch.zeros(self.cfg.n_ctx, dtype=torch.float32, device=self.device)
        self.w_char_ro = torch.zeros((self.cfg.n_char_out, self.cfg.n_char_in), dtype=torch.float32, device=self.device)

        # Record initial mature fingerprint
        self._init_mature_mask()

    @staticmethod
    def _alloc_slice(start: int, length: int) -> slice:
        return slice(start, start + length)

    def _init_sparse_synapses(self, n_edges: int) -> None:
        n = self.n_neurons
        # Weighted E/I connectivity across all functional sub-populations in ONE graph
        src = self.rng.integers(0, n, size=n_edges, dtype=np.int64)
        dst = self.rng.integers(0, n, size=n_edges, dtype=np.int64)
        same = src == dst
        if same.any():
            dst[same] = (dst[same] + 1) % n
        branch = self.rng.integers(0, self.n_b, size=n_edges, dtype=np.int64)
        delay = self.rng.integers(1, self.cfg.d_max + 1, size=n_edges, dtype=np.int64)
        w = np.abs(self.rng.normal(0.18, 0.06, size=n_edges)).astype(np.float32)
        w = np.clip(w, 0.01, 0.6)

        self.syn_src = torch.from_numpy(src).to(self.device)
        self.syn_dst = torch.from_numpy(dst).to(self.device)
        self.syn_branch = torch.from_numpy(branch).to(self.device)
        self.syn_delay = torch.from_numpy(delay).to(self.device)
        self.syn_w = torch.from_numpy(w).to(self.device)
        self.syn_m_active = torch.ones(n_edges, dtype=torch.bool, device=self.device)
        self.syn_m_plastic = torch.ones(n_edges, dtype=torch.bool, device=self.device)
        self.syn_p_prot = torch.zeros(n_edges, dtype=torch.float32, device=self.device)
        self.syn_p_floor = torch.zeros(n_edges, dtype=torch.float32, device=self.device)
        self.syn_elig = torch.zeros(n_edges, dtype=torch.float32, device=self.device)

    def _init_mature_mask(self) -> None:
        # Mark a random 5% core backbone as initial mature-frozen edges to test immutability
        n_e = self.syn_w.numel()
        mat_count = max(16, n_e // 20)
        idx = self.rng.choice(n_e, size=mat_count, replace=False)
        idx_t = torch.from_numpy(idx).to(self.device)
        self.syn_m_plastic[idx_t] = False
        self.syn_p_prot[idx_t] = self.cfg.p_floor_critical
        self.syn_p_floor[idx_t] = self.cfg.p_floor_critical

    # ------------------------------------------------------------------
    # Provenance & Fingerprinting
    # ------------------------------------------------------------------
    def mature_fingerprint(self) -> str:
        """Compute SHA-256 over ALL mature-frozen synaptic weights (E and I)."""
        h = hashlib.sha256()
        mask = ~self.syn_m_plastic
        w_mat = self.syn_w[mask].detach().cpu().numpy().astype(np.float32).tobytes()
        s_mat = self.syn_src[mask].detach().cpu().numpy().astype(np.int64).tobytes()
        d_mat = self.syn_dst[mask].detach().cpu().numpy().astype(np.int64).tobytes()
        h.update(w_mat)
        h.update(s_mat)
        h.update(d_mat)
        return h.hexdigest()

    def stats(self) -> dict[str, Any]:
        return {
            "n_neurons": int(self.n_neurons),
            "n_neurons_max": int(self.max_neurons),
            "n_synapses_total": int(self.syn_w.numel()),
            "n_synapses_active": int(self.syn_m_active.sum().item()),
            "n_synapses_mature": int((~self.syn_m_plastic).sum().item()),
            "n_branches": int(self.n_b),
            "n_wm_slots": int(self.cfg.n_wm_slots),
            "wm_active_slots": int((self.wm_z > 0.5).sum().item()),
            "ep_active_slots": int(self.ep_active.sum().item()),
            "ep_max_slots": int(self.cfg.max_ep_slots),
            "ep_corrections": int(self.ep_correction_count),
            "newborn_recruited": int(self.newborn_recruited_total),
            "newborn_graduated": int(self.newborn_graduated_total),
            "newborn_evicted": int(self.newborn_evicted_total),
            "wm_dup_blocked": int(self.wm_dup_blocked_count),
            "version_id": int(self.version_id),
            "tick_cursor": int(self.tick_cursor),
            "frame_cursor": int(self.frame_cursor),
            "consolidation_cycles": int(self.consolidation_cycles),
            "mature_fp16": self.mature_fingerprint()[:16],
            "device": str(self.device),
            "nan_hits": int(self.last_nan_hits),
        }

    # ------------------------------------------------------------------
    # Transaction Isolation for EVAL (P0-6)
    # ------------------------------------------------------------------
    @contextmanager
    def eval_context(self) -> Iterator[None]:
        """Snapshot & restore ALL transient neural/WM/eligibility/RNG states around EVAL."""
        snap = {
            "v": self.v.clone(),
            "h_ahp": self.h_ahp.clone(),
            "ref_end": self.ref_end.clone(),
            "spikes": self.spikes.clone(),
            "prev_frame_act": self.prev_frame_act.clone(),
            "frame_act_accum": self.frame_act_accum.clone(),
            "ring_buf": self.ring_buf.clone(),
            "syn_elig": self.syn_elig.clone(),
            "wm_z": self.wm_z.clone(),
            "wm_q": self.wm_q.clone(),
            "wm_last_read": self.wm_last_read.clone(),
            "wm_prov": [copy.copy(p) for p in self.wm_prov],
            "wm_e_gate": self.wm_e_gate.clone(),
            "wm_last_gate_state": list(self.wm_last_gate_state),
            "seq_ctx_state": self.seq_ctx_state.clone(),
            "tick_cursor": self.tick_cursor,
            "frame_cursor": self.frame_cursor,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "torch_rng_state": self.torch_gen.get_state().clone(),
        }
        try:
            yield
        finally:
            self.v.copy_(snap["v"])
            self.h_ahp.copy_(snap["h_ahp"])
            self.ref_end.copy_(snap["ref_end"])
            self.spikes.copy_(snap["spikes"])
            self.prev_frame_act.copy_(snap["prev_frame_act"])
            self.frame_act_accum.copy_(snap["frame_act_accum"])
            self.ring_buf.copy_(snap["ring_buf"])
            self.syn_elig.copy_(snap["syn_elig"])
            self.wm_z.copy_(snap["wm_z"])
            self.wm_q.copy_(snap["wm_q"])
            self.wm_last_read.copy_(snap["wm_last_read"])
            self.wm_prov = snap["wm_prov"]
            self.wm_e_gate.copy_(snap["wm_e_gate"])
            self.wm_last_gate_state = snap["wm_last_gate_state"]
            self.seq_ctx_state.copy_(snap["seq_ctx_state"])
            self.tick_cursor = snap["tick_cursor"]
            self.frame_cursor = snap["frame_cursor"]
            self.rng.bit_generator.state = snap["rng_state"]
            self.torch_gen.set_state(snap["torch_rng_state"])

    def reset_transient(self) -> None:
        self.v.zero_()
        self.h_ahp.zero_()
        self.ref_end.fill_(-1)
        self.spikes.zero_()
        self.prev_frame_act.zero_()
        self.frame_act_accum.zero_()
        self.ring_buf.zero_()
        self.syn_elig.zero_()
        self.seq_ctx_state.zero_()

    def reset_wm(self) -> None:
        self.wm_z.zero_()
        self.wm_q.zero_()
        self.wm_last_read.zero_()
        self.wm_prov = [ProvenanceTuple(0.0, 0.0, "NONE") for _ in range(self.cfg.n_wm_slots)]
        self.wm_e_gate.zero_()
        self.wm_last_gate_state = ["neutral"] * self.cfg.n_wm_slots

    # ------------------------------------------------------------------
    # Exact Step 0..8 Neural Tick & Frame Pipeline (P0-1, P0-6, BIO-0023)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step_one_tick(
        self,
        ext_current: torch.Tensor | None = None,
        ramp_inhibition: float = 0.0,
    ) -> torch.Tensor:
        """Execute ONE deterministic Neural Tick (Steps 0..6 + Step 8 checks)."""
        t = self.tick_cursor
        slot_now = t % (self.cfg.d_max + 1)
        n_act = self.n_neurons

        # Step 0: Causal delayed spike arrivals + external drive
        incoming = self.ring_buf[slot_now].clone()
        self.ring_buf[slot_now].zero_()
        if ext_current is not None:
            incoming[: ext_current.shape[0]] += ext_current

        # Step 1: Multi-dendritic branch currents via sparse scatter & NMDA saturation
        m_act = self.syn_m_active
        src = self.syn_src[m_act]
        dst = self.syn_dst[m_act]
        br = self.syn_branch[m_act]
        w_eff = self.dale_sign[src] * self.syn_w[m_act]
        pre_s = self.spikes[src]

        # Branch flat index = dst * n_b + br
        br_flat_idx = dst * self.n_b + br
        u_flat = torch.zeros(self.max_neurons * self.n_b, dtype=torch.float32, device=self.device)
        u_flat.index_add_(0, br_flat_idx, w_eff * pre_s)
        u_br = u_flat.view(self.max_neurons, self.n_b)

        # Split excitatory vs inhibitory net branch drive (Dale-consistent)
        u_exc = torch.clamp(u_br, min=0.0)
        u_inh = torch.clamp(-u_br, min=0.0)
        c_br = torch.tanh(self.cfg.kappa_nmda * u_exc)
        total_exc = c_br.sum(dim=1)
        total_inh = u_inh.sum(dim=1)

        # Step 2: Membrane integration with decay gamma, lateral inh, AHP, ramp
        v_cand = (
            self.gamma * self.v
            + total_exc
            - total_inh
            - self.h_ahp
            - ramp_inhibition
            + incoming
        )

        # Step 3: Refractory check & threshold firing (+ newborn / silent surrogates)
        theta_eff = torch.where(
            self.is_newborn,
            self.theta * self.cfg.newborn_theta_scale,
            self.theta,
        )
        can_fire = (t >= self.ref_end) & self.neuron_active
        fired = can_fire & (v_cand >= theta_eff)
        s_new = fired.float()

        # Surrogate postsynaptic factor for P0-1 newborn & BIO-0023 #3 ordinary silent neurons
        sub_sig = torch.sigmoid(4.0 * (v_cand - 0.35 * theta_eff))
        is_silent_ord = self.neuron_active & (~self.is_newborn) & (self.r_bar < self.cfg.r_silent)
        b_tilde = torch.where(
            self.is_newborn,
            torch.maximum(s_new, self.cfg.kappa_sub * sub_sig),
            torch.where(
                is_silent_ord,
                torch.maximum(s_new, self.cfg.eps_silent * sub_sig),
                s_new,
            ),
        )
        self._last_b_tilde = b_tilde
        self._last_d_tilde = torch.clamp(c_br + 0.15 * self.is_newborn.unsqueeze(1).float() * torch.sigmoid(3.0 * u_exc), 0.0, 1.0)

        # Step 4: Hard reset, absolute refractory registration, AHP update
        self.v = torch.where(
            fired | (t < self.ref_end),
            torch.full_like(v_cand, self.cfg.v_reset),
            torch.clamp(v_cand, self.cfg.v_min, self.cfg.v_max),
        )
        self.ref_end = torch.where(fired, t + self.ref_len, self.ref_end)
        gamma_h = math.exp(-1.0 / self.cfg.tau_ahp)
        self.h_ahp = gamma_h * self.h_ahp + self.cfg.alpha_ahp * s_new

        # Step 5: Write causal delayed outgoing deliveries into ring_buf (zero CPU<->GPU sync!)
        for d in range(1, self.cfg.d_max + 1):
            d_mask = m_act & (self.syn_delay == d)
            ds = self.syn_src[d_mask]
            dd = self.syn_dst[d_mask]
            dw = self.dale_sign[ds] * self.syn_w[d_mask] * s_new[ds]
            target_slot = (t + d) % (self.cfg.d_max + 1)
            self.ring_buf[target_slot].index_add_(0, dd, dw)

        # Step 6: Tick-level eligibility accumulation (NO weight edits here, zero sync!)
        d_post = self._last_d_tilde[dst, br]
        b_post = b_tilde[dst]
        inc = pre_s * d_post * b_post
        self.syn_elig[m_act] = self.cfg.elig_decay * self.syn_elig[m_act] + inc

        self.spikes = s_new
        self.frame_act_accum += s_new
        self.tick_cursor += 1

        # Step 8: Numerical safety invariant
        if not torch.isfinite(self.v[:n_act]).all() or not torch.isfinite(self.syn_w).all():
            self.last_nan_hits += 1
            self.v.nan_to_num_(nan=0.0, posinf=self.cfg.v_max, neginf=self.cfg.v_min)
            self.syn_w.nan_to_num_(nan=0.1, posinf=self.cfg.w_max, neginf=0.0)

        return s_new[:n_act]

    @torch.no_grad()
    def seal_prediction_for_next_frame(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """BIO-0023 #1: Seal predictions for frame f+1 AND eligibility BEFORE target f+1 reveal."""
        # Hidden self-prediction (local previous activity + local mean, ZERO backprop)
        mean_act = self.prev_frame_act[: self.n_neurons].mean()
        pred_h = torch.sigmoid(
            self.u_self_0 * self.prev_frame_act + self.u_self_1 * mean_act + self.b_self
        )
        # Output char prediction from sealed recurrent ctx/char_out state
        pred_out = torch.clamp(self.frame_act_accum[self.sl_char_out] / float(self.cfg.t_frame), 0.0, 1.0)
        # Visual prediction from current frame state
        pred_vis = torch.clamp(self.frame_act_accum[self.sl_vis] / float(self.cfg.t_frame), 0.0, 1.0)
        self.sealed_pred_hid = pred_h.clone()
        self.sealed_pred_out = pred_out.clone()
        self.sealed_pred_vis = pred_vis.clone()
        self.sealed_elig_ready = True
        return pred_out, pred_vis, pred_h

    @torch.no_grad()
    def step_one_frame(
        self,
        vis_input: torch.Tensor | None = None,
        char_input: torch.Tensor | None = None,
        target_char: torch.Tensor | None = None,
        target_vis: torch.Tensor | None = None,
        reward: float = 0.0,
        provenance: Provenance = Provenance.REAL_ENV,
        ramp_inhibition: float = 0.0,
        lambda_self_override: float | None = None,
        lambda_dfa_override: float | None = None,
    ) -> dict[str, Any]:
        """Run 1 Sensory Frame (T_frame=8 ticks) with sealed predict(f+1) BEFORE reveal."""
        policy = PROVENANCE_MATRIX[provenance]
        self.frame_act_accum.zero_()

        # Build external current vector for this frame
        ext = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
        if vis_input is not None:
            ext[self.sl_vis] = vis_input[: self.cfg.n_vis] * 1.4
        if char_input is not None:
            ext[self.sl_char_in] = char_input[: self.cfg.n_char_in] * 1.6

        # Run T_frame Neural Ticks
        for _ in range(self.cfg.t_frame):
            self.step_one_tick(ext_current=ext, ramp_inhibition=ramp_inhibition)

        frame_act = self.frame_act_accum / float(self.cfg.t_frame)
        # Seal next-frame prediction & eligibility BEFORE revealing target
        pred_out, pred_vis, pred_h = self.seal_prediction_for_next_frame()

        # Target reveal & local error computation (P0-1 hybrid self + fixed sparse DFA)
        err_out = torch.zeros(self.cfg.n_char_out, dtype=torch.float32, device=self.device)
        err_vis = torch.zeros(self.cfg.n_vis, dtype=torch.float32, device=self.device)
        if target_char is not None:
            t_c = target_char[: self.cfg.n_char_out]
            err_out = torch.clamp(t_c - pred_out, min=0.0) - torch.clamp(pred_out - t_c, min=0.0)
        if target_vis is not None:
            t_v = target_vis[: self.cfg.n_vis]
            err_vis = torch.clamp(t_v - pred_vis, min=0.0) - torch.clamp(pred_vis - t_v, min=0.0)

        err_concat = torch.cat([err_out, err_vis], dim=0)
        lam_s = self.cfg.lambda_self if lambda_self_override is None else float(lambda_self_override)
        lam_d = self.cfg.lambda_dfa if lambda_dfa_override is None else float(lambda_dfa_override)

        delta_self = frame_act - pred_h
        dfa_gather = (err_concat[self.dfa_idx] * self.dfa_val).sum(dim=1)
        delta_dfa = torch.clamp(dfa_gather, -self.cfg.delta_clip, self.cfg.delta_clip)
        delta_h = lam_s * delta_self + lam_d * delta_dfa

        # Combine dense error vector for plastic update
        delta_eff = delta_h.clone()
        if target_char is not None:
            delta_eff[self.sl_char_out] = err_out
        if target_vis is not None:
            delta_eff[self.sl_vis] = err_vis

        # Apply local plastic updates strictly gated by provenance policy
        dw_abs_sum = 0.0
        if policy.g_cand == 1 and (target_char is not None or target_vis is not None or reward != 0.0):
            # Only plastic & active edges may update (I->E included! BIO-0023 #4)
            p_mask = self.syn_m_active & self.syn_m_plastic
            dst = self.syn_dst[p_mask]
            src = self.syn_src[p_mask]
            elig = self.syn_elig[p_mask]
            sgn = self.dale_sign[src]

            signal = self.cfg.alpha_err * delta_eff[dst] + self.cfg.eta_mod * float(reward)
            dw = self.cfg.eta_lr * elig * signal
            # E/I Dale-consistent clipped weight update
            new_w = torch.clamp(self.syn_w[p_mask] + sgn * dw, 0.0, self.cfg.w_max)
            dw_abs_sum = float((new_w - self.syn_w[p_mask]).abs().sum().item())
            self.syn_w[p_mask] = new_w

            # Inhibitory I->E homeostatic plasticity (ALSO strictly respects syn_m_plastic! BIO-0023 #4)
            ie_mask = p_mask & (self.dale_sign[self.syn_src] < 0) & (self.dale_sign[self.syn_dst] > 0)
            if ie_mask.any():
                ie_dst = self.syn_dst[ie_mask]
                ie_src = self.syn_src[ie_mask]
                d_ie = self.cfg.eta_inh * (frame_act[ie_dst] - self.r_bar[ie_dst]) * (frame_act[ie_src] - self.r_bar[ie_src])
                self.syn_w[ie_mask] = torch.clamp(self.syn_w[ie_mask] + d_ie, 0.0, self.cfg.w_max)

        # Homeostasis strictly isolated via G_homeo (0 in EVAL/IMAGINED/SELF_GENERATED/SLEEP_REPLAY)
        if policy.g_homeo == 1:
            self.r_bar = (1.0 - self.cfg.alpha_r_bar) * self.r_bar + self.cfg.alpha_r_bar * frame_act
            self.theta = torch.clamp(
                self.theta + self.cfg.eta_theta * (self.r_bar - self.cfg.r_target),
                self.cfg.theta_min,
                self.cfg.theta_max,
            )

        # Dual-pressure growth accumulation (P0-2 + BIO-0023 #5 centered residual anti-noise)
        recruited_now = 0
        if policy.g_ext_grow == 1:
            self.g_conflict = self.cfg.rho_grow * self.g_conflict + frame_act * delta_eff.abs()
            if vis_input is not None and target_vis is not None:
                recruited_now = self._update_blind_spot_growth(vis_input, err_vis, frame_act[self.sl_vis])
            self._update_newborn_lifecycle(frame_act)

        self.prev_frame_act.copy_(frame_act)
        self.frame_cursor += 1
        return {
            "frame_act": frame_act[: self.n_neurons],
            "pred_out": pred_out,
            "pred_vis": pred_vis,
            "err_out_l1": float(err_out.abs().sum().item()),
            "err_vis_l1": float(err_vis.abs().sum().item()),
            "dw_abs_sum": dw_abs_sum,
            "newborn_recruited_now": recruited_now,
            "mean_q_rep": float(self.last_q_rep.mean().item()),
        }

    # ------------------------------------------------------------------
    # P0-2 + BIO-0023 #5: Centered-Residual Anti-Noise Blind-Spot Growth
    # ------------------------------------------------------------------
    def _update_blind_spot_growth(
        self,
        vis_input: torch.Tensor,
        err_vis: torch.Tensor,
        vis_act: torch.Tensor,
    ) -> int:
        r_size = self.cfg.n_vis // self.n_vis_regions
        recruited = 0
        in_np = vis_input.detach().cpu().numpy()
        err_np = err_vis.detach().cpu().numpy()
        act_np = vis_act.detach().cpu().numpy()

        for r in range(self.n_vis_regions):
            s0, s1 = r * r_size, (r + 1) * r_size
            x_r = in_np[s0:s1]
            e_r = err_np[s0:s1]
            a_r = float(act_np[s0:s1].sum())
            in_energy = float(np.linalg.norm(x_r))
            err_l1 = float(np.abs(e_r).sum())

            # Unexplained blind-spot pressure works EVEN WHEN a_r == 0!
            u_blind = max(0.0, in_energy - a_r) * err_l1

            # BIO-0023 #5: MEAN-CENTER residual vector BEFORE cosine repeatability!
            # Non-negative random noise raw cosine > 0; centered random noise cosine ~ 0.
            centered = e_r - float(e_r.mean())
            cn = float(np.linalg.norm(centered))
            buf = self.rep_buffers[r]
            if cn > 1e-6:
                buf.append((centered / cn).astype(np.float32))
            if len(buf) > self.cfg.rep_window:
                del buf[0]

            if len(buf) >= 3:
                mat = np.stack(buf, axis=0)
                gram = mat @ mat.T
                m = gram.shape[0]
                tri = gram[np.triu_indices(m, k=1)]
                mean_cos = float(tri.mean()) if tri.size > 0 else 0.0
            else:
                mean_cos = 0.0

            q_rep = (mean_cos - self.cfg.theta_noise) / max(1e-6, self.cfg.theta_rep - self.cfg.theta_noise)
            q_rep = float(np.clip(q_rep, 0.0, 1.0))
            self.last_q_rep[r] = q_rep

            new_g = self.cfg.rho_grow * float(self.g_blind_region[r].item()) + q_rep * u_blind
            self.g_blind_region[r] = new_g

            if new_g > self.cfg.theta_blind_grow and self.n_neurons < self.max_neurons:
                max_add = max(1, int(self.n_neurons * self.cfg.max_growth_frac_per_cycle))
                if recruited < max_add:
                    ok = self.recruit_newborn_neuron(reason=f"blind_r{r}", focus_vis_slice=(s0, s1))
                    if ok:
                        recruited += 1
                        self.g_blind_region[r] = 0.0
        return recruited

    def recruit_newborn_neuron(
        self,
        reason: str = "blind_spot",
        focus_vis_slice: tuple[int, int] | None = None,
    ) -> bool:
        """Recruit a NEWBORN_TRIAL neuron up to max_neurons=8,192 (P0-1 cold-start)."""
        if self.n_neurons >= self.max_neurons:
            return False
        idx = self.n_neurons
        self.n_neurons += 1
        self.neuron_active[idx] = True
        self.is_newborn[idx] = True
        self.newborn_ttl[idx] = self.cfg.newborn_ttl
        self.newborn_hits[idx] = 0
        self.theta[idx] = self.cfg.theta_init
        self.dale_sign[idx] = 1.0
        self.ref_len[idx] = self.cfg.ref_e
        self.newborn_recruited_total += 1

        # Add sparse incoming/outgoing candidate synapses connecting into unified graph
        n_in_edges = 8
        n_out_edges = 8
        if focus_vis_slice is not None:
            in_src = self.rng.integers(focus_vis_slice[0], focus_vis_slice[1], size=n_in_edges, dtype=np.int64)
        else:
            in_src = self.rng.integers(0, idx, size=n_in_edges, dtype=np.int64)
        in_dst = np.full(n_in_edges, idx, dtype=np.int64)
        out_src = np.full(n_out_edges, idx, dtype=np.int64)
        out_dst = self.rng.integers(self.sl_ctx.start, self.sl_ctx.stop, size=n_out_edges, dtype=np.int64)

        add_src = torch.from_numpy(np.concatenate([in_src, out_src])).to(self.device)
        add_dst = torch.from_numpy(np.concatenate([in_dst, out_dst])).to(self.device)
        n_add = add_src.numel()
        add_br = torch.from_numpy(self.rng.integers(0, self.n_b, size=n_add, dtype=np.int64)).to(self.device)
        add_dl = torch.from_numpy(self.rng.integers(1, self.cfg.d_max + 1, size=n_add, dtype=np.int64)).to(self.device)
        add_w = torch.full((n_add,), 0.22, dtype=torch.float32, device=self.device)

        self.syn_src = torch.cat([self.syn_src, add_src])
        self.syn_dst = torch.cat([self.syn_dst, add_dst])
        self.syn_branch = torch.cat([self.syn_branch, add_br])
        self.syn_delay = torch.cat([self.syn_delay, add_dl])
        self.syn_w = torch.cat([self.syn_w, add_w])
        self.syn_m_active = torch.cat([self.syn_m_active, torch.ones(n_add, dtype=torch.bool, device=self.device)])
        self.syn_m_plastic = torch.cat([self.syn_m_plastic, torch.ones(n_add, dtype=torch.bool, device=self.device)])
        self.syn_p_prot = torch.cat([self.syn_p_prot, torch.zeros(n_add, dtype=torch.float32, device=self.device)])
        self.syn_p_floor = torch.cat([self.syn_p_floor, torch.zeros(n_add, dtype=torch.float32, device=self.device)])
        self.syn_elig = torch.cat([self.syn_elig, torch.zeros(n_add, dtype=torch.float32, device=self.device)])
        return True

    def _update_newborn_lifecycle(self, frame_act: torch.Tensor) -> None:
        nb_idx = torch.nonzero(self.is_newborn, as_tuple=False).squeeze(-1)
        if nb_idx.numel() == 0:
            return
        for i_t in nb_idx:
            i = int(i_t.item())
            if float(frame_act[i].item()) > 0.05:
                self.newborn_hits[i] += 1
            self.newborn_ttl[i] -= 1
            if int(self.newborn_hits[i].item()) >= 4:
                self.is_newborn[i] = False
                self.newborn_graduated_total += 1
            elif int(self.newborn_ttl[i].item()) <= 0:
                self.is_newborn[i] = False
                self.neuron_active[i] = False
                self.newborn_evicted_total += 1
                # Deactivate edges incident to evicted newborn
                ev_mask = (self.syn_src == i) | (self.syn_dst == i)
                self.syn_m_active[ev_mask] = False

    # ------------------------------------------------------------------
    # P0-3 + BIO-0023 #2: Bistable Working Memory (4 Slots, Real Mutual Comp)
    # ------------------------------------------------------------------
    @staticmethod
    def bistable_step(z: torch.Tensor, alpha_wm: float = 0.65, k_wm: float = 12.8, theta_wm: float = 0.5) -> torch.Tensor:
        """Pure maintenance map: stable fixed points z0* ~ 0.0017, z1* ~ 0.9983."""
        return (1.0 - alpha_wm) * z + alpha_wm * torch.sigmoid(k_wm * (z - theta_wm))

    @torch.no_grad()
    def wm_update_slot(
        self,
        slot: int,
        u_clear: float,
        u_write: float,
        u_maint: float,
        q_in: torch.Tensor | None = None,
        x_char: torch.Tensor | None = None,
        prov: ProvenanceTuple | None = None,
    ) -> dict[str, Any]:
        """Execute strict priority CLEAR > WRITE > MAINTAIN + neutral rho_neutral=0.80."""
        g_clear = float(1.0 / (1.0 + math.exp(-6.0 * (u_clear - 0.5))))
        # Softmax over (write, maint)
        bw = 4.0 * u_write
        bm = 4.0 * u_maint
        m_b = max(bw, bm)
        ew = math.exp(bw - m_b)
        em = math.exp(bm - m_b)
        gw_raw = ew / (ew + em)
        gm_raw = em / (ew + em)
        g_write = (1.0 - g_clear) * gw_raw
        g_maint = (1.0 - g_clear) * gm_raw

        # Hard mutual-exclusion winner decision (BIO-0023 #2)
        if g_clear > 0.5:
            mode = "clear"
            rho = self.cfg.rho_clear
            self.wm_z[slot] = 0.0
            self.wm_q[slot].zero_()
            self.wm_prov[slot] = ProvenanceTuple(0.0, 0.0, "NONE")
        elif g_write > 0.5 and q_in is not None:
            mode = "write"
            rho = self.cfg.rho_clear
            qn = q_in / (torch.norm(q_in) + 1e-8)
            self.wm_z[slot] = 1.0
            self.wm_q[slot] = qn
            self.wm_last_read[slot] = self.frame_cursor
            self.wm_prov[slot] = prov if prov is not None else ProvenanceTuple(0.85, 1.0, "WM_ONLY")
        elif g_maint > 0.5:
            mode = "maint"
            rho = self.cfg.rho_hold
            z_next = self.bistable_step(self.wm_z[slot], self.cfg.alpha_wm, self.cfg.k_wm, self.cfg.theta_wm)
            self.wm_z[slot] = z_next
            norm = float(torch.norm(self.wm_q[slot]).item())
            if norm > 1e-6:
                self.wm_q[slot] = (self.wm_q[slot] / norm) * z_next
        else:
            # Explicit neutral decay when ALL three gates <= 0.5 (BIO-0023 #2)
            mode = "neutral"
            rho = self.cfg.rho_neutral
            self.wm_z[slot] = self.wm_z[slot] * 0.90
            norm = float(torch.norm(self.wm_q[slot]).item())
            if norm > 1e-6:
                self.wm_q[slot] = (self.wm_q[slot] / norm) * self.wm_z[slot]

        self.wm_last_gate_state[slot] = mode
        if x_char is not None:
            w_pulse = 1.0 if mode == "write" else 0.0
            self.wm_e_gate[slot] = rho * self.wm_e_gate[slot] + w_pulse * x_char
        else:
            self.wm_e_gate[slot] = rho * self.wm_e_gate[slot]

        return {
            "slot": slot,
            "mode": mode,
            "g_clear": round(g_clear, 4),
            "g_write": round(g_write, 4),
            "g_maint": round(g_maint, 4),
            "rho": rho,
            "z": float(self.wm_z[slot].item()),
        }

    @torch.no_grad()
    def wm_latch_with_dedup(
        self,
        q_in: torch.Tensor,
        prov: ProvenanceTuple,
        allow_overwrite: bool = True,
    ) -> tuple[int, bool]:
        """Latch vector into WM with lateral dedup inhibition (P0-5 empirical hypothesis!).

        Returns (slot_index, was_dedup_refreshed).
        """
        qn = q_in / (torch.norm(q_in) + 1e-8)
        best_sim = -1.0
        best_slot = -1
        empty_slot = -1
        oldest_slot = 0
        oldest_t = int(self.wm_last_read[0].item())

        for s in range(self.cfg.n_wm_slots):
            zs = float(self.wm_z[s].item())
            if zs > 0.5:
                qs = self.wm_q[s] / (torch.norm(self.wm_q[s]) + 1e-8)
                sim = float(torch.dot(qn, qs).item())
                if sim > best_sim:
                    best_sim = sim
                    best_slot = s
                if int(self.wm_last_read[s].item()) < oldest_t:
                    oldest_t = int(self.wm_last_read[s].item())
                    oldest_slot = s
            elif empty_slot == -1:
                empty_slot = s

        # Lateral dedup inhibition blocks writing a duplicate into a fresh slot
        if best_slot != -1 and best_sim >= self.cfg.theta_dup:
            self.wm_update_slot(best_slot, u_clear=-2.0, u_write=-2.0, u_maint=3.0)
            self.wm_last_read[best_slot] = self.frame_cursor
            self.wm_dup_blocked_count += 1
            return best_slot, True

        target = empty_slot if empty_slot != -1 else (oldest_slot if allow_overwrite else -1)
        if target == -1:
            return -1, False
        self.wm_update_slot(target, u_clear=-2.0, u_write=3.5, u_maint=-2.0, q_in=qn, prov=prov)
        return target, False

    def wm_dual_branch_score(self, slot_features: list[torch.Tensor]) -> tuple[float, bool]:
        """Dedicated 1-to-1 slot s -> branch b=s NMDA saturation sum (P0-5 hypothesis)."""
        total = 0.0
        for s in range(min(self.cfg.n_wm_slots, len(slot_features))):
            u_b = float(slot_features[s].clamp(min=0.0).sum().item())
            total += math.tanh(self.cfg.kappa_nmda * u_b)
        return total, (total >= self.cfg.theta_dual)

    def wm_maintain_all(self) -> None:
        for s in range(self.cfg.n_wm_slots):
            if float(self.wm_z[s].item()) > 0.5:
                self.wm_update_slot(s, u_clear=-2.0, u_write=-2.0, u_maint=3.0)

    def wm_read_latest_slot(self) -> tuple[int, torch.Tensor | None]:
        best_s = -1
        best_t = -1
        for s in range(self.cfg.n_wm_slots):
            if float(self.wm_z[s].item()) > 0.5:
                ts = int(self.wm_last_read[s].item())
                if ts > best_t:
                    best_t = ts
                    best_s = s
        if best_s == -1:
            return -1, None
        return best_s, self.wm_q[best_s]

    # ------------------------------------------------------------------
    # Purely Statistical Character / Word-Trace Encoding (ZERO word lists!)
    # ------------------------------------------------------------------
    def _encode_word_vec(self, word_ids: list[int]) -> torch.Tensor:
        """Accumulate leaky positional character spike trace for one raw whitespace-delimited span."""
        acc = torch.zeros(self.cfg.wm_slot_dim, dtype=torch.float32, device=self.device)
        decay = 0.88
        in_tbl = self.codec.in_table(self.device)
        for pos, tid in enumerate(word_ids):
            sp = in_tbl[tid]
            proj = torch.mv(self.word_proj, sp)
            # Position phase shift via cyclic roll breaks anagram collisions (e.g. cat vs act)
            shifted = torch.roll(proj, shifts=pos % self.cfg.wm_slot_dim, dims=0)
            acc = decay * acc + shifted
        return acc / (torch.norm(acc) + 1e-8)

    def _split_raw_spans(self, token_ids: list[int]) -> list[list[int]]:
        """Split raw token stream using physical whitespace & punctuation boundaries only (BIO-0023)."""
        spans: list[list[int]] = []
        cur: list[int] = []
        for tid in token_ids:
            if self.codec.is_boundary_char(tid):
                if cur:
                    spans.append(cur)
                    cur = []
            else:
                cur.append(tid)
        if cur:
            spans.append(cur)
        return spans

    def _word_novelty(self, w_vec: torch.Tensor) -> float:
        """Purely experiential surprise: 1 - max familiarity frequency across experienced stream."""
        if not self.word_fam_keys:
            return 1.0
        best_sim = 0.0
        best_idx = -1
        for i, kv in enumerate(self.word_fam_keys):
            sim = float(torch.dot(w_vec, kv).item())
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_sim >= 0.90 and best_idx >= 0:
            cnt = self.word_fam_counts[best_idx]
            return 1.0 / (1.0 + 0.5 * cnt)
        return 1.0

    def _observe_word_familiarity(self, w_vec: torch.Tensor) -> None:
        for i, kv in enumerate(self.word_fam_keys):
            if float(torch.dot(w_vec, kv).item()) >= 0.90:
                self.word_fam_counts[i] += 1.0
                return
        if len(self.word_fam_keys) < 512:
            self.word_fam_keys.append(w_vec.detach().clone())
            self.word_fam_counts.append(1.0)

    def _extract_operator_and_entity(
        self,
        token_ids: list[int],
        observe_fam: bool = False,
        allow_pronoun: bool = True,
        mask_positions: set[int] | None = None,
    ) -> dict[str, Any]:
        """Compute purely neural (entity_vec, op_vec, spans, pronoun_hit, recency_hit) via local stats."""
        spans = self._split_raw_spans(token_ids)
        if not spans:
            z_op = torch.zeros(self.op_dim, dtype=torch.float32, device=self.device)
            return {"spans": [], "span_vecs": [], "entity_vecs": [], "entity_indices": [], "op_vec": z_op, "pronoun_hit": False, "recency_hit": False}

        span_vecs = [self._encode_word_vec(sp) for sp in spans]
        novelties = [self._word_novelty(sv) for sv in span_vecs]

        # Detect learned pronoun & recency neural triggers (from seen-entity interactions ONLY!)
        pronoun_hit = False
        recency_hit = False
        if allow_pronoun and self.pronoun_trained:
            for sv in span_vecs:
                if float(torch.dot(sv, self.pronoun_trace_w).item()) >= 0.78:
                    pronoun_hit = True
                    break
        if self.recency_trained:
            for sv in span_vecs:
                if float(torch.dot(sv, self.recency_word_w).item()) >= 0.78:
                    recency_hit = True
                    break

        max_nov = max(novelties)
        ent_indices: list[int] = []
        for idx, (sv, nov) in enumerate(zip(span_vecs, novelties)):
            if nov >= max(0.35, 0.75 * max_nov):
                if self.pronoun_trained and float(torch.dot(sv, self.pronoun_trace_w).item()) >= 0.78:
                    continue
                if self.recency_trained and float(torch.dot(sv, self.recency_word_w).item()) >= 0.78:
                    continue
                ent_indices.append(idx)

        # Build slow template operator trace; mask varying slot positions & high-surprise tokens
        in_tbl = self.codec.in_table(self.device)
        op_acc = torch.zeros(self.op_dim, dtype=torch.float32, device=self.device)
        for s_idx, (sp, sv) in enumerate(zip(spans, span_vecs)):
            is_special = (
                (self.pronoun_trained and float(torch.dot(sv, self.pronoun_trace_w).item()) >= 0.78)
                or (self.recency_trained and float(torch.dot(sv, self.recency_word_w).item()) >= 0.78)
            )
            explicitly_masked = (mask_positions is not None) and (s_idx in mask_positions)
            if explicitly_masked or (novelties[s_idx] >= 0.55 and not is_special):
                slot_marker = torch.roll(torch.mv(self.op_proj, in_tbl[self.codec.sep_id]), shifts=(s_idx * 31) % self.op_dim)
                slot_marker = (slot_marker / (torch.norm(slot_marker) + 1e-8)) * 0.15
                op_acc = op_acc + slot_marker
            else:
                word_op = torch.zeros(self.op_dim, dtype=torch.float32, device=self.device)
                for p, tid in enumerate(sp):
                    proj = torch.roll(torch.mv(self.op_proj, in_tbl[tid]), shifts=(p * 7) % self.op_dim)
                    word_op = 0.88 * word_op + proj
                word_op = word_op / (torch.norm(word_op) + 1e-8)
                # Orthogonal positional slot shift separates distinct templates cleanly (zero keywords!)
                op_acc = op_acc + torch.roll(word_op, shifts=(s_idx * 37) % self.op_dim)

        # Include terminal punctuation cue at modest weight (physical char channel)
        for tid in reversed(token_ids):
            if tid not in (self.codec.space_id, self.codec.eos_id, self.codec.pad_id):
                p_vec = torch.mv(self.op_proj, in_tbl[tid])
                op_acc = op_acc + (p_vec / (torch.norm(p_vec) + 1e-8)) * 0.25
                break
        op_vec = op_acc / (torch.norm(op_acc) + 1e-8)

        if observe_fam:
            for sv in span_vecs:
                self._observe_word_familiarity(sv)

        return {
            "spans": spans,
            "span_vecs": span_vecs,
            "novelties": novelties,
            "entity_indices": ent_indices,
            "entity_vecs": [span_vecs[i] for i in ent_indices],
            "op_vec": op_vec,
            "pronoun_hit": pronoun_hit,
            "recency_hit": recency_hit,
        }

    # ------------------------------------------------------------------
    # Synaptic Sequence Matrix Write/Read (ZERO `slot_texts`!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _train_seq_matrix(self, target_mat: torch.Tensor, text: str, lr: float = 1.0) -> None:
        """One-shot / delta-rule write of char sequence into FP32 synaptic matrix [pos_dim, V]."""
        ids = self.codec.encode_ids(text, add_bos=False, add_eos=True)
        for pos, tid in enumerate(ids[: self.cfg.max_gen_len]):
            phi = self.pos_basis[pos]
            t_vec = torch.zeros(self.codec.vocab_size, dtype=torch.float32, device=self.device)
            t_vec[tid] = 1.0
            pred = torch.mv(target_mat.T, phi)
            err = t_vec - pred
            target_mat += lr * torch.outer(phi, err)

    @torch.no_grad()
    def _read_seq_matrix_autoregressive(
        self,
        seq_mat: torch.Tensor,
        max_len: int | None = None,
        min_score: float = 0.35,
    ) -> tuple[str, list[int], str]:
        """Pure neural autoregressive loopback P_char_out -> P_char_in using synaptic matrix."""
        limit = self.cfg.max_gen_len if max_len is None else max_len
        out_ids: list[int] = []
        stop_reason = "hard_cutoff"
        prev_char = self.codec.bos_id
        in_tbl = self.codec.in_table(self.device)
        ahp_pen = torch.zeros(self.codec.vocab_size, dtype=torch.float32, device=self.device)

        for pos in range(limit):
            # Feed previous emitted char back through P_char_in (real loopback!)
            c_spk = in_tbl[prev_char]
            ext = torch.zeros(self.n_neurons, dtype=torch.float32, device=self.device)
            ext[self.sl_char_in] = c_spk * 0.8
            phi = self.pos_basis[pos]
            logits = torch.mv(seq_mat.T, phi) - 0.15 * ahp_pen
            # Inject readout drive into P_char_out population and run 2 quick ticks
            ext[self.sl_char_out.start : self.sl_char_out.start + self.codec.vocab_size] = torch.clamp(logits, min=0.0) * 1.4
            self.step_one_tick(ext_current=ext)

            best_id, s1, _ = self.codec.decode_output_activity(logits)
            if s1 < min_score:
                stop_reason = "ahp_exhausted"
                break
            if best_id == self.codec.eos_id:
                stop_reason = "eos"
                break
            if best_id == self.codec.refuse_id:
                stop_reason = "refusal"
                break
            out_ids.append(best_id)
            prev_char = best_id
            # Mild AHP prevents degenerate single-char self-loops
            ahp_pen = 0.5 * ahp_pen
            ahp_pen[best_id] += 0.2

        return self.codec.decode_ids(out_ids, stop_at_eos=True), out_ids, stop_reason

    # ------------------------------------------------------------------
    # Seen-Entity Interactive Training (ZERO hardcoded words!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def learn_familiarity_corpus(self, sentences: list[str], step_every: int = 32) -> None:
        """Let background frequency familiarity emerge from raw experienced English sentences."""
        for idx, s in enumerate(sentences):
            ids = self.codec.encode_ids(s)
            spans = self._split_raw_spans(ids)
            for sp in spans:
                sv = self._encode_word_vec(sp)
                self._observe_word_familiarity(sv)
            if ids and (idx % max(1, step_every) == 0):
                t_in = self.codec.encode_char_spike(ids[0], self.device)
                self.step_one_frame(char_input=t_in, provenance=Provenance.USER_ASSERTION)

    @torch.no_grad()
    def train_operator_alignment(
        self,
        statement: str,
        question: str,
        answer_text: str,
        answer_kind: int = 1,
        pronoun_surface: str | None = None,
        recency_surface: str | None = None,
        correction_stmt: bool = False,
        entity_surface: str | None = None,
    ) -> int:
        """Learn query->statement operator alignment, answer span weights & prefix purely from seen pair.

        answer_kind:
          1 = retrieve statement span
          2 = refuse (learn refusal attractor from answer_text)
          3 = ack (learn correction ack attractor from answer_text)
          4 = comp_common (learn shared-attribute frame prefix/conj/suffix from answer_text)
          5 = comp_same (learn same-attr answer)
          6 = comp_diff (learn diff-attr answer)
          7 = comp_which (learn entity-selection answer)
        """
        s_ids = self.codec.encode_ids(statement)
        q_ids = self.codec.encode_ids(question)
        s_raw = self._split_raw_spans(s_ids)
        q_raw = self._split_raw_spans(q_ids)
        # Discover varying slot positions purely via span contrast (ZERO keywords!):
        # - In statement: trailing value span is always a varying value slot; any non-final
        #   span that also appears inside the question (excluding index 0) or appears rare is masked.
        s_mask: set[int] = set()
        q_mask: set[int] = set()
        if s_raw:
            s_mask.add(len(s_raw) - 1)
            q_set = {tuple(x) for x in q_raw}
            ent_ids = tuple(self.codec.encode_ids(entity_surface)) if entity_surface else None
            if answer_kind in (1, 2, 3, 4, 5, 6, 7):
                for si in range(1, len(s_raw) - 1):
                    if ent_ids is not None and tuple(s_raw[si]) == ent_ids:
                        s_mask.add(si)
                        for qi, qsp in enumerate(q_raw):
                            if qsp == s_raw[si]:
                                q_mask.add(qi)
                    elif ent_ids is None and si == 1:
                        s_mask.add(si)
                        for qi, qsp in enumerate(q_raw):
                            if qsp == s_raw[si]:
                                q_mask.add(qi)
                if answer_kind == 7 and q_raw:
                    q_mask.add(len(q_raw) - 1)
        s_info = self._extract_operator_and_entity(s_ids, observe_fam=False, allow_pronoun=False, mask_positions=s_mask)
        q_info = self._extract_operator_and_entity(q_ids, observe_fam=False, allow_pronoun=False, mask_positions=q_mask)

        if pronoun_surface is not None:
            p_vec = self._encode_word_vec(self.codec.encode_ids(pronoun_surface))
            self.pronoun_trace_w = p_vec
            self.pronoun_trained = True

        if recency_surface is not None:
            r_vec = self._encode_word_vec(self.codec.encode_ids(recency_surface))
            self.recency_word_w = r_vec
            self.recency_trained = True

        if correction_stmt:
            ck = s_info["op_vec"].detach().clone()
            self.corr_op_keys.append(ck)
            # Resolve target kind=1 operator slot & canonical statement cluster purely from paired question vector!
            tgt_slot = -1
            tgt_sim = -1.0
            for i in range(self.op_attr_count):
                if int(self.op_attr_kind[i].item()) != 1:
                    continue
                sim_q = float(torch.dot(q_info["op_vec"], self.op_q_keys[i]).item())
                if sim_q > tgt_sim:
                    tgt_sim = sim_q
                    tgt_slot = i
            tgt_cid = int(self.op_slot_to_s_cluster[tgt_slot].item()) if tgt_slot >= 0 else -1
            self.corr_op_routes.append((ck, tgt_slot, tgt_cid))

        if answer_kind == 2:
            self._train_seq_matrix(self.w_refuse_seq, answer_text, lr=0.8)
            self.refuse_trained = True
        elif answer_kind == 3:
            self._train_seq_matrix(self.w_ack_seq, answer_text, lr=0.8)
            self.ack_trained = True
        elif answer_kind == 5:
            self._train_seq_matrix(self.w_comp_same_seq, answer_text, lr=0.8)
            self.comp_trained = True
        elif answer_kind == 6:
            self._train_seq_matrix(self.w_comp_diff_seq, answer_text, lr=0.8)
            self.comp_trained = True

        # Store or reinforce neural operator attractor slot
        q_key = q_info["op_vec"]
        s_key = s_info["op_vec"]
        slot = -1
        best_sim = -1.0
        for i in range(self.op_attr_count):
            sim = float(torch.dot(q_key, self.op_q_keys[i]).item())
            if sim > best_sim and int(self.op_attr_kind[i].item()) == answer_kind:
                best_sim = sim
                slot = i
        # Position-invariant mean of non-masked question word traces (for cross-syntax attribute matching)
        q_bow = torch.zeros(self.cfg.wm_slot_dim, dtype=torch.float32, device=self.device)
        for qi, sv in enumerate(q_info["span_vecs"]):
            if qi not in q_mask and q_info["novelties"][qi] < 0.55:
                q_bow = q_bow + sv
        if float(torch.norm(q_bow).item()) > 1e-8:
            q_bow = q_bow / torch.norm(q_bow)

        if best_sim < 0.88 or slot == -1:
            if self.op_attr_count >= self.max_op_attractors:
                return -1
            slot = self.op_attr_count
            self.op_attr_count += 1
            self.op_q_keys[slot] = q_key
            self.op_q_bow[slot] = q_bow
            self.op_s_keys[slot] = s_key
            self.op_attr_kind[slot] = answer_kind
        else:
            # Exponentially blend aligned prototypes via local delta
            self.op_q_keys[slot] = (0.7 * self.op_q_keys[slot] + 0.3 * q_key)
            self.op_q_keys[slot] /= (torch.norm(self.op_q_keys[slot]) + 1e-8)
            self.op_q_bow[slot] = (0.7 * self.op_q_bow[slot] + 0.3 * q_bow)
            if float(torch.norm(self.op_q_bow[slot]).item()) > 1e-8:
                self.op_q_bow[slot] /= torch.norm(self.op_q_bow[slot])
            self.op_s_keys[slot] = (0.7 * self.op_s_keys[slot] + 0.3 * s_key)
            self.op_s_keys[slot] /= (torch.norm(self.op_s_keys[slot]) + 1e-8)

        # Assign/merge canonical statement-template cluster (delta-rule decorrelates close templates!)
        s_cid = -1
        if answer_kind == 1:
            best_sc_sim = -1.0
            for ci in range(self.s_cluster_count):
                csim = float(torch.dot(s_key, self.s_cluster_keys[ci]).item())
                if csim > best_sc_sim:
                    best_sc_sim = csim
                    s_cid = ci
            if best_sc_sim < 0.94 or s_cid == -1:
                if self.s_cluster_count < self.max_op_attractors:
                    s_cid = self.s_cluster_count
                    self.s_cluster_count += 1
                    self.s_cluster_keys[s_cid] = s_key
            self.op_slot_to_s_cluster[slot] = s_cid
            # Record learned entity span position per operator slot for familiar-entity fallback (BIO-0017!)
            if s_mask:
                cand_s = [p for p in sorted(s_mask) if p < len(s_raw) - 1]
                if cand_s:
                    self.op_ent_pos_s[slot] = cand_s[0]
            if q_mask:
                self.op_ent_pos_q[slot] = min(q_mask)
            # Multi-step local Widrow-Hoff delta update across ALL clusters (no catastrophic forgetting!)
            for _ in range(16):
                for ci in range(self.s_cluster_count):
                    ck = self.s_cluster_keys[ci]
                    tgt_sc = torch.zeros(self.max_op_attractors, dtype=torch.float32, device=self.device)
                    tgt_sc[ci] = 1.0
                    pred_sc = torch.mv(self.w_s_cls, ck)
                    self.w_s_cls += 0.35 * torch.outer(tgt_sc - pred_sc, ck)

        # Learn answer span extraction weights relative to statement spans (ZERO keywords!)
        if answer_kind == 1 and s_info["spans"]:
            ans_spans = self._split_raw_spans(self.codec.encode_ids(answer_text))
            if ans_spans:
                # Find which span positions of the statement match the answer tail via raw char overlap
                ans_tail = ans_spans[-1]
                for idx, ssp in enumerate(s_info["spans"]):
                    if idx < 16 and ssp == ans_tail:
                        self.op_span_weights[slot, idx] += 1.0
                # Also learn leading prefix characters that precede the answer span (e.g. "A ", "In ", "")
                tail_str = self.codec.decode_ids(ans_tail)
                pos_found = answer_text.rfind(tail_str)
                if pos_found > 0:
                    prefix_str = answer_text[:pos_found]
                    self._train_seq_matrix(self.op_prefix_mat[slot], prefix_str, lr=0.7)
                    self.op_prefix_len[slot] = max(int(self.op_prefix_len[slot].item()), len(prefix_str))
        elif answer_kind == 4:
            # Learn compositional prefix/conj/suffix purely from seen-entity example answer (ZERO hardcoded literals!)
            ans_spans = self._split_raw_spans(self.codec.encode_ids(answer_text))
            s_spans = s_info["spans"]
            if ans_spans and s_spans:
                last_s = self.codec.decode_ids(s_spans[-1])
                idx_p = answer_text.find(last_s)
                if idx_p >= 0:
                    self._train_seq_matrix(self.w_comp_prefix_seq, answer_text[:idx_p], lr=0.8)
                    tail_after = answer_text[idx_p + len(last_s):]
                    # If example contains a second value token separated by conjunction, learn conjunction directly!
                    tail_spans = self._split_raw_spans(self.codec.encode_ids(tail_after))
                    if len(tail_spans) >= 2:
                        second_tok = self.codec.decode_ids(tail_spans[-1])
                        idx_c = tail_after.rfind(second_tok)
                        if idx_c > 0:
                            self._train_seq_matrix(self.w_comp_conj_seq, tail_after[:idx_c], lr=0.8)
                            self._train_seq_matrix(self.w_comp_suffix_seq, tail_after[idx_c + len(second_tok):], lr=0.8)
                    else:
                        self._train_seq_matrix(self.w_comp_suffix_seq, tail_after, lr=0.8)

        # Update local apical alignment matrix W_align via Hebbian/delta rule
        err_al = s_key - torch.mv(self.w_op_align, q_key)
        self.w_op_align += 0.08 * torch.outer(err_al, q_key)
        return slot

    # ------------------------------------------------------------------
    # Unified Online Dialogue / Assertion / Question / Correction API
    # ------------------------------------------------------------------
    def _match_statement_op_slot(self, s_op: torch.Tensor) -> tuple[int, float]:
        if self.s_cluster_count == 0:
            return -1, -1.0
        scores = torch.mv(self.w_s_cls[: self.s_cluster_count], s_op)
        best_cid = int(torch.argmax(scores).item())
        best_sc = float(scores[best_cid].item())
        # Map canonical statement cluster back to a representative kind=1 operator slot
        for i in range(self.op_attr_count):
            if int(self.op_attr_kind[i].item()) == 1 and int(self.op_slot_to_s_cluster[i].item()) == best_cid:
                return i, best_sc
        return -1, best_sc

    def _predict_s_cluster(self, s_op: torch.Tensor) -> tuple[int, float]:
        if self.s_cluster_count == 0:
            return -1, -1.0
        scores = torch.mv(self.w_s_cls[: self.s_cluster_count], s_op)
        best_cid = int(torch.argmax(scores).item())
        return best_cid, float(scores[best_cid].item())

    def _is_correction_op(self, s_op: torch.Tensor) -> bool:
        for ck in self.corr_op_keys:
            if float(torch.dot(s_op, ck).item()) >= 0.78:
                return True
        return False

    def _match_correction_route(self, s_op: torch.Tensor) -> tuple[bool, int, int]:
        best_sim = -1.0
        best_slot = -1
        best_cid = -1
        for ck, t_slot, t_cid in self.corr_op_routes:
            sim = float(torch.dot(s_op, ck).item())
            if sim > best_sim:
                best_sim = sim
                best_slot = t_slot
                best_cid = t_cid
        if best_sim >= 0.78:
            return True, best_slot, best_cid
        return False, -1, -1

    @torch.no_grad()
    def ingest_statement(
        self,
        text: str,
        provenance: Provenance = Provenance.USER_ASSERTION,
        explicit_answer_span: str | None = None,
        explicit_attr_op_slot: int | None = None,
    ) -> dict[str, Any]:
        """Process one English assertion through the unified substrate (ZERO `slot_texts`!)."""
        policy = PROVENANCE_MATRIX[provenance]
        ids = self.codec.encode_ids(text)
        raw_spans = self._split_raw_spans(ids)
        stmt_mask = {len(raw_spans) - 1} if raw_spans else set()
        info = self._extract_operator_and_entity(ids, observe_fam=False, allow_pronoun=True, mask_positions=stmt_mask)

        # Step real character spikes through UnifiedBioSubstrate (1 composite frame per utterance)
        if ids:
            in_tbl = self.codec.in_table(self.device)
            spk_avg = in_tbl[torch.tensor(ids[:24], dtype=torch.long, device=self.device)].mean(dim=0)
            spk_avg = torch.clamp(spk_avg * 2.0, 0.0, 1.0)
            self.step_one_frame(char_input=spk_avg, provenance=provenance)

        is_corr, corr_slot, corr_cid = self._match_correction_route(info["op_vec"])
        matched_stmt_slot, _ = self._match_statement_op_slot(info["op_vec"])
        ent_pos_used = -1

        # Resolve entity vector via pronoun read-gate OR novel entity OR learned familiar-entity position!
        ent_vec: torch.Tensor | None = None
        wm_slot = -1
        was_dedup = False
        if info["pronoun_hit"] and not info["entity_vecs"]:
            wm_slot, ent_vec = self.wm_read_latest_slot()
        elif info["pronoun_hit"] and is_corr:
            wm_slot, ent_vec = self.wm_read_latest_slot()
        elif info["entity_vecs"]:
            ent_vec = info["entity_vecs"][0]
            ent_pos_used = info["entity_indices"][0]
            wm_prov = ProvenanceTuple(policy.src_rel_cap, 1.0, policy.write_perm)
            wm_slot, was_dedup = self.wm_latch_with_dedup(ent_vec, wm_prov)
        elif not is_corr and matched_stmt_slot >= 0 and int(self.op_ent_pos_s[matched_stmt_slot].item()) >= 0:
            # Familiar entity fallback (e.g. "apple") via learned statement entity position
            epos = int(self.op_ent_pos_s[matched_stmt_slot].item())
            if epos < len(info["span_vecs"]):
                ent_vec = info["span_vecs"][epos]
                ent_pos_used = epos
                wm_prov = ProvenanceTuple(policy.src_rel_cap, 1.0, policy.write_perm)
                wm_slot, was_dedup = self.wm_latch_with_dedup(ent_vec, wm_prov)
        else:
            wm_slot, ent_vec = self.wm_read_latest_slot()

        # Respect provenance policy: QUESTION / QUOTE / HYPOTHESIS / IMAGINED / EVAL NEVER write EP facts!
        if policy.write_perm != "FACT_PROMOTABLE" or ent_vec is None:
            return {
                "stored": False,
                "reason": f"write_perm={policy.write_perm}",
                "wm_slot": wm_slot,
                "was_dedup": was_dedup,
                "engram_id": -1,
            }

        # Determine aligned operator slot & attribute span
        if explicit_attr_op_slot is not None:
            op_slot = explicit_attr_op_slot
        elif is_corr:
            op_slot = corr_slot if corr_slot >= 0 else self._infer_correction_target_op_slot(ent_vec, info)
        else:
            op_slot = matched_stmt_slot

        # Extract answer text transiently solely to train local FP32 synaptic matrix `ep_seq_w`
        # (NEVER stored as string anywhere in substrate!)
        if explicit_answer_span is not None:
            ans_str = explicit_answer_span
            attr_word_vec = self._encode_word_vec(self.codec.encode_ids(ans_str.strip(" .")))
        else:
            ans_str, attr_word_vec = self._extract_answer_for_synaptic_write(text, info, op_slot)

        # Allocate circular episodic engram slot
        eid = self.ep_write_cursor % self.cfg.max_ep_slots
        self.ep_write_cursor += 1
        self.ep_event_clock += 1

        # If correction, write inhibitory suppression link onto conflicting prior engram(s)
        # sharing the same entity & target statement cluster (leaving ALL other attributes untouched!)
        suppressed_ids: list[int] = []
        target_cid = corr_cid if (is_corr and corr_cid >= 0) else (int(self.op_slot_to_s_cluster[op_slot].item()) if op_slot >= 0 else -1)
        if is_corr and op_slot >= 0:
            en = ent_vec / (torch.norm(ent_vec) + 1e-8)
            active_ids = torch.nonzero(self.ep_active, as_tuple=False).squeeze(-1)
            for oid_t in active_ids:
                oid = int(oid_t.item())
                if oid == eid:
                    continue
                if float(torch.dot(self.ep_key_ent[oid], en).item()) < 0.80:
                    continue
                oid_cid, _ = self._predict_s_cluster(self.ep_key_op[oid])
                if int(self.ep_attr_op_slot[oid].item()) == op_slot or (target_cid >= 0 and oid_cid == target_cid):
                    self.ep_suppressed_by[oid] = eid
                    suppressed_ids.append(oid)
            self.ep_correction_count += 1

        # Store ONLY continuous FP32 neural weights (ZERO string buffers!)
        self.ep_active[eid] = True
        self.ep_mature[eid] = False
        self.ep_key_ent[eid] = ent_vec / (torch.norm(ent_vec) + 1e-8)
        # For correction statements, align ep_key_op with the target attribute's statement operator key!
        if is_corr and op_slot >= 0:
            self.ep_key_op[eid] = self.op_s_keys[op_slot] / (torch.norm(self.op_s_keys[op_slot]) + 1e-8)
        else:
            self.ep_key_op[eid] = info["op_vec"] / (torch.norm(info["op_vec"]) + 1e-8)
        self.ep_ctx_sig[eid] = self.ep_key_op[eid]
        self.ep_seq_w[eid].zero_()
        self._train_seq_matrix(self.ep_seq_w[eid], ans_str, lr=1.0)
        # Also write entity surface neural sequence for U4 "Which one is ...?" readout (still pure FP32 weights!)
        self.ep_ent_seq_w[eid].zero_()
        if ent_pos_used >= 0 and ent_pos_used < len(info["spans"]):
            ent_surface = self.codec.decode_ids(info["spans"][ent_pos_used])
            self._train_seq_matrix(self.ep_ent_seq_w[eid], ent_surface + ".", lr=1.0)
        elif wm_slot >= 0:
            # Copy previous active engram's entity readout matrix if referring by pronoun
            active_ids = torch.nonzero(self.ep_active, as_tuple=False).squeeze(-1)
            for oid_t in active_ids:
                oid = int(oid_t.item())
                if oid != eid and float(torch.dot(self.ep_key_ent[oid], self.ep_key_ent[eid]).item()) >= 0.85:
                    self.ep_ent_seq_w[eid].copy_(self.ep_ent_seq_w[oid])
                    break

        self.ep_span_attr_vec[eid] = attr_word_vec
        self.ep_attr_op_slot[eid] = op_slot
        self.ep_src_rel[eid] = policy.src_rel_cap
        self.ep_infer_conf[eid] = 1.0
        self.ep_timestamp[eid] = self.ep_event_clock
        self.ep_p_prot[eid] = 1.0
        self.ep_suppressed_by[eid] = -1
        self.version_id += 1

        ack_text = ""
        if is_corr and self.ack_trained:
            ack_text, _, _ = self._read_seq_matrix_autoregressive(self.w_ack_seq)

        return {
            "stored": True,
            "engram_id": eid,
            "op_slot": op_slot,
            "wm_slot": wm_slot,
            "was_dedup": was_dedup,
            "is_correction": is_corr,
            "suppressed_ids": suppressed_ids,
            "ack_text": ack_text,
        }

    def _infer_correction_target_op_slot(self, ent_vec: torch.Tensor, info: dict[str, Any]) -> int:
        """Purely neural match of correction statement to existing attribute engram via shared answer value space."""
        en = ent_vec / (torch.norm(ent_vec) + 1e-8)
        # First check existing active engrams for this entity whose op_slot corresponds to attribute-like short span
        if info["spans"]:
            new_val_vec = info["span_vecs"][-1]
        else:
            new_val_vec = torch.zeros(self.cfg.wm_slot_dim, dtype=torch.float32, device=self.device)
        # Compare new answer value against learned attribute centroids in active engrams
        best_slot = -1
        best_score = -1.0
        active_ids = torch.nonzero(self.ep_active, as_tuple=False).squeeze(-1)
        # Collect candidate op_slots already taught for this entity
        ent_slots: list[int] = []
        for oid_t in active_ids:
            oid = int(oid_t.item())
            if float(torch.dot(self.ep_key_ent[oid], en).item()) >= 0.80:
                oslot = int(self.ep_attr_op_slot[oid].item())
                if oslot >= 0 and oslot not in ent_slots:
                    ent_slots.append(oslot)
        for oslot in ent_slots:
            # Find similarity between `new_val_vec` and ANY previously seen value under `oslot`
            sim_max = -1.0
            for oid_t in active_ids:
                oid = int(oid_t.item())
                if int(self.ep_attr_op_slot[oid].item()) == oslot:
                    s = float(torch.dot(new_val_vec, self.ep_span_attr_vec[oid]).item())
                    if s > sim_max:
                        sim_max = s
            if sim_max > best_score:
                best_score = sim_max
                best_slot = oslot
        if best_slot == -1 and ent_slots:
            best_slot = ent_slots[-1]
        return best_slot

    def _extract_answer_for_synaptic_write(
        self,
        text: str,
        info: dict[str, Any],
        op_slot: int,
    ) -> tuple[str, torch.Tensor]:
        """Extract answer phrase purely from learned `op_span_weights` + `op_prefix_mat`."""
        spans = info["spans"]
        if not spans:
            return ".", torch.zeros(self.cfg.wm_slot_dim, dtype=torch.float32, device=self.device)
        # Use learned span position weight; default to trailing span if slot untrained
        chosen_idx = len(spans) - 1
        if op_slot >= 0:
            w = self.op_span_weights[op_slot, : len(spans)]
            if float(w.max().item()) > 0.0:
                chosen_idx = int(torch.argmax(w).item())
        tail_str = self.codec.decode_ids(spans[chosen_idx])
        attr_vec = info["span_vecs"][chosen_idx]

        # Prepend learned prefix (generated autoregressively from `op_prefix_mat`, zero hardcoding!)
        prefix = ""
        if op_slot >= 0 and int(self.op_prefix_len[op_slot].item()) > 0:
            prefix, _, _ = self._read_seq_matrix_autoregressive(
                self.op_prefix_mat[op_slot],
                max_len=int(self.op_prefix_len[op_slot].item()) + 2,
                min_score=0.35,
            )
        # Capitalize first char if prefix is empty (pure casing convention)
        out = (prefix + tail_str + ".") if prefix else (tail_str[:1].upper() + tail_str[1:] + ".")
        return out, attr_vec

    def _compute_c_spec(self, active_scores: list[tuple[int, float]]) -> dict[int, float]:
        """P0-6 local specificity: key match sharpness × inverse competitive count."""
        n_ep = max(1, int(self.ep_active.sum().item()))
        n_match = max(1, len(active_scores))
        idf = min(1.0, max(0.0, math.log(1.0 + n_ep / (n_match + 1.0)) / math.log(1.0 + n_ep)))
        out: dict[int, float] = {}
        for eid, sim in active_scores:
            out[eid] = float(sim * (0.4 + 0.6 * idf))
        return out

    @torch.no_grad()
    def answer_question(
        self,
        question: str,
        provenance: Provenance = Provenance.USER_QUESTION,
        two_entity_hint: bool = False,
    ) -> GenerationResult:
        """Answer an English question via unified neural retrieval & autoregressive loopback."""
        ids = self.codec.encode_ids(question)
        info = self._extract_operator_and_entity(ids, observe_fam=False, allow_pronoun=True)

        # Match question operator vector against learned neural operator attractors
        q_op = info["op_vec"]
        best_op_slot = -1
        best_op_sim = -1.0
        best_kind = 0
        for i in range(self.op_attr_count):
            sim = float(torch.dot(q_op, self.op_q_keys[i]).item())
            if sim > best_op_sim:
                best_op_sim = sim
                best_op_slot = i
                best_kind = int(self.op_attr_kind[i].item())

        # Route compositional kinds (4=common, 5/6=same/diff, 7=which) when trained
        if best_op_sim >= self.cfg.theta_op_sim and best_kind in (4, 5, 6, 7):
            return self._answer_compositional(info, best_op_slot, best_op_sim, best_kind)

        # Resolve queried entity via explicit novel entity OR pronoun read OR learned familiar-entity position!
        q_ent: torch.Tensor | None = None
        if info["pronoun_hit"] and not info["entity_vecs"]:
            _, q_ent = self.wm_read_latest_slot()
        elif info["entity_vecs"]:
            q_ent = info["entity_vecs"][0]
            # Latch newly queried entity into WM if absent
            self.wm_latch_with_dedup(q_ent, ProvenanceTuple(0.0, 1.0, "WM_ONLY"))
        elif best_op_slot >= 0 and int(self.op_ent_pos_q[best_op_slot].item()) >= 0:
            qpos = int(self.op_ent_pos_q[best_op_slot].item())
            if qpos < len(info["span_vecs"]):
                q_ent = info["span_vecs"][qpos]
                self.wm_latch_with_dedup(q_ent, ProvenanceTuple(0.0, 1.0, "WM_ONLY"))
            else:
                _, q_ent = self.wm_read_latest_slot()
        else:
            _, q_ent = self.wm_read_latest_slot()

        # Unknown / low op_sim refusal attractor (NO hardcoded refusal text!)
        if q_ent is None or best_op_slot == -1 or best_op_sim < self.cfg.theta_op_sim or best_kind == 2:
            if self.refuse_trained:
                txt, tids, _ = self._read_seq_matrix_autoregressive(self.w_refuse_seq)
                return GenerationResult(
                    text=txt, token_ids=tids, stop_reason="refusal", autonomous_stop=True,
                    n_steps=len(tids), top_engram_id=-1, top_score=0.0, margin=0.0,
                    op_sim=max(0.0, best_op_sim),
                    provenance=ProvenanceTuple(0.0, 1.0, "WM_ONLY"),
                )
            return GenerationResult(
                text="", token_ids=[], stop_reason="ahp_exhausted", autonomous_stop=True,
                n_steps=0, top_engram_id=-1, top_score=0.0, margin=0.0,
                op_sim=max(0.0, best_op_sim),
                provenance=ProvenanceTuple(0.0, 1.0, "WM_ONLY"),
            )

        # Score active episodic engrams using learned delta-rule statement cluster alignment!
        qn = q_ent / (torch.norm(q_ent) + 1e-8)
        target_cid = int(self.op_slot_to_s_cluster[best_op_slot].item())
        active_ids = torch.nonzero(self.ep_active, as_tuple=False).squeeze(-1)
        hits: list[tuple[int, float]] = []
        for eid_t in active_ids:
            eid = int(eid_t.item())
            if eid in self.ep_eval_masked:
                continue
            sup = int(self.ep_suppressed_by[eid].item())
            if sup >= 0 and sup not in self.ep_eval_masked and bool(self.ep_active[sup].item()):
                continue
            ent_sim = float(torch.dot(qn, self.ep_key_ent[eid]).item())
            eid_cid, eid_sc = self._predict_s_cluster(self.ep_key_op[eid])
            ts_bonus = 1e-4 * float(self.ep_timestamp[eid].item())
            if ent_sim >= 0.65 and ((target_cid >= 0 and eid_cid == target_cid) or int(self.ep_attr_op_slot[eid].item()) == best_op_slot):
                hits.append((eid, ent_sim + 0.5 * max(0.0, eid_sc) + ts_bonus))

        if not hits:
            if self.refuse_trained:
                txt, tids, _ = self._read_seq_matrix_autoregressive(self.w_refuse_seq)
                return GenerationResult(
                    text=txt, token_ids=tids, stop_reason="refusal", autonomous_stop=True,
                    n_steps=len(tids), top_engram_id=-1, top_score=0.0, margin=0.0,
                    op_sim=best_op_sim, provenance=ProvenanceTuple(0.0, 1.0, "WM_ONLY"),
                )
            return GenerationResult(
                text="", token_ids=[], stop_reason="ahp_exhausted", autonomous_stop=True,
                n_steps=0, top_engram_id=-1, top_score=0.0, margin=0.0,
                op_sim=best_op_sim, provenance=ProvenanceTuple(0.0, 1.0, "WM_ONLY"),
            )

        hits.sort(key=lambda x: -x[1])
        c_spec = self._compute_c_spec(hits)
        top_eid, top_score = hits[0]
        second_score = hits[1][1] if len(hits) > 1 else 0.0
        margin = top_score - second_score

        if top_score < self.cfg.theta_ans:
            if self.refuse_trained:
                txt, tids, _ = self._read_seq_matrix_autoregressive(self.w_refuse_seq)
                return GenerationResult(
                    text=txt, token_ids=tids, stop_reason="refusal", autonomous_stop=True,
                    n_steps=len(tids), top_engram_id=top_eid, top_score=top_score, margin=margin,
                    op_sim=best_op_sim, provenance=ProvenanceTuple(0.0, 1.0, "WM_ONLY"),
                    all_engram_hits=hits,
                )

        # Autoregressive character-by-character generation from pure FP32 synaptic matrix!
        txt, tids, stop_r = self._read_seq_matrix_autoregressive(self.ep_seq_w[top_eid])
        rel = float(self.ep_src_rel[top_eid].item())
        conf = min(1.0, max(0.0, top_score * c_spec.get(top_eid, 1.0)))
        prov_out = ProvenanceTuple(rel, conf, "WM_ONLY")
        return GenerationResult(
            text=txt,
            token_ids=tids,
            stop_reason=stop_r,
            autonomous_stop=(stop_r in ("eos", "refusal", "ahp_exhausted")),
            n_steps=len(tids),
            top_engram_id=top_eid,
            top_score=round(top_score, 4),
            margin=round(margin, 4),
            op_sim=round(best_op_sim, 4),
            provenance=prov_out,
            all_engram_hits=hits[:5],
        )

    @torch.no_grad()
    def _answer_compositional(
        self,
        info: dict[str, Any],
        op_slot: int,
        op_sim: float,
        kind: int,
    ) -> GenerationResult:
        """Gate U4 compositional readout using P0-5 dual-slot saturation + AHP rotation."""
        # Collect up to 2 distinct entity vectors from question OR occupied WM slots
        ents: list[torch.Tensor] = []
        for ev in info["entity_vecs"]:
            if len(ents) == 0:
                ents.append(ev)
            else:
                if float(torch.dot(ev, ents[0]).item()) < self.cfg.theta_dup:
                    ents.append(ev)
            if len(ents) == 2:
                break
        if len(ents) < 2:
            # Pull remaining from distinct occupied WM slots
            for s in range(self.cfg.n_wm_slots):
                if float(self.wm_z[s].item()) > 0.5:
                    qs = self.wm_q[s] / (torch.norm(self.wm_q[s]) + 1e-8)
                    if all(float(torch.dot(qs, e).item()) < self.cfg.theta_dup for e in ents):
                        ents.append(qs)
                    if len(ents) == 2:
                        break

        active_ids = torch.nonzero(self.ep_active, as_tuple=False).squeeze(-1)

        # Helper: collect unsuppressed engrams for an entity vector
        def _engrams_for(ev: torch.Tensor) -> list[int]:
            en = ev / (torch.norm(ev) + 1e-8)
            res: list[int] = []
            for eid_t in active_ids:
                eid = int(eid_t.item())
                if eid in self.ep_eval_masked:
                    continue
                sup = int(self.ep_suppressed_by[eid].item())
                if sup >= 0 and sup not in self.ep_eval_masked and bool(self.ep_active[sup].item()):
                    continue
                if float(torch.dot(en, self.ep_key_ent[eid]).item()) >= 0.80:
                    res.append(eid)
            return res

        # Kind 4: common attributes via P0-5 dedicated dual-slot NMDA saturation + AHP rotation
        if kind == 4 and len(ents) == 2:
            e1_list = _engrams_for(ents[0])
            e2_list = _engrams_for(ents[1])
            shared: list[tuple[int, float]] = []
            seen_vecs: list[torch.Tensor] = []
            for id1 in e1_list:
                v1 = self.ep_span_attr_vec[id1]
                for id2 in e2_list:
                    v2 = self.ep_span_attr_vec[id2]
                    sim = float(torch.dot(v1, v2).item())
                    if sim >= 0.85:
                        # Dual-source NMDA branch saturation (branch 0 from slot 0, branch 1 from slot 1)
                        a_dual = math.tanh(self.cfg.kappa_nmda * 0.9) + math.tanh(self.cfg.kappa_nmda * 0.9 * sim)
                        if a_dual >= self.cfg.theta_dual:
                            if all(float(torch.dot(v1, sv).item()) < 0.85 for sv in seen_vecs):
                                shared.append((id1, a_dual))
                                seen_vecs.append(v1)
            if not shared:
                if self.refuse_trained:
                    txt, tids, _ = self._read_seq_matrix_autoregressive(self.w_refuse_seq)
                    return GenerationResult(txt, tids, "refusal", True, len(tids), -1, 0.0, 0.0, op_sim, ProvenanceTuple(0.0, 1.0, "WM_ONLY"))
                return GenerationResult("", [], "ahp_exhausted", True, 0, -1, 0.0, 0.0, op_sim, ProvenanceTuple(0.0, 1.0, "WM_ONLY"))

            # Autoregressive frame + AHP sequential emission for 1 or multiple shared answers
            prefix, p_ids, _ = self._read_seq_matrix_autoregressive(self.w_comp_prefix_seq, max_len=24, min_score=0.35)
            conj, c_ids, _ = self._read_seq_matrix_autoregressive(self.w_comp_conj_seq, max_len=12, min_score=0.35)
            suffix, s_ids, s_stop = self._read_seq_matrix_autoregressive(self.w_comp_suffix_seq, max_len=12, min_score=0.35)
            all_ids = list(p_ids)
            parts: list[str] = []
            for k, (sh_eid, _) in enumerate(shared):
                if k > 0:
                    all_ids.extend(c_ids)
                # Read raw phrase from synaptic matrix & strip leading article/period via pure char codes
                raw_txt, sh_ids, _ = self._read_seq_matrix_autoregressive(self.ep_seq_w[sh_eid])
                last_sp = self._split_raw_spans(sh_ids)
                token_str = self.codec.decode_ids(last_sp[-1]).lower() if last_sp else raw_txt.strip(" .").lower()
                parts.append(token_str)
                all_ids.extend(self.codec.encode_ids(token_str))
            all_ids.extend(s_ids)
            out_txt = prefix + conj.join(parts) + suffix
            rel = min(float(self.ep_src_rel[sh[0]].item()) for sh in shared)
            return GenerationResult(
                text=out_txt, token_ids=all_ids,
                stop_reason="eos" if s_stop == "eos" else s_stop,
                autonomous_stop=(s_stop in ("eos", "refusal", "ahp_exhausted")),
                n_steps=len(all_ids), top_engram_id=shared[0][0],
                top_score=round(shared[0][1], 4), margin=0.0, op_sim=round(op_sim, 4),
                provenance=ProvenanceTuple(rel, 0.9, "WM_ONLY"),
                all_engram_hits=shared,
            )

        # Kind 5/6: same vs different attribute comparison (conflict lateral inhibition)
        if kind in (5, 6) and len(ents) == 2:
            e1_list = _engrams_for(ents[0])
            e2_list = _engrams_for(ents[1])
            # Match same op_slot engrams across the two entities
            val_sim = None
            target_pair = (-1, -1)
            for id1 in e1_list:
                c1, _ = self._predict_s_cluster(self.ep_key_op[id1])
                os1 = int(self.ep_attr_op_slot[id1].item())
                for id2 in e2_list:
                    c2, _ = self._predict_s_cluster(self.ep_key_op[id2])
                    if c1 >= 0 and c1 == c2:
                        # Prefer statement cluster whose position-invariant question word traces match this comparison question
                        best_q_ov = -1.0
                        q_svs = info["span_vecs"]
                        q_bow_cur = torch.zeros(self.cfg.wm_slot_dim, dtype=torch.float32, device=self.device)
                        for qv in q_svs:
                            q_bow_cur = q_bow_cur + qv
                        if float(torch.norm(q_bow_cur).item()) > 1e-8:
                            q_bow_cur = q_bow_cur / torch.norm(q_bow_cur)
                        for qi in range(self.op_attr_count):
                            if int(self.op_attr_kind[qi].item()) == 1 and int(self.op_slot_to_s_cluster[qi].item()) == c1:
                                ov = float(torch.dot(q_bow_cur, self.op_q_bow[qi]).item())
                                if ov > best_q_ov:
                                    best_q_ov = ov
                        # Tie-break via direct statement-to-question operator alignment
                        if val_sim is None or best_q_ov > val_sim[0]:
                            attr_sim = float(torch.dot(self.ep_span_attr_vec[id1], self.ep_span_attr_vec[id2]).item())
                            val_sim = (best_q_ov, attr_sim)
                            target_pair = (id1, id2)
            if val_sim is not None:
                is_same = val_sim[1] >= 0.85
                mat = self.w_comp_same_seq if is_same else self.w_comp_diff_seq
                txt, tids, stop_r = self._read_seq_matrix_autoregressive(mat)
                rel = min(float(self.ep_src_rel[target_pair[0]].item()), float(self.ep_src_rel[target_pair[1]].item()))
                return GenerationResult(
                    text=txt, token_ids=tids, stop_reason=stop_r,
                    autonomous_stop=(stop_r in ("eos", "refusal", "ahp_exhausted")),
                    n_steps=len(tids), top_engram_id=target_pair[0],
                    top_score=round(val_sim[1], 4), margin=0.0, op_sim=round(op_sim, 4),
                    provenance=ProvenanceTuple(rel, 0.9, "WM_ONLY"),
                )

        # Kind 7: "Which one is <val>?" -> restrict attention to active R_wm slots first!
        if kind == 7 and info["span_vecs"]:
            best_eid = -1
            best_sim = -1.0
            cand_ids: list[int] = []
            for s in range(self.cfg.n_wm_slots):
                if float(self.wm_z[s].item()) > 0.5:
                    qs = self.wm_q[s] / (torch.norm(self.wm_q[s]) + 1e-8)
                    cand_ids.extend(_engrams_for(qs))
            if not cand_ids:
                cand_ids = [int(x.item()) for x in active_ids]
            for sv in info["span_vecs"]:
                for eid in cand_ids:
                    if eid in self.ep_eval_masked:
                        continue
                    sup = int(self.ep_suppressed_by[eid].item())
                    if sup >= 0 and sup not in self.ep_eval_masked and bool(self.ep_active[sup].item()):
                        continue
                    s = float(torch.dot(sv, self.ep_span_attr_vec[eid]).item())
                    if s > best_sim:
                        best_sim = s
                        best_eid = eid
            if best_eid >= 0 and best_sim >= 0.85:
                txt, tids, stop_r = self._read_seq_matrix_autoregressive(self.ep_ent_seq_w[best_eid])
                return GenerationResult(
                    text=txt, token_ids=tids, stop_reason=stop_r,
                    autonomous_stop=(stop_r in ("eos", "refusal", "ahp_exhausted")),
                    n_steps=len(tids), top_engram_id=best_eid,
                    top_score=round(best_sim, 4), margin=0.0, op_sim=round(op_sim, 4),
                    provenance=ProvenanceTuple(float(self.ep_src_rel[best_eid].item()), 0.9, "WM_ONLY"),
                )

        if self.refuse_trained:
            txt, tids, _ = self._read_seq_matrix_autoregressive(self.w_refuse_seq)
            return GenerationResult(txt, tids, "refusal", True, len(tids), -1, 0.0, 0.0, op_sim, ProvenanceTuple(0.0, 1.0, "WM_ONLY"))
        return GenerationResult("", [], "ahp_exhausted", True, 0, -1, 0.0, 0.0, op_sim, ProvenanceTuple(0.0, 1.0, "WM_ONLY"))

    # ------------------------------------------------------------------
    # Character-Gap Working Memory Task Helper (0.2-B English)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def train_gap_cue(self, cue_char: str, target_char: str, lr: float = 0.45) -> None:
        """Train R_wm -> P_char_out binding for long-gap cue retention (0.2-B)."""
        c_id = self.codec.tok_to_id[cue_char]
        t_id = self.codec.tok_to_id[target_char]
        c_vec = self.codec.encode_char_spike(c_id, self.device)
        # Latch cue into WM slot 0
        self.wm_update_slot(0, u_clear=-2.0, u_write=3.5, u_maint=-2.0, q_in=c_vec, x_char=c_vec)
        q0 = self.wm_q[0]
        target = torch.zeros(self.cfg.n_char_out, dtype=torch.float32, device=self.device)
        target[t_id] = 1.0
        pred = torch.mv(self.wm_w_read_out, q0)
        self.wm_w_read_out += lr * torch.outer(target - pred, q0)

    @torch.no_grad()
    def predict_after_gap(self, cue_char: str, distractors: str, candidates: tuple[str, str]) -> tuple[str, float]:
        """Latch cue in WM slot 0, stream distractors through unified kernel, predict from WM."""
        self.reset_wm()
        c_id = self.codec.tok_to_id[cue_char]
        c_vec = self.codec.encode_char_spike(c_id, self.device)
        self.wm_update_slot(0, u_clear=-2.0, u_write=3.5, u_maint=-2.0, q_in=c_vec, x_char=c_vec)
        for ch in distractors:
            tid = self.codec.tok_to_id.get(ch, self.codec.unk_id)
            spk = self.codec.encode_char_spike(tid, self.device)
            # Distractors do NOT trigger write gate -> slot 0 stays in bistable maintain attractor!
            self.wm_update_slot(0, u_clear=-2.0, u_write=-2.5, u_maint=3.0, x_char=spk)
            self.step_one_frame(char_input=spk, provenance=Provenance.EVAL)
        logits = torch.mv(self.wm_w_read_out, self.wm_q[0])
        i0 = self.codec.tok_to_id[candidates[0]]
        i1 = self.codec.tok_to_id[candidates[1]]
        s0 = float(logits[i0].item())
        s1 = float(logits[i1].item())
        return (candidates[0] if s0 >= s1 else candidates[1]), float(self.wm_z[0].item())

    # ------------------------------------------------------------------
    # State Snapshot / Restore for Atomic Rollback & Shadow Sleep
    # ------------------------------------------------------------------
    def clone_shadow_state(self, target_device: torch.device | str) -> dict[str, Any]:
        """Deep-clone read-only state dict onto target_device (for GPU 1 COMPRESS_ONLY shadow)."""
        dev = torch.device(target_device)
        return {
            "parent_version_id": int(self.version_id),
            "parent_fp": self.mature_fingerprint(),
            "syn_w": self.syn_w.detach().to(dev).clone(),
            "syn_m_active": self.syn_m_active.detach().to(dev).clone(),
            "syn_m_plastic": self.syn_m_plastic.detach().to(dev).clone(),
            "syn_p_prot": self.syn_p_prot.detach().to(dev).clone(),
            "syn_p_floor": self.syn_p_floor.detach().to(dev).clone(),
            "ep_active": self.ep_active.detach().to(dev).clone(),
            "ep_p_prot": self.ep_p_prot.detach().to(dev).clone(),
            "ep_suppressed_by": self.ep_suppressed_by.detach().to(dev).clone(),
        }

    def apply_shadow_delta_if_clean(self, shadow_result: dict[str, Any]) -> tuple[bool, str]:
        """Atomically apply GPU 1 shadow result ONLY if parent_version_id & anchor regression pass."""
        if int(shadow_result.get("parent_version_id", -1)) != int(self.version_id):
            return False, f"version_conflict:{shadow_result.get('parent_version_id')}!={self.version_id}"
        if shadow_result.get("parent_fp") != self.mature_fingerprint():
            return False, "mature_fingerprint_mismatch"
        if not shadow_result.get("anchor_ok", False):
            return False, "anchor_regression"
        # Apply ONLY bounded protection & dormant mask compaction (mature weights stay bit-identical!)
        self.syn_p_prot.copy_(shadow_result["syn_p_prot"].to(self.device))
        self.syn_m_active.copy_(shadow_result["syn_m_active"].to(self.device))
        self.ep_p_prot.copy_(shadow_result["ep_p_prot"].to(self.device))
        self.consolidation_cycles += 1
        self.version_id += 1
        return True, "applied"
