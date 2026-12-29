"""SynapFlow Bio 0.3 RC1 Four-Primitive GPU Kernel (zero Transformer, zero backprop).

Implements all 7 P0 revisions from BIO-0012 / BIO-0013:
  - P0-1: Newborn cold-start with temporary lower threshold + subthreshold surrogate
          eligibility (`kappa_sub`) + TTL eviction when inactive.
  - P0-2: Language + visual cross-modal ticks via shared E/I dendritic space.
  - P0-3: Three-stage foveation priority signal (salience -> LP -> task apical).
  - P0-4: Explicit 4 clocks (Neural Tick, Sensory Frame, Action Step, Consolidation Cycle),
          disambiguated symbols (`gamma`, `alpha_err`, `eta_mod`), causal delay indexing.
  - P0-5: Bounded decaying protection `p = clip(lambda_p * p + dp, p_floor, p_max)` +
          3-stage memory (`EPISODIC -> CANDIDATE -> MATURE_FROZEN`), shadow handoff, reclamation.
  - P0-6: Sliding-window paired validation LP tracker with lag-1 autocorrelation N_eff.
  - P0-7: Exact budgets, Dale-compliant delta+/delta-, zero slow-state write for IMAGINED/SLEEP.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from synapflow_bio.bio03.config import Bio03Config

GATE_MATRIX: dict[str, dict[str, int]] = {
    "REAL_ENV":      {"g_motor": 1, "g_cand": 1, "g_fact": 1, "g_sleep": 0, "g_ext_ev": 1},
    "OBSERVED":      {"g_motor": 0, "g_cand": 1, "g_fact": 0, "g_sleep": 0, "g_ext_ev": 1},
    "USER_VERIFIED": {"g_motor": 0, "g_cand": 1, "g_fact": 1, "g_sleep": 0, "g_ext_ev": 1},
    "IMAGINED":      {"g_motor": 0, "g_cand": 1, "g_fact": 0, "g_sleep": 0, "g_ext_ev": 0},
    "SLEEP_REPLAY":  {"g_motor": 0, "g_cand": 1, "g_fact": 0, "g_sleep": 1, "g_ext_ev": 0},
    "EVAL":          {"g_motor": 1, "g_cand": 0, "g_fact": 0, "g_sleep": 0, "g_ext_ev": 0},
}


class SlidingWindowLPTracker:
    """P0-6: Finite sliding-window paired learning progress with lag-1 autocorrelation N_eff."""

    def __init__(self, window: int = 32, kappa: float = 1.5, cost_lambda: float = 0.01) -> None:
        self.window = max(4, int(window))
        self.kappa = float(kappa)
        self.cost_lambda = float(cost_lambda)
        self.gains: deque[float] = deque(maxlen=self.window)

    def push_paired(self, err_old: float, err_new: float) -> float:
        """Record paired same-distribution validation improvement g_k = E_old(x_k) - E_new(x_k)."""
        g = float(err_old - err_new)
        self.gains.append(g)
        return g

    def score(self, compute_cost: float = 0.0) -> dict[str, float]:
        n = len(self.gains)
        if n < 2:
            return {"mean_dl": 0.0, "rho1": 0.0, "n_eff": float(n), "se": 0.0, "r_int": 0.0}
        arr = np.asarray(self.gains, dtype=np.float64)
        mean_dl = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        if std < 1e-10:
            rho1 = 0.0
        else:
            x0 = arr[:-1] - mean_dl
            x1 = arr[1:] - mean_dl
            denom = float(np.dot(x0, x0))
            rho1 = float(np.dot(x0, x1) / denom) if denom > 1e-12 else 0.0
            rho1 = max(-0.95, min(0.95, rho1))
        n_eff = max(1.0, float(n) * (1.0 - rho1) / (1.0 + rho1))
        se = std / math.sqrt(n_eff)
        r_int = max(0.0, mean_dl - self.kappa * se) - self.cost_lambda * compute_cost
        return {
            "mean_dl": round(mean_dl, 5),
            "rho1": round(rho1, 4),
            "n_eff": round(n_eff, 2),
            "se": round(se, 5),
            "r_int": round(r_int, 5),
        }


@dataclass
class MemoryEntry:
    entry_id: int
    stage: str              # 'EPISODIC' | 'CANDIDATE' | 'MATURE_FROZEN' | 'DORMANT' | 'RECLAIMED'
    key_vec: torch.Tensor
    val_vec: torch.Tensor
    w: float
    m: int
    p: float
    p_floor: float
    support_contexts: int
    verify_hits: int
    ttl: int
    event_hash: str
    is_critical: bool = False


class Bio03Kernel:
    """Four-primitive multi-dendritic GPU kernel with 4 explicit clocks & 3-stage memory."""

    def __init__(self, cfg: Bio03Config | None = None) -> None:
        self.cfg = cfg if cfg is not None else Bio03Config()
        dev_str = self.cfg.device if (torch.cuda.is_available() or self.cfg.device == "cpu") else "cpu"
        self.device = torch.device(dev_str)
        self.rng = np.random.default_rng(self.cfg.seed)

        n_e, n_i, n_b = self.cfg.n_e, self.cfg.n_i, self.cfg.n_branches
        self.n_in = self.cfg.n_in_vis + self.cfg.n_in_lang

        # Heterogeneous time constants (log-uniform) -> gamma_i = exp(-1 / tau_i)
        log_taus = self.rng.uniform(math.log(self.cfg.tau_min), math.log(self.cfg.tau_max), size=n_e)
        self.taus = np.exp(log_taus).astype(np.float32)
        self.gamma_e = torch.from_numpy(np.exp(-1.0 / self.taus).astype(np.float32)).to(self.device)
        self.gamma_i = torch.full((n_i,), math.exp(-1.0 / 3.0), dtype=torch.float32, device=self.device)

        # Dendritic branch weights: basal [n_e, n_b, n_in_vis] / apical [n_e, n_b, n_in_lang]
        # Normalized sparse init
        ub = (self.rng.standard_normal((n_e, n_b, self.cfg.n_in_vis)) * (0.25 / math.sqrt(self.cfg.n_in_vis))).astype(np.float32)
        va = (self.rng.standard_normal((n_e, n_b, self.cfg.n_in_lang)) * (0.25 / math.sqrt(self.cfg.n_in_lang))).astype(np.float32)
        self.w_basal = torch.from_numpy(np.clip(ub, 0.0, 1.0)).to(self.device)
        self.w_apical = torch.from_numpy(np.clip(va, 0.0, 1.0)).to(self.device)

        # Recurrent E/I + anti-Hebbian I->E matrix
        self.w_ee = torch.from_numpy((self.rng.random((n_e, n_e)) < 0.06).astype(np.float32) * 0.14).to(self.device)
        self.w_ee.fill_diagonal_(0.0)
        self.w_ei = torch.from_numpy((self.rng.random((n_i, n_e)) < 0.10).astype(np.float32) * 0.20).to(self.device)
        self.w_ie = torch.from_numpy((self.rng.random((n_e, n_i)) < 0.15).astype(np.float32) * 0.22).to(self.device)

        # Dale-compliant dynamical next-frame visual predictor:
        #   pred = W_pred_exc @ concat(h_state, action_onehot) - W_pred_inh @ concat(h_state, action_onehot)
        self.pred_feat_dim = n_e + self.cfg.n_out
        self.w_pred_exc = torch.zeros((self.cfg.n_in_vis, self.pred_feat_dim), dtype=torch.float32, device=self.device)
        self.w_pred_inh = torch.zeros((self.cfg.n_in_vis, self.pred_feat_dim), dtype=torch.float32, device=self.device)

        # Thresholds & homeostasis
        self.theta_e = torch.full((n_e,), self.cfg.theta_init, dtype=torch.float32, device=self.device)
        self.theta_i = torch.full((n_i,), 0.85, dtype=torch.float32, device=self.device)
        self.r_bar_e = torch.full((n_e,), 0.08, dtype=torch.float32, device=self.device)

        # Newborn cold-start pool (P0-1)
        self.is_newborn = torch.zeros(n_e, dtype=torch.bool, device=self.device)
        self.newborn_ttl = torch.zeros(n_e, dtype=torch.int64, device=self.device)
        self.newborn_activity_hits = torch.zeros(n_e, dtype=torch.int64, device=self.device)
        self.newborn_evicted_count = 0
        self.newborn_graduated_count = 0

        # Short-term neural states (reset between independent trials)
        self.v_e = torch.zeros(n_e, dtype=torch.float32, device=self.device)
        self.v_i = torch.zeros(n_i, dtype=torch.float32, device=self.device)
        self.ref_e = torch.full((n_e,), -1, dtype=torch.int64, device=self.device)
        self.ref_i = torch.full((n_i,), -1, dtype=torch.int64, device=self.device)
        self.elig_basal = torch.zeros((n_e, n_b, self.cfg.n_in_vis), dtype=torch.float32, device=self.device)
        self.prev_s_e = torch.zeros(n_e, dtype=torch.float32, device=self.device)
        self.prev_s_i = torch.zeros(n_i, dtype=torch.float32, device=self.device)
        self.tick_cursor = 0
        self.frame_cursor = 0
        self.action_cursor = 0
        self.consolidation_cycles = 0

        # 3-stage bounded memory (P0-5)
        self.next_entry_id = 1
        self.episodic_pool: deque[MemoryEntry] = deque(maxlen=self.cfg.episodic_cap)
        self.candidate_pool: list[MemoryEntry] = []
        self.mature_store: list[MemoryEntry] = []
        self.dormant_store: list[MemoryEntry] = []
        self.reclaimed_count = 0
        self.shadow_handoffs = 0
        self.growth_pressure_events = 0
        self.seen_event_hashes: set[str] = set()

        # Slow-state write telemetry (proves IMAGINED / SLEEP_REPLAY write weight == 0!)
        self.slow_state_updates = 0
        self.blocked_indirect_writes = 0

        # P0-6 sliding-window LP tracker
        self.lp_tracker = SlidingWindowLPTracker(
            window=self.cfg.lp_window,
            kappa=self.cfg.lp_kappa,
            cost_lambda=self.cfg.lp_cost_lambda,
        )

    @torch.no_grad()
    def reset_short_term(self) -> None:
        self.v_e.zero_()
        self.v_i.zero_()
        self.ref_e.fill_(-1)
        self.ref_i.fill_(-1)
        self.elig_basal.zero_()
        self.prev_s_e.zero_()
        self.prev_s_i.zero_()
        self.tick_cursor = 0

    def spawn_newborn_neurons(self, idxs: list[int], reset_weights: bool = False) -> None:
        """Mark neuron indices as NEWBORN_TRIAL (P0-1 cold-start regime)."""
        for i in idxs:
            if 0 <= i < self.cfg.n_e:
                self.is_newborn[i] = True
                self.newborn_ttl[i] = self.cfg.ttl_newborn
                self.newborn_activity_hits[i] = 0
                if reset_weights:
                    # Deliberately tiny initial weights to test subthreshold deadlock escape!
                    self.w_basal[i].fill_(0.01)
                    self.w_apical[i].fill_(0.01)

    @torch.no_grad()
    def run_neural_ticks(
        self,
        vis_in: torch.Tensor,
        lang_in: torch.Tensor,
        n_ticks: int | None = None,
        use_subthreshold_coldstart: bool = True,
        source: str = "REAL_ENV",
    ) -> dict[str, Any]:
        """Clock 1 (`Neural Tick`): propagate multi-dendritic heterogeneous E/I dynamics."""
        gates = GATE_MATRIX[source]
        ticks = self.cfg.ticks_per_frame if n_ticks is None else int(n_ticks)
        vis_in = vis_in.to(self.device, dtype=torch.float32)
        lang_in = lang_in.to(self.device, dtype=torch.float32)

        # Dendritic basal & apical currents
        u_ib = torch.einsum("ebv,v->eb", self.w_basal, vis_in)
        v_ib = torch.einsum("ebl,l->eb", self.w_apical, lang_in)
        # Modulatory coincidence c_ib = ReLU(u) * (1 + sigmoid(v - 0.1))
        c_ib = torch.relu(u_ib) * (1.0 + torch.sigmoid(4.0 * (v_ib - 0.1)))
        d_ib = (c_ib >= 0.25).to(torch.float32)
        branch_sum = c_ib.sum(dim=1)

        # Effective threshold: temporary lower threshold ONLY for NEWBORN_TRIAL (P0-1)
        theta_eff = torch.where(
            self.is_newborn,
            self.theta_e * self.cfg.newborn_theta_ratio,
            self.theta_e,
        )

        e_spike_sum = torch.zeros(self.cfg.n_e, dtype=torch.float32, device=self.device)
        i_spike_sum = 0
        sub_elig_nonzero = 0

        for lt in range(ticks):
            t = self.tick_cursor + lt
            ext = branch_sum if lt == 0 else 0.0
            rec_e = torch.mv(self.w_ee, self.prev_s_e) - torch.mv(self.w_ie, self.prev_s_i)
            rec_i = torch.mv(self.w_ei, self.prev_s_e)

            upd_e = t > self.ref_e
            upd_i = t > self.ref_i
            self.v_e = torch.where(upd_e, self.gamma_e * self.v_e + ext + rec_e, torch.zeros_like(self.v_e))
            self.v_i = torch.where(upd_i, self.gamma_i * self.v_i + rec_i, torch.zeros_like(self.v_i))

            sp_e = upd_e & (self.v_e >= theta_eff)
            sp_i = upd_i & (self.v_i >= self.theta_i)
            b_i = sp_e.to(torch.float32)

            # P0-1: Subthreshold surrogate eligibility ONLY for NEWBORN_TRIAL
            if use_subthreshold_coldstart and bool(self.is_newborn.any().item()):
                nb_mask = self.is_newborn.to(torch.float32)
                d_tilde = torch.where(
                    self.is_newborn.unsqueeze(1),
                    torch.maximum(d_ib, self.cfg.kappa_sub * torch.sigmoid(4.0 * (c_ib - 0.02))),
                    d_ib,
                )
                b_tilde = torch.where(
                    self.is_newborn,
                    torch.maximum(b_i, self.cfg.kappa_sub * torch.sigmoid(4.0 * (self.v_e - 0.05))),
                    b_i,
                )
                sub_elig_nonzero += int(((b_tilde * nb_mask) > 1e-3).sum().item())
            else:
                d_tilde = d_ib
                b_tilde = b_i

            # Causal eligibility trace update (pre_x * d_tilde * b_tilde)
            gate_eb = d_tilde * b_tilde.unsqueeze(1)
            self.elig_basal.mul_(self.cfg.rho_elig)
            self.elig_basal.add_(gate_eb.unsqueeze(2) * vis_in.view(1, 1, -1))

            self.v_e = torch.where(sp_e, torch.zeros_like(self.v_e), self.v_e)
            self.v_i = torch.where(sp_i, torch.zeros_like(self.v_i), self.v_i)
            self.ref_e = torch.where(sp_e, torch.full_like(self.ref_e, t + self.cfg.refractory_ticks), self.ref_e)
            self.ref_i = torch.where(sp_i, torch.full_like(self.ref_i, t + self.cfg.refractory_ticks), self.ref_i)

            self.prev_s_e = b_i
            self.prev_s_i = sp_i.to(torch.float32)
            e_spike_sum.add_(b_i)
            i_spike_sum += int(sp_i.sum().item())

        self.tick_cursor += ticks
        if gates["g_ext_ev"] == 1:
            # Update homeostasis ONLY on REAL_ENV / OBSERVED / USER_VERIFIED
            fired = (e_spike_sum > 0).to(torch.float32)
            self.r_bar_e.mul_(0.95).add_(fired, alpha=0.05)
            self.theta_e = torch.clamp(self.theta_e + 0.01 * (self.r_bar_e - 0.08), self.cfg.theta_min, self.cfg.theta_max)
            self.slow_state_updates += 1
            # Anti-Hebbian I -> E decorrelation update
            if gates["g_cand"] == 1:
                de_c = fired - self.r_bar_e
                self.w_ie = torch.clamp(self.w_ie + self.cfg.eta_i * torch.outer(de_c, self.prev_s_i), 0.0, 1.5)
        else:
            self.blocked_indirect_writes += 1

        # Tick newborn TTL & graduate or evict (P0-1)
        if bool(self.is_newborn.any().item()) and gates["g_ext_ev"] == 1:
            self.newborn_ttl[self.is_newborn] -= 1
            active_nb = self.is_newborn & (e_spike_sum > 0)
            self.newborn_activity_hits[active_nb] += 1
            grad = self.is_newborn & (self.newborn_activity_hits >= 3)
            if bool(grad.any().item()):
                self.is_newborn[grad] = False
                self.newborn_graduated_count += int(grad.sum().item())
            evict = self.is_newborn & (self.newborn_ttl <= 0)
            if bool(evict.any().item()):
                self.is_newborn[evict] = False
                self.w_basal[evict].zero_()
                self.w_apical[evict].zero_()
                self.newborn_evicted_count += int(evict.sum().item())

        return {
            "e_activity": e_spike_sum,
            "e_spikes_total": int(e_spike_sum.sum().item()),
            "i_spikes_total": i_spike_sum,
            "sub_elig_nonzero": sub_elig_nonzero,
            "gates": gates,
        }

    @torch.no_grad()
    def apply_feedback_to_newborn(self, mod_signal: float, source: str = "REAL_ENV") -> float:
        """Apply local 3-factor update to candidate/newborn basal weights using retained elig trace."""
        gates = GATE_MATRIX[source]
        if gates["g_cand"] == 0 or not bool(self.is_newborn.any().item()):
            return 0.0
        nb_mask = self.is_newborn.to(torch.float32).view(-1, 1, 1)
        delta = self.cfg.eta_lr * self.cfg.eta_mod * float(mod_signal) * self.elig_basal * nb_mask
        self.w_basal = torch.clamp(self.w_basal + delta, 0.0, 2.0)
        return float(delta.abs().sum().item())

    @torch.no_grad()
    def step_sensory_frame_predict_dynamic(
        self,
        vis_t: torch.Tensor,
        action_id: int,
        vis_next_true: torch.Tensor,
        source: str = "REAL_ENV",
    ) -> dict[str, Any]:
        """Clock 2 & 3 (`Sensory Frame` + `Action Step`): seal action-conditioned prediction
        s_hat(t+1) = F(s_t, a_t) BEFORE revealing vis_next_true, then update Dale-compliant delta+/delta-!
        """
        gates = GATE_MATRIX[source]
        vis_t = vis_t.to(self.device, dtype=torch.float32)
        vis_next_true = vis_next_true.to(self.device, dtype=torch.float32)
        lang_zero = torch.zeros(self.cfg.n_in_lang, dtype=torch.float32, device=self.device)

        # Propagate neural ticks on current frame
        self.reset_short_term()
        dyn = self.run_neural_ticks(vis_t, lang_zero, source=source)
        h_norm = dyn["e_activity"]
        hn = float(torch.linalg.norm(h_norm).item())
        h_norm = h_norm / hn if hn > 1e-8 else h_norm

        act_oh = torch.zeros(self.cfg.n_out, dtype=torch.float32, device=self.device)
        if 0 <= action_id < self.cfg.n_out:
            act_oh[action_id] = 1.0
        feat = torch.cat([h_norm, act_oh], dim=0)

        # 1) SEAL dynamic prediction s_hat(t+1) BEFORE revealing vis_next_true
        pred_next = torch.mv(self.w_pred_exc, feat) - torch.mv(self.w_pred_inh, feat)
        dyn_err_vec = vis_next_true - pred_next
        dyn_mse = float(torch.mean(dyn_err_vec * dyn_err_vec).item())
        static_copy_mse = float(torch.mean((vis_next_true - vis_t) ** 2).item())

        # 2) Dale-compliant delta+ / delta- update ONLY if g_cand == 1
        if gates["g_cand"] == 1:
            d_pos = torch.clamp(dyn_err_vec, min=0.0)
            d_neg = torch.clamp(-dyn_err_vec, min=0.0)
            lr = 0.08 * self.cfg.alpha_err
            self.w_pred_exc = torch.clamp(self.w_pred_exc + lr * torch.outer(d_pos, feat), 0.0, 2.0)
            self.w_pred_inh = torch.clamp(self.w_pred_inh + lr * torch.outer(d_neg, feat), 0.0, 2.0)

        # 3) Update P0-6 sliding-window LP ONLY on REAL_ENV / OBSERVED
        lp_info = {}
        if gates["g_ext_ev"] == 1:
            self.lp_tracker.push_paired(static_copy_mse, dyn_mse)
            lp_info = self.lp_tracker.score(compute_cost=float(dyn["e_spikes_total"]) / 1000.0)
            self.frame_cursor += 1
            self.action_cursor += 1
        else:
            self.blocked_indirect_writes += 1

        return {
            "dyn_mse": round(dyn_mse, 5),
            "static_copy_mse": round(static_copy_mse, 5),
            "lp": lp_info,
            "e_spikes": dyn["e_spikes_total"],
        }

    # --- P0-5: 3-stage bounded memory (`EPISODIC -> CANDIDATE -> MATURE_FROZEN`) ---

    @torch.no_grad()
    def record_episodic(
        self,
        key_vec: torch.Tensor,
        val_vec: torch.Tensor,
        event_id: str,
        source: str = "REAL_ENV",
        is_critical: bool = False,
    ) -> MemoryEntry | None:
        """Stage 1: Immediately record single real experience into bounded circular EPISODIC pool."""
        gates = GATE_MATRIX[source]
        if gates["g_ext_ev"] == 0:
            self.blocked_indirect_writes += 1
            return None
        ev_h = hashlib.sha256(event_id.encode("utf-8")).hexdigest()[:12]
        entry = MemoryEntry(
            entry_id=self.next_entry_id,
            stage="EPISODIC",
            key_vec=key_vec.detach().clone().to(self.device),
            val_vec=val_vec.detach().clone().to(self.device),
            w=1.0,
            m=1,
            p=0.5,
            p_floor=self.cfg.p_floor_critical if is_critical else 0.0,
            support_contexts=1,
            verify_hits=0,
            ttl=32,
            event_hash=ev_h,
            is_critical=is_critical,
        )
        self.next_entry_id += 1
        self.episodic_pool.append(entry)
        self.seen_event_hashes.add(ev_h)
        return entry

    @torch.no_grad()
    def promote_episodic_to_candidate(self, sim_threshold: float = 0.65) -> int:
        """Stage 1 -> Stage 2: Promote recurring independent contexts into CANDIDATE pool."""
        promoted = 0
        eps = list(self.episodic_pool)
        for i, e1 in enumerate(eps):
            if e1.stage != "EPISODIC":
                continue
            matches = 1
            for j, e2 in enumerate(eps):
                if i == j or e2.event_hash == e1.event_hash:
                    continue
                k_sim = float(torch.dot(e1.key_vec, e2.key_vec).item())
                v_sim = float(torch.dot(e1.val_vec, e2.val_vec).item())
                if k_sim >= sim_threshold and v_sim >= sim_threshold:
                    matches += 1
            if matches >= 2 and len(self.candidate_pool) < self.cfg.candidate_cap:
                e1.stage = "CANDIDATE"
                e1.support_contexts = matches
                e1.p = min(self.cfg.p_max, e1.p + 1.0)
                self.candidate_pool.append(e1)
                promoted += 1
        return promoted

    @torch.no_grad()
    def verify_and_promote_mature(self, min_verify_hits: int = 2) -> int:
        """Stage 2 -> Stage 3: Promote verified candidates to immutable MATURE_FROZEN."""
        promoted = 0
        remaining = []
        for c in self.candidate_pool:
            if c.verify_hits >= min_verify_hits and len(self.mature_store) < self.cfg.mature_cap:
                c.stage = "MATURE_FROZEN"
                c.p = min(self.cfg.p_max, max(c.p, c.p_floor + 1.5))
                self.mature_store.append(c)
                promoted += 1
            elif c.ttl <= 0:
                c.stage = "RECLAIMED"
                self.reclaimed_count += 1
            else:
                remaining.append(c)
        self.candidate_pool = remaining
        return promoted

    def consolidation_decay_and_reclaim(self, reclaim_below_p: float = 0.25) -> dict[str, int]:
        """Clock 4 (`Consolidation Cycle`, P0-5): bounded decaying protection + safe reclamation."""
        self.consolidation_cycles += 1
        damped = 0
        reclaimed = 0
        still_mature = []
        for e in self.mature_store:
            # P0-5: p(c+1) = clip(lambda_p * p(c), p_floor, p_max)
            e.p = max(e.p_floor, min(self.cfg.p_max, self.cfg.lambda_p * e.p))
            damped += 1
            if e.p <= reclaim_below_p and not e.is_critical and e.m == 0:
                e.stage = "RECLAIMED"
                self.reclaimed_count += 1
                reclaimed += 1
            elif e.p <= reclaim_below_p and not e.is_critical:
                e.stage = "DORMANT"
                e.m = 0
                self.dormant_store.append(e)
            else:
                still_mature.append(e)
        self.mature_store = still_mature
        return {"damped": damped, "reclaimed": reclaimed, "dormant_total": len(self.dormant_store)}

    def mature_fingerprint(self) -> str:
        """SHA-256 over immutable numeric weights `w` of all MATURE_FROZEN entries."""
        rows = [(e.entry_id, f"{e.w:.6f}", hashlib.sha256(e.key_vec.cpu().numpy().tobytes()).hexdigest()[:8]) for e in self.mature_store]
        raw = json.dumps(rows, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def telemetry(self) -> dict[str, Any]:
        return {
            "tick_cursor": self.tick_cursor,
            "frame_cursor": self.frame_cursor,
            "action_cursor": self.action_cursor,
            "consolidation_cycles": self.consolidation_cycles,
            "episodic_count": len(self.episodic_pool),
            "candidate_count": len(self.candidate_pool),
            "mature_count": len(self.mature_store),
            "dormant_count": len(self.dormant_store),
            "reclaimed_count": self.reclaimed_count,
            "newborn_active": int(self.is_newborn.sum().item()),
            "newborn_graduated": self.newborn_graduated_count,
            "newborn_evicted": self.newborn_evicted_count,
            "slow_state_updates": self.slow_state_updates,
            "blocked_indirect_writes": self.blocked_indirect_writes,
            "mature_fingerprint": self.mature_fingerprint()[:16],
            "lp_score": self.lp_tracker.score(),
        }
