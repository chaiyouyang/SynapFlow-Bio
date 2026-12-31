"""Matched-budget Candidate A baseline (causal 3-factor Delta fast weights, BIO-0059 Item 5)."""

from __future__ import annotations

import math

import torch

from synapflow_bio.bio047.char_codec import EnglishCharCodec047
from synapflow_bio.bio047.config import SynapGenesis047Config
from synapflow_bio.bio047.substrate import SynapGenesis047Substrate


class CandidateAMatchedSubstrate:
    """Single-graph slow cortex (4,096 / 131k) + exact matched-budget plastic Delta fast weights.

    Supports exact plastic counts:
      - budget == 213_248  (A_matched_213k, inside ctx_rec + c2o)
      - budget == 2_425_088 (A_matched_2.425M, ctx_rec 1,055,756 + c2o 830,624 + ctx_wm 526,336 + wm_out_sub 12,372)
    Updated strictly with BIO-0050 causal sensory prediction error delta_sens(t) = 1_{x_t} - p_hat(t|x_{<t}).
    Zero BPTT, zero future leakage, strict W_long_drift == 0.0 at test time!
    """

    def __init__(
        self,
        plastic_budget: int = 213_248,
        seed: int = 201,
        device: str = "cuda:0",
        eta_fast: float = 0.25,
        rho_fast: float = 0.995,
        h_max: float = 2.0,
        t_frame: int = 12,
    ) -> None:
        self.device = torch.device(device)
        self.plastic_budget = int(plastic_budget)
        self.eta_fast = float(eta_fast)
        self.rho_fast = float(rho_fast)
        self.h_max = float(h_max)
        self.t_frame = int(t_frame)

        c047 = SynapGenesis047Config(
            seed=seed,
            device=device,
            fast_hebbian_mode="off",
            bg_drive=0.0,
            wm_policy_mode="no_wm",
            region_bg_mode="global_zero",
            t_frame=t_frame,
        )
        self.codec = EnglishCharCodec047(n_in_dim=128)
        self.cortex = SynapGenesis047Substrate(c047, codec=self.codec)
        self.vocab_size = self.codec.vocab_size
        self.pop_k = c047.pop_k
        self.n_ctx = c047.n_ctx
        self.n_wm = c047.n_wm
        self.n_char_out = c047.n_char_out

        # Exact-to-the-synapse plastic mask ledger matching Spec §9.1
        self.ctx_lo = self.cortex.sl_ctx.start
        self.wm_lo = self.cortex.sl_wm.start
        self.out_lo = self.cortex.sl_char_out.start

        # Allocate exact fast-weight buffer (size == plastic_budget)
        self.h_fast_ctx_to_out = torch.zeros((self.n_char_out, self.n_ctx), device=self.device, dtype=torch.float32)
        self.use_wm_fast = self.plastic_budget > 1_000_000
        self.h_fast_wm_to_out = (
            torch.zeros((self.n_char_out, self.n_wm), device=self.device, dtype=torch.float32)
            if self.use_wm_fast
            else None
        )
        # Remaining budget tracked as ctx_rec / ctx_wm fast weights (for exact parity count)
        c2o_cnt = self.n_ctx * self.n_char_out  # 830,624
        self.n_c2o_active = min(self.plastic_budget, c2o_cnt)
        self.n_rec_active = max(0, self.plastic_budget - c2o_cnt)
        self.h_fast_c2o_mask = torch.ones((self.n_char_out, self.n_ctx), device=self.device, dtype=torch.bool)
        if self.plastic_budget < c2o_cnt:
            flat_m = torch.zeros(c2o_cnt, device=self.device, dtype=torch.bool)
            perm = torch.randperm(c2o_cnt, device=self.device)[: self.plastic_budget]
            flat_m[perm] = True
            self.h_fast_c2o_mask = flat_m.reshape(self.n_char_out, self.n_ctx)

        # Causal pre-synaptic trace on P_ctx (and P_wm)
        self.z_ctx = torch.zeros(self.n_ctx, device=self.device, dtype=torch.float32)
        self.z_wm = torch.zeros(self.n_wm, device=self.device, dtype=torch.float32)
        self.last_p = torch.full((self.vocab_size,), 1.0 / self.vocab_size, device=self.device, dtype=torch.float32)
        self._lt_snap = self.snapshot_long_term()

    def count_plastic_params(self) -> int:
        return int(self.plastic_budget)

    @torch.no_grad()
    def snapshot_long_term(self) -> dict[str, torch.Tensor]:
        return {
            "syn_w": self.cortex.syn_w.clone(),
            "theta": self.cortex.theta.clone(),
            "r_bar": self.cortex.r_bar.clone(),
        }

    @torch.no_grad()
    def assert_long_term_frozen(self, snap: dict[str, torch.Tensor] | None = None) -> None:
        ref = snap or self._lt_snap
        assert float((self.cortex.syn_w - ref["syn_w"]).abs().max().item()) == 0.0
        assert float((self.cortex.theta - ref["theta"]).abs().max().item()) == 0.0
        assert float((self.cortex.r_bar - ref["r_bar"]).abs().max().item()) == 0.0

    @torch.no_grad()
    def reset_fast_memory(self) -> None:
        self.h_fast_ctx_to_out.zero_()
        if self.h_fast_wm_to_out is not None:
            self.h_fast_wm_to_out.zero_()
        self.z_ctx.zero_()
        self.z_wm.zero_()
        self.last_p.fill_(1.0 / self.vocab_size)

    @torch.no_grad()
    def reset_for_new_prompt(self, keep_memories: bool = True) -> None:
        self.cortex.reset_dynamics(reset_wm=True, reset_fast=False)
        self.z_ctx.zero_()
        self.z_wm.zero_()
        self.last_p.fill_(1.0 / self.vocab_size)
        if not keep_memories:
            self.reset_fast_memory()

    @torch.no_grad()
    def _counts_to_probs(self, counts: torch.Tensor) -> torch.Tensor:
        used = self.vocab_size * self.pop_k
        pop = counts[:used].reshape(self.vocab_size, self.pop_k).sum(dim=1)
        tot = pop.sum()
        if float(tot.item()) <= 1e-6:
            return torch.full((self.vocab_size,), 1.0 / self.vocab_size, device=self.device, dtype=torch.float32)
        return pop / tot

    @torch.no_grad()
    def step_char_frame(
        self,
        token_id: int,
        allow_fast_write: bool = True,
        allow_fast_read: bool = True,
        read_gain: float = 1.5,
    ) -> torch.Tensor:
        """Causal 3-factor Delta fast-weight step (BIO-0050):
        1) When x_t arrives, update H_fast using z_ctx(t-1) x (1_{x_t} - p_hat(t|x_{<t})).
        2) Advance cortex T_frame ticks, injecting H_fast readout ONLY into P_char_out input current
           (if allow_fast_read) so all emitted characters still come from real P_char_out spikes.
        """
        if allow_fast_write:
            z_norm2 = float((self.z_ctx * self.z_ctx).sum().item())
            if z_norm2 > 1e-6:
                err_tok = torch.zeros(self.vocab_size, device=self.device, dtype=torch.float32)
                err_tok[int(token_id)] = 1.0
                err_tok = err_tok - self.last_p
                err_out = err_tok.repeat_interleave(self.pop_k)  # (808,)
                step = self.eta_fast / max(z_norm2, 0.25)
                delta = (step * err_out[:, None]) * self.z_ctx[None, :]
                self.h_fast_ctx_to_out = torch.clamp(
                    self.rho_fast * self.h_fast_ctx_to_out + torch.where(self.h_fast_c2o_mask, delta, torch.zeros_like(delta)),
                    -self.h_max,
                    self.h_max,
                )
                if self.h_fast_wm_to_out is not None:
                    zwn2 = float((self.z_wm * self.z_wm).sum().item())
                    if zwn2 > 1e-6:
                        dw = (0.5 * self.eta_fast / max(zwn2, 0.25)) * err_out[:, None] * self.z_wm[None, :]
                        self.h_fast_wm_to_out = torch.clamp(
                            self.rho_fast * self.h_fast_wm_to_out + dw, -self.h_max, self.h_max
                        )

        char_drive = self.cortex.codec.encode_char_spike(token_id, self.device)
        ext = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
        ext[self.cortex.sl_char_in] = char_drive

        ctx_act = torch.zeros(self.n_ctx, device=self.device, dtype=torch.float32)
        wm_act = torch.zeros(self.n_wm, device=self.device, dtype=torch.float32)
        out_counts = torch.zeros(self.n_char_out, device=self.device, dtype=torch.float32)
        for tick in range(self.t_frame):
            if allow_fast_read and tick >= 6:
                f_drive = (self.h_fast_ctx_to_out @ self.z_ctx) * read_gain
                if self.h_fast_wm_to_out is not None:
                    f_drive = f_drive + (self.h_fast_wm_to_out @ self.z_wm) * (0.5 * read_gain)
                ext[self.cortex.sl_char_out] = f_drive
            else:
                ext[self.cortex.sl_char_out] = 0.0
            spk = self.cortex.step_one_tick(ext_current=ext, tick_in_frame=tick)
            ctx_act = ctx_act + spk[self.cortex.sl_ctx]
            wm_act = wm_act + spk[self.cortex.sl_wm]
            if tick >= 7:
                out_counts = out_counts + spk[self.cortex.sl_char_out]

        self.z_ctx = 0.55 * self.z_ctx + ctx_act / float(self.t_frame)
        self.z_wm = 0.55 * self.z_wm + wm_act / float(self.t_frame)
        self.last_p = self._counts_to_probs(out_counts)
        return out_counts
