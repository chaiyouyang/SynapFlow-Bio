"""Bio 0.5 Cortico-Index Substrate wrapping the frozen-compatible Bio 0.4.7 slow cortex."""

from __future__ import annotations

import math

import torch

from synapflow_bio.bio047.char_codec import EnglishCharCodec047
from synapflow_bio.bio047.config import SynapGenesis047Config
from synapflow_bio.bio047.substrate import SynapGenesis047Substrate

from .config import Bio05Config
from .hippocampus import HippocampalIndexPool05, HipStepTelemetry


class Bio05CorticoIndexSubstrate:
    """Candidate C: Slow predictive cortex (4,096 / 131k) <-> Sparse H_idx (8,192 / 128 GABA).

    Enforces zero output bypass: retrieved 128-dim v_hat enters P_ctx_fast's dedicated
    top-down retrieval dendritic compartment via non-negative W_{hip->ctx} (514x128),
    NEVER into P_char_in (preventing off-by-one skip) and NEVER directly into P_char_out.
    """

    def __init__(self, cfg: Bio05Config | None = None, device: str | None = None) -> None:
        self.cfg = cfg or Bio05Config()
        if device is not None:
            self.cfg.device = device
        self.cfg.validate()
        self.device = torch.device(self.cfg.device)

        # Reuse S-scale slow cortex unmodified
        c047 = SynapGenesis047Config(
            seed=self.cfg.seed,
            device=self.cfg.device,
            fast_hebbian_mode="off",
            bg_drive=0.0,
            wm_policy_mode="no_wm",
            region_bg_mode="global_zero",
            t_frame=self.cfg.t_frame,
        )
        self.codec = EnglishCharCodec047(n_in_dim=self.cfg.n_char_in)
        self.cortex = SynapGenesis047Substrate(c047, codec=self.codec)
        self.hip = HippocampalIndexPool05(self.cfg, device=self.device)

        # Long-term plastic cortical integration: P_hip_val (128) -> P_ctx_fast (514), strictly >= 0 (Dale!)
        # Row-normalized non-negative dendritic projection (prevents whole-region bursting & saturation).
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(self.cfg.seed) + 777)
        w_init = torch.relu(torch.randn((self.cfg.n_ctx_fast, self.cfg.n_char_in), generator=gen, device=self.device))
        self.w_hip_to_ctx = w_init / (w_init.norm(dim=1, keepdim=True) + 1e-8)  # (514, 128) >= 0

        # Fixed sparse DFA feedback matrix B_dfa for local e-prop on W_{hip->ctx}
        b_raw = torch.randn((self.cfg.n_ctx_fast, self.cfg.vocab_size), generator=gen, device=self.device)
        b_mask = (torch.rand((self.cfg.n_ctx_fast, self.cfg.vocab_size), generator=gen, device=self.device) < 0.25).float()
        self.b_dfa_hc = b_raw * b_mask / math.sqrt(max(1.0, 0.25 * self.cfg.vocab_size))

        # Direct readout matrix for E1 echo alignment (514 -> 808) — keeps strict P_ctx -> P_char_out path!
        # We route W_{hip->ctx} retrieval drive into P_ctx_fast membrane during RET ticks 8..12.
        self.z_hip = torch.zeros(self.cfg.n_char_in, device=self.device, dtype=torch.float32)
        self.e_hip = torch.zeros((self.cfg.n_ctx_fast, self.cfg.n_char_in), device=self.device, dtype=torch.float32)
        self.in_table = self.codec.in_table(self.device)  # (101, 128)

        # Telemetry
        self.last_p_ctx = torch.full((self.cfg.vocab_size,), 1.0 / self.cfg.vocab_size, device=self.device)
        self.last_p_joint = torch.full((self.cfg.vocab_size,), 1.0 / self.cfg.vocab_size, device=self.device)
        self.last_s_perturb = 0.0
        self.last_retrieval_drive_norm = 0.0
        self._lt_snapshot: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def snapshot_long_term(self) -> dict[str, torch.Tensor]:
        """BIO-0057 Fix #3: Capture strictly long-term frozen parameters."""
        snap = {
            "w_hip_to_ctx": self.w_hip_to_ctx.clone(),
            "cortex_syn_w": self.cortex.syn_w.clone(),
            "cortex_theta": self.cortex.theta.clone(),
            "cortex_r_bar": self.cortex.r_bar.clone(),
        }
        self._lt_snapshot = snap
        return snap

    @torch.no_grad()
    def assert_long_term_frozen(self, snap: dict[str, torch.Tensor] | None = None, atol: float = 0.0) -> dict[str, float]:
        """Verify ZERO drift on long-term parameters while transient episodic state updates."""
        ref = snap or self._lt_snapshot
        if ref is None:
            raise RuntimeError("No long-term snapshot recorded")
        drifts = {
            "w_hip_to_ctx_drift": float((self.w_hip_to_ctx - ref["w_hip_to_ctx"]).abs().max().item()),
            "cortex_w_drift": float((self.cortex.syn_w - ref["cortex_syn_w"]).abs().max().item()),
            "cortex_theta_drift": float((self.cortex.theta - ref["cortex_theta"]).abs().max().item()),
            "cortex_r_bar_drift": float((self.cortex.r_bar - ref["cortex_r_bar"]).abs().max().item()),
        }
        for k, v in drifts.items():
            if v > atol:
                raise AssertionError(f"Long-term frozen violation: {k}={v:.6e} > {atol}")
        return drifts

    @torch.no_grad()
    def reset_for_new_prompt(self, keep_memories: bool = True, new_time: bool = False) -> None:
        self.cortex.reset_dynamics(reset_wm=True, reset_fast=False)
        self.z_hip.zero_()
        self.e_hip.zero_()
        # BIO-0059 Fix #1: ALWAYS clear residual prediction state across prompts/scenarios!
        unif = torch.full((self.cfg.vocab_size,), 1.0 / self.cfg.vocab_size, device=self.device, dtype=torch.float32)
        self.last_p_ctx = unif.clone()
        self.last_p_joint = unif.clone()
        self.last_s_perturb = 0.0
        self.last_retrieval_drive_norm = 0.0
        if keep_memories:
            self.hip.reset_key_context(new_time=new_time)
        else:
            self.hip.reset_episodic_transient(reset_wk_to_init=True, reset_keys=True)

    @torch.no_grad()
    def _counts_to_probs(self, counts: torch.Tensor) -> torch.Tensor:
        used = self.cfg.vocab_size * self.cfg.pop_k
        pop = counts[:used].reshape(self.cfg.vocab_size, self.cfg.pop_k).sum(dim=1)
        tot = pop.sum()
        if float(tot.item()) <= 1e-6:
            return torch.full((self.cfg.vocab_size,), 1.0 / self.cfg.vocab_size, device=self.device)
        return pop / tot

    @torch.no_grad()
    def _get_ctx_vectors(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale = float(max(1, self.cfg.t_frame))
        s_fast = (self.cortex.frame_act_accum[self.cortex.sl_ctx_fast] / scale).clone()
        s_slow = (self.cortex.frame_act_accum[self.cortex.sl_ctx_slow] / scale).clone()
        return s_slow, s_fast

    @torch.no_grad()
    def _compute_ret_drive(self, v_hat_128: torch.Tensor, ret_gain: float = 2.0, sparse_k: int = 64) -> torch.Tensor:
        """Biologically grounded sparse divisive-normalized dendritic drive onto P_ctx_fast.

        Soft floor (+0.08) ensures near-zero / unstored noise stays suppressed (never amplified!).
        Strictly zero bypass: output spikes still traverse P_ctx_fast -> W_{ctx->out} -> P_char_out.
        """
        v_norm = float(v_hat_128.abs().sum().item())
        if v_norm <= 1e-6:
            return torch.zeros(self.cfg.n_ctx_fast, device=self.device, dtype=torch.float32)
        raw = torch.relu(self.w_hip_to_ctx @ v_hat_128)
        if float(raw.max().item()) <= 1e-4:
            return torch.zeros(self.cfg.n_ctx_fast, device=self.device, dtype=torch.float32)
        k = min(int(sparse_k), self.cfg.n_ctx_fast)
        vals, idx = torch.topk(raw, k=k)
        drv = torch.zeros_like(raw)
        drv[idx] = (vals / (vals.mean() + 0.08)) * float(ret_gain)
        return drv

    @torch.no_grad()
    def step_char_frame(
        self,
        token_id: int,
        allow_hip_write: bool = True,
        allow_hip_read: bool = True,
        provenance_allow: float = 1.0,
        force_write_plateau: float | None = None,
        cut_ctx_to_out: bool = False,
        silence_char_out: bool = False,
        train_h2c: bool = False,
        ret_gain: float = 2.6,
    ) -> tuple[torch.Tensor, HipStepTelemetry]:
        """Execute one full T_frame=12 character cycle following BIO-0057 Fix #1 clock mapping.

        Ticks 1..5 : ENC half-window (compute causal error, 2x2 write using h_prev or h_new).
        Tick  6    : RET burst sub-clock (T_hip=8 LIF-WTA micro-steps inside tick 6).
        Tick  7    : P_hip_inh real GABAergic interneuron step (delay=1 from H_idx).
        Ticks 8..12: Matched E/I arrives at P_hip_val -> W_{hip->ctx} -> P_ctx_fast -> P_char_out.
        """
        c = self.cfg
        y_128 = self.in_table[int(token_id)]
        y_hat_128_prev = self.last_p_joint @ self.in_table  # (128,) causal prediction from t-1

        # Surprisal from previous frame's slow-cortex prediction (causal!)
        p_true = float(self.last_p_ctx[int(token_id)].item())
        surprisal_t = -math.log(max(p_true, 1e-6))

        # Build clean ext_current / w_override helpers compatible with SynapGenesis047Substrate
        w_ov = None
        if cut_ctx_to_out:
            w_ov = self.cortex.syn_w.clone()
            cut_mask = self.cortex.mask_src_ctx & self.cortex.mask_dst_out
            w_ov[cut_mask] = 0.0

        char_drive = self.cortex.codec.encode_char_spike(token_id, self.device)
        ext_enc = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
        ext_enc[self.cortex.sl_char_in] = char_drive

        # --- Ticks 1..5: ENC half-window (gamma_read = 0) ---
        # Also accumulate pure cortex-only prediction spikes across ticks 3..7 (BEFORE tick 8 hip arrival!)
        out_counts_ctx = torch.zeros(c.n_char_out, device=self.device, dtype=torch.float32)
        hip_tel = self.hip.encode_step_enc_window(
            y_target_v=y_128,
            y_pred_joint_v=y_hat_128_prev,
            provenance_allow=provenance_allow,
            force_write_plateau=force_write_plateau,
            allow_write=allow_hip_write,
        )
        for tick in range(1, c.t_enc_end + 1):
            spk = self.cortex.step_one_tick(ext_current=ext_enc, tick_in_frame=tick - 1, w_override=w_ov)
            if silence_char_out:
                spk[self.cortex.sl_char_out] = 0.0
            if tick >= 3:
                out_counts_ctx = out_counts_ctx + spk[self.cortex.sl_char_out]

        # --- Tick 6: RET burst sub-clock (T_hip = 8 LIF-WTA micro-steps inside tick 6) ---
        s_slow, s_fast = self._get_ctx_vectors()
        c_key = self.hip.update_key_context(s_slow, s_fast, surprisal_t=surprisal_t, drift_time=True)
        self.hip.enqueue_retrieval_burst_tick6(c_key)
        spk = self.cortex.step_one_tick(ext_current=ext_enc, tick_in_frame=5, w_override=w_ov)
        if silence_char_out:
            spk[self.cortex.sl_char_out] = 0.0
        out_counts_ctx = out_counts_ctx + spk[self.cortex.sl_char_out]

        # --- Tick 7: Real GABAergic interneuron P_hip_inh step (delay=1) ---
        self.hip.step_retrieval_interneuron_tick7()
        spk = self.cortex.step_one_tick(ext_current=ext_enc, tick_in_frame=6, w_override=w_ov)
        if silence_char_out:
            spk[self.cortex.sl_char_out] = 0.0
        out_counts_ctx = out_counts_ctx + spk[self.cortex.sl_char_out]

        # --- Ticks 8..12: Matched E/I arrives at P_hip_val -> W_{hip->ctx} -> P_ctx_fast -> P_char_out ---
        v_hat_128 = self.hip.readout_hip_val_tick8()
        out_counts_joint = torch.zeros(c.n_char_out, device=self.device, dtype=torch.float32)

        ret_drive = torch.zeros(c.n_ctx_fast, device=self.device, dtype=torch.float32)
        if allow_hip_read and float(v_hat_128.abs().sum().item()) > 1e-6:
            ret_drive = self._compute_ret_drive(v_hat_128, ret_gain=ret_gain, sparse_k=64)
            self.last_retrieval_drive_norm = float(ret_drive.norm().item())
        else:
            self.last_retrieval_drive_norm = 0.0

        ext_ret = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
        sl_cf = self.cortex.sl_ctx_fast
        sl_co = self.cortex.sl_char_out
        if allow_hip_read and self.last_retrieval_drive_norm > 0.0:
            ext_ret[sl_cf] = ret_drive
        for tick in range(c.t_hip_burst_tick + c.delay_exc, c.t_frame + 1):
            spk = self.cortex.step_one_tick(ext_current=ext_ret, tick_in_frame=tick - 1, w_override=w_ov)
            if silence_char_out:
                spk[sl_co] = 0.0
            out_counts_joint = out_counts_joint + spk[sl_co]
            if not allow_hip_read:
                out_counts_ctx = out_counts_ctx + spk[sl_co]

        p_joint = self._counts_to_probs(out_counts_joint)
        # BIO-0059 Fix #1: ALWAYS update last_p_ctx from causal cortex-only spikes (ticks 3..7, pre-hip arrival!)
        p_ctx = self._counts_to_probs(out_counts_ctx)
        # S_perturb = KL(p_joint || p_ctx): magnitude of memory influence ONLY (not correctness!)
        kl = float((p_joint * torch.log((p_joint + 1e-8) / (p_ctx + 1e-8))).sum().clamp(min=0.0).item())
        self.last_s_perturb = kl
        self.last_p_joint = p_joint
        self.last_p_ctx = p_ctx

        # Optional local e-prop/DFA learning on W_{hip->ctx} (ONLY during E1 echo / training!)
        if train_h2c and float(v_hat_128.abs().sum().item()) > 1e-6:
            self.z_hip = c.lambda_z_hip * self.z_hip + v_hat_128
            psi = torch.clamp(1.0 - (self.cortex.v[sl_cf] - self.cortex.theta[sl_cf]).abs(), min=0.0)
            self.e_hip = 0.5 * self.e_hip + psi[:, None] * self.z_hip[None, :]
            err_v = torch.zeros(c.vocab_size, device=self.device, dtype=torch.float32)
            err_v[int(token_id)] = 1.0
            err_v = err_v - p_joint
            l_sig = self.b_dfa_hc @ err_v
            self.w_hip_to_ctx = torch.clamp(
                self.w_hip_to_ctx + c.eta_hc * l_sig[:, None] * self.e_hip, 0.0, 2.0
            )

        return out_counts_joint, hip_tel

    @torch.no_grad()
    def train_echo_alignment(
        self,
        n_epochs: int = 80,
        seed: int = 201,
        cut_ctx_to_out: bool = False,
        silence_char_out: bool = False,
        ret_gain: float = 2.0,
        include_in_context: bool = True,
    ) -> dict[str, float]:
        """E1 Cold-start sensorimotor echo alignment: P_hip_val (128) -> W_{hip->ctx} -> P_ctx_fast -> P_char_out (808).

        BIO-0059 Fix #3: Uses the EXACT 5-tick RET window (ticks 8..12), real ret_gain, mixed v_scale (0.75/1.0),
        and optional random task-free ASCII prefixes (in-context echo). Zero BPTT, strictly Dale >= 0, zero bypass!
        """
        c = self.cfg
        rng = torch.Generator(device=self.device)
        rng.manual_seed(int(seed) + 1700)
        ascii_ids = [self.codec.tok_to_id[chr(ch)] for ch in range(97, 123)] + [
            self.codec.space_id,
            self.codec.tok_to_id["."],
        ]
        sl_cf = self.cortex.sl_ctx_fast
        sl_co = self.cortex.sl_char_out
        sl_ci = self.cortex.sl_char_in

        cf_lo, cf_hi = sl_cf.start, sl_cf.stop
        co_lo, co_hi = sl_co.start, sl_co.stop
        mask_c2o = (
            (self.cortex.syn_src >= cf_lo) & (self.cortex.syn_src < cf_hi)
            & (self.cortex.syn_dst >= co_lo) & (self.cortex.syn_dst < co_hi)
        )
        c2o_idx = torch.nonzero(mask_c2o, as_tuple=False).squeeze(-1)
        src_rel = self.cortex.syn_src[c2o_idx] - cf_lo
        dst_rel = self.cortex.syn_dst[c2o_idx] - co_lo
        dst_tok = dst_rel // c.pop_k

        w_ov = None
        if cut_ctx_to_out:
            w_ov = self.cortex.syn_w.clone()
            w_ov[self.cortex.mask_src_ctx & self.cortex.mask_dst_out] = 0.0

        # Also update W_{ctx_slow -> char_out}? No, keep strict P_hip_val -> W_{hip->ctx} -> P_ctx_fast -> P_char_out!
        n_ret_ticks = c.t_frame - (c.t_hip_burst_tick + c.delay_exc) + 1  # exactly 5 ticks (8..12)
        final_acc = 0.0
        for ep in range(n_epochs):
            # Cosine LR decay for stable convergence >= 95%
            cos_frac = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, n_epochs - 1)))
            perm = torch.randperm(len(ascii_ids), generator=rng, device=self.device).tolist()
            correct = 0
            for pi in perm:
                tid = ascii_ids[pi]
                self.cortex.reset_dynamics(reset_wm=True, reset_fast=False)

                # Optionally inject a short random task-free ASCII prefix (in-context regime)
                in_ctx_now = include_in_context and (float(torch.rand((), generator=rng, device=self.device).item()) < 0.5)
                if in_ctx_now:
                    p_len = 2 + int(torch.randint(0, 4, (), generator=rng, device=self.device).item())
                    for _p in range(p_len):
                        pid = ascii_ids[int(torch.randint(0, len(ascii_ids), (), generator=rng, device=self.device).item())]
                        ext_p = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
                        ext_p[sl_ci] = self.cortex.codec.encode_char_spike(pid, self.device)
                        for _pt in range(4):
                            self.cortex.step_one_tick(ext_current=ext_p, tick_in_frame=_pt, w_override=w_ov)

                # Mixed retrieval amplitude simulating real single-shot Delta-BTSP (0.75..1.0)
                v_scale = 0.75 if (ep % 2 == 1) else 1.0
                y_128 = self.in_table[tid] * v_scale
                ret_drive = self._compute_ret_drive(y_128, ret_gain=ret_gain, sparse_k=64)
                ext = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
                ext[sl_cf] = ret_drive

                # Zero frame_act_accum for clean pre-synaptic rate inside the 5-tick RET window
                self.cortex.frame_act_accum[sl_cf].zero_()
                counts = torch.zeros(c.n_char_out, device=self.device, dtype=torch.float32)
                cf_spk_sum = torch.zeros(c.n_ctx_fast, device=self.device, dtype=torch.float32)
                for _t in range(n_ret_ticks):
                    spk = self.cortex.step_one_tick(ext_current=ext, tick_in_frame=7 + _t, w_override=w_ov)
                    if silence_char_out:
                        spk[sl_co] = 0.0
                    counts = counts + spk[sl_co]
                    if _t <= n_ret_ticks - 2:
                        cf_spk_sum = cf_spk_sum + spk[sl_cf]

                p_out = self._counts_to_probs(counts)
                pred_tid = int(
                    counts[: c.vocab_size * c.pop_k].reshape(c.vocab_size, c.pop_k).sum(dim=1).argmax().item()
                )
                if float(counts.sum().item()) > 0 and pred_tid == tid:
                    correct += 1

                # Local 3-factor synaptic update on W_{ctx_fast -> char_out} (strictly zero BPTT, strictly Dale >= 0!)
                err_v = torch.zeros(c.vocab_size, device=self.device, dtype=torch.float32)
                err_v[tid] = 1.0
                err_v = err_v - p_out
                if c2o_idx.numel() > 0:
                    pre_r = cf_spk_sum[src_rel] / float(max(1, n_ret_ticks - 1))
                    d_w = (0.45 * cos_frac) * pre_r * err_v[dst_tok]
                    self.cortex.syn_w[c2o_idx] = torch.clamp(self.cortex.syn_w[c2o_idx] + d_w, 0.0, 4.0)
            final_acc = correct / float(len(ascii_ids))
        return {
            "echo_acc": float(final_acc),
            "n_chars": float(len(ascii_ids)),
            "n_c2o_syn": float(c2o_idx.numel()),
            "n_ret_ticks": float(n_ret_ticks),
        }

    @torch.no_grad()
    def eval_echo_alignment(
        self,
        cut_ctx_to_out: bool = False,
        silence_char_out: bool = False,
        custom_v128_list: list[tuple[int, torch.Tensor]] | None = None,
        ret_gain: float = 2.0,
        in_context: bool = False,
        seed: int = 201,
    ) -> float:
        """Evaluate echo emission strictly via P_hip_val -> W_{hip->ctx} -> P_ctx_fast -> P_char_out (5-tick RET window)."""
        c = self.cfg
        sl_cf = self.cortex.sl_ctx_fast
        sl_co = self.cortex.sl_char_out
        sl_ci = self.cortex.sl_char_in
        n_ret_ticks = c.t_frame - (c.t_hip_burst_tick + c.delay_exc) + 1
        ascii_ids = [self.codec.tok_to_id[chr(ch)] for ch in range(97, 123)] + [
            self.codec.space_id,
            self.codec.tok_to_id["."],
        ]
        items = [(tid, self.in_table[tid]) for tid in ascii_ids] if custom_v128_list is None else custom_v128_list
        w_ov = None
        if cut_ctx_to_out:
            w_ov = self.cortex.syn_w.clone()
            w_ov[self.cortex.mask_src_ctx & self.cortex.mask_dst_out] = 0.0
        rng = torch.Generator(device=self.device)
        rng.manual_seed(int(seed) + 9901)
        correct = 0
        for tid, y_128 in items:
            self.cortex.reset_dynamics(reset_wm=True, reset_fast=False)
            if in_context:
                p_len = 4
                for _p in range(p_len):
                    pid = ascii_ids[int(torch.randint(0, len(ascii_ids), (), generator=rng, device=self.device).item())]
                    ext_p = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
                    ext_p[sl_ci] = self.cortex.codec.encode_char_spike(pid, self.device)
                    for _pt in range(4):
                        self.cortex.step_one_tick(ext_current=ext_p, tick_in_frame=_pt, w_override=w_ov)
            ret_drive = self._compute_ret_drive(y_128, ret_gain=ret_gain, sparse_k=64)
            ext = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
            ext[sl_cf] = ret_drive
            counts = torch.zeros(c.n_char_out, device=self.device, dtype=torch.float32)
            for _t in range(n_ret_ticks):
                spk = self.cortex.step_one_tick(ext_current=ext, tick_in_frame=7 + _t, w_override=w_ov)
                if silence_char_out:
                    spk[sl_co] = 0.0
                counts = counts + spk[sl_co]
            if float(counts.sum().item()) > 0:
                pred_tid = int(
                    counts[: c.vocab_size * c.pop_k].reshape(c.vocab_size, c.pop_k).sum(dim=1).argmax().item()
                )
                if pred_tid == tid:
                    correct += 1
        return correct / float(max(1, len(items)))

    @torch.no_grad()
    def shadow_cortex_diagnostic(
        self,
        token_id: int,
        ret_gain: float = 2.0,
    ) -> dict[str, float]:
        """P0-A: Shadow forward comparison from IDENTICAL frame-start state.

        Compares the early-window proxy p_ctx_early (ticks 3..7, pre-hip arrival)
        against the TRUE counterfactual cortex-only readout p_ctx_true (ticks 8..12, allow_hip_read=False).
        Does NOT mutate object state beyond advancing along the allow_hip_read=True branch.
        """
        ctx_snap = self.cortex.snapshot_full_state()
        hip_snap = self.hip.snapshot_episodic()
        key_state = (
            self.hip.c_sal.clone(),
            self.hip.c_sal_bar.clone(),
            self.hip.c_frame.clone(),
            self.hip.c_frame_bar.clone(),
            self.hip.c_time.clone(),
            self.hip.h_prev.clone(),
            self.hip.h_prev_norm.clone(),
            self.hip.last_c_key.clone(),
            self.hip.last_v_hat.clone(),
            float(self.hip.s_prev),
            float(self.hip.s_sent_bar),
            float(self.hip.last_s_write),
            float(self.hip.last_mu_key),
            int(self.hip.last_k_act),
            float(self.hip.last_alpha_key),
            self.hip._exc_delay_val.clone(),
            self.hip._inh_interneuron_in.clone(),
            self.hip._inh_interneuron_state.clone(),
        )
        p_ctx_bak = self.last_p_ctx.clone()
        p_joint_bak = self.last_p_joint.clone()
        s_pert_bak = float(self.last_s_perturb)
        drv_bak = float(self.last_retrieval_drive_norm)

        # Branch 1: allow_hip_read=False (TRUE cortex-only counterfactual at ticks 8..12)
        out_off, _ = self.step_char_frame(token_id, allow_hip_write=False, allow_hip_read=False, ret_gain=ret_gain)
        p_ctx_true = self._counts_to_probs(out_off).clone()

        # Restore exact frame-start state
        self.cortex.restore_full_state(ctx_snap)
        self.hip.restore_episodic(hip_snap)
        (
            self.hip.c_sal, self.hip.c_sal_bar, self.hip.c_frame, self.hip.c_frame_bar,
            self.hip.c_time, self.hip.h_prev, self.hip.h_prev_norm, self.hip.last_c_key,
            self.hip.last_v_hat, self.hip.s_prev, self.hip.s_sent_bar, self.hip.last_s_write,
            self.hip.last_mu_key, self.hip.last_k_act, self.hip.last_alpha_key,
            self.hip._exc_delay_val, self.hip._inh_interneuron_in, self.hip._inh_interneuron_state,
        ) = key_state
        self.last_p_ctx = p_ctx_bak
        self.last_p_joint = p_joint_bak
        self.last_s_perturb = s_pert_bak
        self.last_retrieval_drive_norm = drv_bak

        # Branch 2: allow_hip_read=True (early proxy ticks 3..7 saved in self.last_p_ctx)
        out_on, _ = self.step_char_frame(token_id, allow_hip_write=False, allow_hip_read=True, ret_gain=ret_gain)
        p_ctx_early = self.last_p_ctx.clone()
        p_joint_on = self._counts_to_probs(out_on).clone()

        l1_div = float((p_ctx_early - p_ctx_true).abs().sum().item())
        tv_div = 0.5 * l1_div
        kl_early_true = float((p_ctx_early * torch.log((p_ctx_early + 1e-8) / (p_ctx_true + 1e-8))).sum().clamp(min=0.0).item())
        s_early = -math.log(max(float(p_ctx_early[int(token_id)].item()), 1e-6))
        s_true = -math.log(max(float(p_ctx_true[int(token_id)].item()), 1e-6))
        hip_shift_tv = 0.5 * float((p_joint_on - p_ctx_true).abs().sum().item())
        return {
            "tv_early_vs_true": tv_div,
            "l1_early_vs_true": l1_div,
            "kl_early_vs_true": kl_early_true,
            "surprisal_early": s_early,
            "surprisal_true": s_true,
            "surprisal_abs_diff": abs(s_early - s_true),
            "hip_shift_tv_true": hip_shift_tv,
        }

