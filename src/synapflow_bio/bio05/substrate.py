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
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(self.cfg.seed) + 9101)
        w_init = torch.rand((self.cfg.n_ctx_fast, self.cfg.n_char_in), generator=gen, device=self.device) * 0.08
        self.w_hip_to_ctx = w_init  # (514, 128) >= 0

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

        # --- Tick 6: RET burst sub-clock (T_hip = 8 LIF-WTA micro-steps inside tick 6) ---
        s_slow, s_fast = self._get_ctx_vectors()
        c_key = self.hip.update_key_context(s_slow, s_fast, surprisal_t=surprisal_t, drift_time=True)
        self.hip.enqueue_retrieval_burst_tick6(c_key)
        spk = self.cortex.step_one_tick(ext_current=ext_enc, tick_in_frame=5, w_override=w_ov)
        if silence_char_out:
            spk[self.cortex.sl_char_out] = 0.0

        # --- Tick 7: Real GABAergic interneuron P_hip_inh step (delay=1) ---
        self.hip.step_retrieval_interneuron_tick7()
        spk = self.cortex.step_one_tick(ext_current=ext_enc, tick_in_frame=6, w_override=w_ov)
        if silence_char_out:
            spk[self.cortex.sl_char_out] = 0.0

        # --- Ticks 8..12: Matched E/I arrives at P_hip_val -> W_{hip->ctx} -> P_ctx_fast -> P_char_out ---
        v_hat_128 = self.hip.readout_hip_val_tick8()
        out_counts_joint = torch.zeros(c.n_char_out, device=self.device, dtype=torch.float32)
        out_counts_ctx = torch.zeros(c.n_char_out, device=self.device, dtype=torch.float32)

        ret_drive = torch.zeros(c.n_ctx_fast, device=self.device, dtype=torch.float32)
        if allow_hip_read and float(v_hat_128.abs().sum().item()) > 1e-6:
            ret_drive = torch.relu(self.w_hip_to_ctx @ v_hat_128) * ret_gain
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
                out_counts_ctx = out_counts_joint

        p_joint = self._counts_to_probs(out_counts_joint)
        p_ctx = self._counts_to_probs(out_counts_ctx) if not allow_hip_read else self.last_p_ctx
        # S_perturb = KL(p_joint || p_ctx): magnitude of memory influence ONLY (not correctness!)
        kl = float((p_joint * torch.log((p_joint + 1e-8) / (p_ctx + 1e-8))).sum().clamp(min=0.0).item())
        self.last_s_perturb = kl
        self.last_p_joint = p_joint
        if not allow_hip_read:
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
        n_epochs: int = 8,
        seed: int = 201,
        cut_ctx_to_out: bool = False,
        silence_char_out: bool = False,
    ) -> dict[str, float]:
        """E1 Cold-start sensorimotor echo alignment: P_hip_val (128) -> P_ctx_fast -> P_char_out (808).

        Uses ONLY task-free random ASCII single characters (zero fact knowledge).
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

        # Direct local e-prop/DFA update of both W_{hip->ctx} and W_{ctx_fast -> char_out}
        # Find exact mask of W_{ctx_fast -> char_out} inside cortex sparse graph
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

        final_acc = 0.0
        for ep in range(n_epochs):
            frac = 1.0 - 0.85 * (ep / max(1, n_epochs - 1))
            perm = torch.randperm(len(ascii_ids), generator=rng, device=self.device).tolist()
            correct = 0
            for pi in perm:
                tid = ascii_ids[pi]
                self.cortex.reset_dynamics(reset_wm=True, reset_fast=False)
                y_128 = self.in_table[tid]
                y_centered = y_128 - y_128.mean()
                ret_drive = torch.relu(self.w_hip_to_ctx @ y_128) * 1.8
                ext = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
                ext[sl_cf] = ret_drive
                counts = torch.zeros(c.n_char_out, device=self.device, dtype=torch.float32)
                for _t in range(6):
                    spk = self.cortex.step_one_tick(ext_current=ext, tick_in_frame=_t, w_override=w_ov)
                    if silence_char_out:
                        spk[sl_co] = 0.0
                    counts = counts + spk[sl_co]

                p_out = self._counts_to_probs(counts)
                pred_tid = int(
                    counts[: c.vocab_size * c.pop_k].reshape(c.vocab_size, c.pop_k).sum(dim=1).argmax().item()
                )
                if float(counts.sum().item()) > 0 and pred_tid == tid:
                    correct += 1

                # Local 3-factor / DFA update with cosine decay (strictly zero BPTT, strictly Dale >= 0!)
                err_v = torch.zeros(c.vocab_size, device=self.device, dtype=torch.float32)
                err_v[tid] = 1.0
                err_v = err_v - p_out
                if c2o_idx.numel() > 0:
                    pre_r = self.cortex.frame_act_accum[cf_lo + src_rel] / 6.0
                    d_w = (0.25 * frac) * pre_r * err_v[dst_tok]
                    self.cortex.syn_w[c2o_idx] = torch.clamp(self.cortex.syn_w[c2o_idx] + d_w, 0.0, 4.0)
                l_sig = self.b_dfa_hc @ err_v
                self.w_hip_to_ctx = torch.clamp(
                    self.w_hip_to_ctx + (0.015 * frac) * l_sig[:, None] * y_centered[None, :], 0.0, 1.5
                )
            final_acc = correct / float(len(ascii_ids))
        return {"echo_acc": float(final_acc), "n_chars": float(len(ascii_ids)), "n_c2o_syn": float(c2o_idx.numel())}

    @torch.no_grad()
    def eval_echo_alignment(
        self,
        cut_ctx_to_out: bool = False,
        silence_char_out: bool = False,
        custom_v128_list: list[tuple[int, torch.Tensor]] | None = None,
    ) -> float:
        """Evaluate echo emission strictly via P_hip_val -> W_{hip->ctx} -> P_ctx_fast -> P_char_out."""
        c = self.cfg
        sl_cf = self.cortex.sl_ctx_fast
        sl_co = self.cortex.sl_char_out
        if custom_v128_list is None:
            ascii_ids = [self.codec.tok_to_id[chr(ch)] for ch in range(97, 123)] + [
                self.codec.space_id,
                self.codec.tok_to_id["."],
            ]
            items = [(tid, self.in_table[tid]) for tid in ascii_ids]
        else:
            items = custom_v128_list
        w_ov = None
        if cut_ctx_to_out:
            w_ov = self.cortex.syn_w.clone()
            w_ov[self.cortex.mask_src_ctx & self.cortex.mask_dst_out] = 0.0
        correct = 0
        for tid, y_128 in items:
            self.cortex.reset_dynamics(reset_wm=True, reset_fast=False)
            ret_drive = torch.relu(self.w_hip_to_ctx @ y_128) * 1.8
            ext = torch.zeros(self.cortex.n_total, device=self.device, dtype=torch.float32)
            ext[sl_cf] = ret_drive
            counts = torch.zeros(c.n_char_out, device=self.device, dtype=torch.float32)
            for _t in range(6):
                spk = self.cortex.step_one_tick(ext_current=ext, tick_in_frame=_t, w_override=w_ov)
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
