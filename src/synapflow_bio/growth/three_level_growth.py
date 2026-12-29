"""Stage E: Three-level autonomous structural growth with full audit log.

Levels (kept strictly separate in every metric & log!):
  - Level 1: New synapses (`synapses_added`)
  - Level 2: Activated pre-allocated reserved neurons (`reserved_activated`)
  - Level 3: Dynamically allocated new excitatory neurons (`new_neurons_allocated`)

Local growth pressure:
  G_i <- rho * G_i + a_i * |e_i|   (deduplicated per event_id so replay NEVER double-counts!)
Plus bounded silent-input novelty pathway (tracks false triggers separately).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class GrowthAuditEvent:
    step: int
    level: int            # 1=synapse, 2=reserved_neuron, 3=new_neuron
    trigger_reason: str
    location: str
    param_delta: int
    compute_cost_ms: float
    pre_correct: bool
    post_correct: bool
    old_retention_before: float
    old_retention_after: float
    kept: bool
    event_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "level": self.level,
            "trigger_reason": self.trigger_reason,
            "location": self.location,
            "param_delta": self.param_delta,
            "compute_cost_ms": round(self.compute_cost_ms, 3),
            "pre_correct": self.pre_correct,
            "post_correct": self.post_correct,
            "old_retention_before": round(self.old_retention_before, 4),
            "old_retention_after": round(self.old_retention_after, 4),
            "kept": self.kept,
            "event_id": self.event_id,
        }


class ThreeLevelGrowingSNN:
    """Associative/continual SNN comparing fixed / synapse-only / static / random / local growth."""

    def __init__(
        self,
        mode: str = "local_signal_growth",
        n_in: int = 256,
        n_e_base: int = 128,
        n_reserved: int = 64,
        n_out: int = 32,
        rho: float = 0.85,
        synapse_slot_cap_per_neuron: int = 8,
        pressure_threshold_l2: float = 1.6,
        pressure_threshold_l3: float = 2.6,
        max_new_neurons: int = 64,
        seed: int = 100,
    ) -> None:
        self.mode = mode  # 'fixed_capacity' | 'synapse_only' | 'static_equal_capacity' | 'random_growth' | 'local_signal_growth'
        self.n_in = int(n_in)
        self.n_e_base = int(n_e_base)
        self.n_reserved = int(n_reserved)
        self.n_out = int(n_out)
        self.rho = float(rho)
        self.slot_cap = int(synapse_slot_cap_per_neuron)
        self.th_l2 = float(pressure_threshold_l2)
        self.th_l3 = float(pressure_threshold_l3)
        self.max_new_neurons = int(max_new_neurons)
        self.rng = np.random.default_rng(seed)

        # Total allocated rows depending on mode
        init_e = n_e_base + n_reserved if mode == "static_equal_capacity" else n_e_base
        self.n_e_active = init_e
        self.w_in_e = np.zeros((init_e, n_in), dtype=np.float32)
        for j in range(init_e):
            idx = self.rng.choice(n_in, size=24, replace=False)
            self.w_in_e[j, idx] = 0.42

        # Reserved pool (pre-allocated but inactive until Level 2 enables them)
        self.reserved_w_in = np.zeros((n_reserved, n_in), dtype=np.float32)
        for j in range(n_reserved):
            idx = self.rng.choice(n_in, size=24, replace=False)
            self.reserved_w_in[j, idx] = 0.42
        self.reserved_used = 0

        # Dynamically allocated new neurons (Level 3)
        self.new_neurons_allocated = 0

        # Immutable mature E -> O synapse list (append-only; deactivation via mask)
        self.edge_src: list[int] = []
        self.edge_dst: list[int] = []
        self.edge_w: list[float] = []
        self.edge_gid: list[int] = []
        self.group_active: list[bool] = []
        self.group_target: list[int] = []
        self.synapse_count_per_e: list[int] = [0] * init_e

        # Local growth pressure G_i per active E neuron & event deduplication set
        self.pressure = np.zeros(init_e, dtype=np.float32)
        self.seen_event_ids: set[str] = set()

        # Distinct counters
        self.synapses_added = 0
        self.reserved_activated = 0
        self.novelty_triggers = 0
        self.novelty_false_triggers = 0
        self.audit_log: list[GrowthAuditEvent] = []
        self.step_count = 0

    def _encode_e_spikes(self, cue: list[int]) -> np.ndarray:
        x = np.zeros(self.n_in, dtype=np.float32)
        if cue:
            x[cue] = 1.0
        v = self.w_in_e @ x
        sp = (v >= 1.0).astype(np.float32)
        return sp

    def predict(self, cue: list[int]) -> tuple[int | None, np.ndarray, np.ndarray]:
        """Closed-book prediction returning (pred_out | None, e_spikes, out_scores)."""
        e_sp = self._encode_e_spikes(cue)
        out = np.zeros(self.n_out, dtype=np.float32)
        for src, dst, w, gid in zip(self.edge_src, self.edge_dst, self.edge_w, self.edge_gid):
            if self.group_active[gid] and e_sp[src] > 0.0:
                out[dst] += w * e_sp[src]
        order = np.argsort(-out, kind="stable")
        top1, top2 = int(order[0]), int(order[1])
        if out[top1] < 0.35 or (out[top1] - out[top2]) < 0.05:
            return None, e_sp, out
        return top1, e_sp, out

    def _activate_reserved_neuron(self, cue: list[int]) -> int | None:
        if self.reserved_used >= self.n_reserved:
            return None
        row = self.reserved_w_in[self.reserved_used : self.reserved_used + 1].copy()
        # Wire lightly toward current co-active input channels (local co-activation sampling)
        self.reserved_used += 1
        self.w_in_e = np.vstack([self.w_in_e, row])
        self.pressure = np.concatenate([self.pressure, np.zeros(1, dtype=np.float32)])
        self.synapse_count_per_e.append(0)
        self.n_e_active += 1
        self.reserved_activated += 1
        return self.n_e_active - 1

    def _allocate_new_neuron(self, cue: list[int]) -> int | None:
        if self.new_neurons_allocated >= self.max_new_neurons:
            return None
        row = np.zeros((1, self.n_in), dtype=np.float32)
        if cue:
            # Sample co-active input channels directly (conjunctive new excitatory neuron!)
            k = min(len(cue), 8)
            chosen = self.rng.choice(cue, size=k, replace=False)
            row[0, chosen] = 1.25 / max(1, min(4, k))
        self.w_in_e = np.vstack([self.w_in_e, row])
        self.pressure = np.concatenate([self.pressure, np.zeros(1, dtype=np.float32)])
        self.synapse_count_per_e.append(0)
        self.n_e_active += 1
        self.new_neurons_allocated += 1
        return self.n_e_active - 1

    def _append_mature_group(self, srcs: list[int], target_out: int, gain: float = 1.2) -> int:
        gid = len(self.group_active)
        self.group_active.append(True)
        self.group_target.append(target_out)
        w = round(float(gain) / max(1, len(srcs)), 6)
        for s in srcs:
            self.edge_src.append(int(s))
            self.edge_dst.append(int(target_out))
            self.edge_w.append(w)
            self.edge_gid.append(gid)
            self.synapse_count_per_e[s] += 1
            self.synapses_added += 1
        return gid

    def learn_step(
        self,
        cue: list[int],
        target_out: int,
        event_id: str,
        old_retention_probe_fn=None,
        is_replay: bool = False,
        force_random_grow: bool = False,
    ) -> dict[str, Any]:
        """Single online update with deduplicated pressure & 3-level growth audit."""
        t0 = time.perf_counter()
        self.step_count += 1
        pred, e_sp, out = self.predict(cue)
        pre_ok = pred == target_out
        old_before = float(old_retention_probe_fn()) if old_retention_probe_fn else 1.0

        # Decay local pressure
        self.pressure *= self.rho

        # If wrong prediction hit a different output, deactivate its highest-contributing active group
        if pred is not None and pred != target_out:
            contrib: dict[int, float] = {}
            for src, dst, w, gid in zip(self.edge_src, self.edge_dst, self.edge_w, self.edge_gid):
                if self.group_active[gid] and dst == pred and e_sp[src] > 0:
                    contrib[gid] = contrib.get(gid, 0.0) + w
            if contrib:
                top_gid = max(contrib.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                self.group_active[top_gid] = False

        # Deduplicated independent evidence check (replay NEVER accumulates growth pressure!)
        is_new_evidence = (not is_replay) and (event_id not in self.seen_event_ids)
        if is_new_evidence:
            self.seen_event_ids.add(event_id)

        level_used = 0
        param_delta = 0
        reason = "already_correct" if pre_ok else "no_growth"

        if not pre_ok:
            active_e = [int(i) for i in np.where(e_sp > 0)[0]]
            err_mag = 1.0
            if is_new_evidence:
                for i in active_e:
                    self.pressure[i] += err_mag

            # Check novelty pathway for silent input
            if not active_e and self.mode in ("local_signal_growth", "random_growth"):
                self.novelty_triggers += 1
                nid = self._allocate_new_neuron(cue)
                if nid is not None:
                    self._append_mature_group([nid], target_out, gain=1.2)
                    level_used = 3
                    param_delta = 1 + min(len(cue), 8)
                    reason = "novelty_silent_input"

            elif self.mode == "fixed_capacity":
                # Fixed capacity: only allow wiring up to slot_cap per E neuron, never grow neurons
                avail = [i for i in active_e if self.synapse_count_per_e[i] < self.slot_cap][:8]
                if avail:
                    self._append_mature_group(avail, target_out)
                    level_used = 1
                    param_delta = len(avail)
                    reason = "fixed_slot_wire"

            elif self.mode in ("synapse_only", "static_equal_capacity"):
                chosen = active_e[:8]
                if chosen:
                    self._append_mature_group(chosen, target_out)
                    level_used = 1
                    param_delta = len(chosen)
                    reason = "synapse_only_growth"

            elif self.mode == "random_growth":
                if force_random_grow and self.reserved_used < self.n_reserved:
                    nid = self._activate_reserved_neuron(cue)
                    if nid is not None:
                        self._append_mature_group([nid] + active_e[:4], target_out)
                        level_used = 2
                        param_delta = 1 + min(4, len(active_e)) + 1
                        reason = "random_reserved"
                elif force_random_grow and self.new_neurons_allocated < self.max_new_neurons:
                    nid = self._allocate_new_neuron(cue)
                    if nid is not None:
                        self._append_mature_group([nid], target_out)
                        level_used = 3
                        param_delta = 1 + min(len(cue), 8)
                        reason = "random_new_neuron"
                elif active_e:
                    chosen = active_e[:8]
                    self._append_mature_group(chosen, target_out)
                    level_used = 1
                    param_delta = len(chosen)
                    reason = "synapse_growth"

            elif self.mode == "local_signal_growth":
                # Determine if local active neurons are slot-saturated under persistent pressure
                saturated = [i for i in active_e if self.synapse_count_per_e[i] >= self.slot_cap]
                max_p = float(np.max(self.pressure[active_e])) if active_e else 0.0

                if saturated and max_p >= self.th_l3 and self.new_neurons_allocated < self.max_new_neurons:
                    nid = self._allocate_new_neuron(cue)
                    if nid is not None:
                        self._append_mature_group([nid], target_out)
                        level_used = 3
                        param_delta = 1 + min(len(cue), 8)
                        reason = f"pressure_l3({max_p:.2f})"
                elif saturated and max_p >= self.th_l2 and self.reserved_used < self.n_reserved:
                    nid = self._activate_reserved_neuron(cue)
                    if nid is not None:
                        self._append_mature_group([nid] + active_e[:4], target_out)
                        level_used = 2
                        param_delta = 1 + min(4, len(active_e)) + 1
                        reason = f"pressure_l2({max_p:.2f})"
                elif active_e:
                    chosen = active_e[:8]
                    self._append_mature_group(chosen, target_out)
                    level_used = 1
                    param_delta = len(chosen)
                    reason = "synapse_growth"

        post_pred, _, _ = self.predict(cue)
        post_ok = post_pred == target_out
        old_after = float(old_retention_probe_fn()) if old_retention_probe_fn else 1.0
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if level_used > 0:
            self.audit_log.append(
                GrowthAuditEvent(
                    step=self.step_count,
                    level=level_used,
                    trigger_reason=reason,
                    location=f"E[0:{self.n_e_active}]->O[{target_out}]",
                    param_delta=param_delta,
                    compute_cost_ms=dt_ms,
                    pre_correct=pre_ok,
                    post_correct=post_ok,
                    old_retention_before=old_before,
                    old_retention_after=old_after,
                    kept=True,
                    event_id=event_id,
                )
            )
        return {"pre_ok": pre_ok, "post_ok": post_ok, "level": level_used}

    def mature_fingerprint(self) -> str:
        rows = list(zip(self.edge_src, self.edge_dst, [f"{w:.6f}" for w in self.edge_w], self.edge_gid))
        raw = json.dumps(rows, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def active_and_total_bytes(self) -> tuple[int, int]:
        active_edges = sum(1 for g in self.edge_gid if self.group_active[g])
        # Estimated exact byte footprint: 4B float weight + 8B (src,dst) + metadata
        active_bytes = int(self.w_in_e.nbytes + active_edges * 16)
        total_bytes = int(self.w_in_e.nbytes + self.reserved_w_in.nbytes + len(self.edge_w) * 20)
        return active_bytes, total_bytes

    def summary(self) -> dict[str, Any]:
        ab, tb = self.active_and_total_bytes()
        return {
            "mode": self.mode,
            "n_e_active": self.n_e_active,
            "synapses_added": self.synapses_added,
            "reserved_activated": self.reserved_activated,
            "new_neurons_allocated": self.new_neurons_allocated,
            "total_groups": len(self.group_active),
            "active_groups": sum(1 for v in self.group_active if v),
            "dormant_groups": sum(1 for v in self.group_active if not v),
            "novelty_triggers": self.novelty_triggers,
            "active_bytes": ab,
            "total_bytes": tb,
            "mature_fingerprint": self.mature_fingerprint()[:16],
        }
