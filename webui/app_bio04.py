"""FastAPI backend for SynapFlow Bio 0.4 Chinese WebUI (port 7862).

Strictly:
  - Runs the real Scale S `UnifiedBioSubstrate` (`cuda:0`) + `ShadowSleepConsolidator` (`cuda:1`).
  - Zero fake neural activity, zero hardcoded semantic replies.
  - English-only neural input/output with Chinese operator UI.
  - Leaves legacy Bio 0.3 WebUI (port 7861) completely untouched.
"""

from __future__ import annotations

import copy
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.bio04_english_tasks import bootstrap_seen_english_training
from synapflow_bio.bio04.config import Bio04Config, Provenance
from synapflow_bio.bio04.sleep_shadow import ShadowSleepConsolidator
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate
from synapflow_bio.gpu.device import query_gpu_stats

STATIC_DIR = Path(__file__).resolve().parent / "static_bio04"
RESULTS_DIR = ROOT / "results" / "bio_0.4"


class ChatRequest(BaseModel):
    text: str
    mode: str = "assertion"  # assertion | question | hypothesis | quote


class SleepRequest(BaseModel):
    inject_conflict: bool = False


class RollbackRequest(BaseModel):
    snapshot_id: str | None = None


class Bio04Runtime:
    def __init__(self, device: str | None = None, sleep_device: str = "cuda:1") -> None:
        self.lock = threading.Lock()
        use_dev = device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.cfg = Bio04Config(device=use_dev, sleep_device=sleep_device, seed=201)
        self.sub = UnifiedBioSubstrate(self.cfg)
        self.boot_info = bootstrap_seen_english_training(self.sub)
        self.sleep = ShadowSleepConsolidator(device=sleep_device, min_free_mib=self.cfg.sleep_min_free_mib)
        self.dialogue: list[dict[str, Any]] = []
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.save_snapshot("genesis")

    def save_snapshot(self, label: str = "manual") -> dict[str, Any]:
        sid = f"{label}_{int(time.time() * 1000)}"
        snap = {
            "id": sid,
            "label": label,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "version_id": int(self.sub.version_id),
            "mature_fp16": self.sub.mature_fingerprint()[:16],
            "ep_active_count": int(self.sub.ep_active.sum().item()),
            "ep_active": self.sub.ep_active.detach().cpu().clone(),
            "ep_key_ent": self.sub.ep_key_ent.detach().cpu().clone(),
            "ep_key_op": self.sub.ep_key_op.detach().cpu().clone(),
            "ep_ctx_sig": self.sub.ep_ctx_sig.detach().cpu().clone(),
            "ep_seq_w": self.sub.ep_seq_w.detach().cpu().clone(),
            "ep_ent_seq_w": self.sub.ep_ent_seq_w.detach().cpu().clone(),
            "ep_span_attr_vec": self.sub.ep_span_attr_vec.detach().cpu().clone(),
            "ep_attr_op_slot": self.sub.ep_attr_op_slot.detach().cpu().clone(),
            "ep_suppressed_by": self.sub.ep_suppressed_by.detach().cpu().clone(),
            "ep_timestamp": self.sub.ep_timestamp.detach().cpu().clone(),
            "ep_write_cursor": int(self.sub.ep_write_cursor),
            "ep_correction_count": int(self.sub.ep_correction_count),
            "wm_z": self.sub.wm_z.detach().cpu().clone(),
            "wm_q": self.sub.wm_q.detach().cpu().clone(),
            "wm_last_read": self.sub.wm_last_read.detach().cpu().clone(),
            "wm_prov": [copy.copy(p) for p in self.sub.wm_prov],
            "wm_last_gate_state": list(self.sub.wm_last_gate_state),
        }
        self.snapshots[sid] = snap
        # Keep bounded last 10 snapshots
        if len(self.snapshots) > 10:
            oldest = next(iter(self.snapshots))
            if oldest != sid:
                del self.snapshots[oldest]
        return {"id": sid, "label": label, "version_id": snap["version_id"], "mature_fp16": snap["mature_fp16"]}

    def rollback(self, sid: str | None = None) -> dict[str, Any]:
        if not self.snapshots:
            return {"ok": False, "error": "no_snapshots"}
        key = sid if (sid and sid in self.snapshots) else list(self.snapshots.keys())[-1]
        sn = self.snapshots[key]
        dev = self.sub.device
        self.sub.ep_active.copy_(sn["ep_active"].to(dev))
        self.sub.ep_key_ent.copy_(sn["ep_key_ent"].to(dev))
        self.sub.ep_key_op.copy_(sn["ep_key_op"].to(dev))
        self.sub.ep_ctx_sig.copy_(sn["ep_ctx_sig"].to(dev))
        self.sub.ep_seq_w.copy_(sn["ep_seq_w"].to(dev))
        self.sub.ep_ent_seq_w.copy_(sn["ep_ent_seq_w"].to(dev))
        self.sub.ep_span_attr_vec.copy_(sn["ep_span_attr_vec"].to(dev))
        self.sub.ep_attr_op_slot.copy_(sn["ep_attr_op_slot"].to(dev))
        self.sub.ep_suppressed_by.copy_(sn["ep_suppressed_by"].to(dev))
        self.sub.ep_timestamp.copy_(sn["ep_timestamp"].to(dev))
        self.sub.ep_write_cursor = sn["ep_write_cursor"]
        self.sub.ep_correction_count = sn["ep_correction_count"]
        self.sub.wm_z.copy_(sn["wm_z"].to(dev))
        self.sub.wm_q.copy_(sn["wm_q"].to(dev))
        self.sub.wm_last_read.copy_(sn["wm_last_read"].to(dev))
        self.sub.wm_prov = [copy.copy(p) for p in sn["wm_prov"]]
        self.sub.wm_last_gate_state = list(sn["wm_last_gate_state"])
        self.sub.version_id = sn["version_id"]
        return {"ok": True, "restored": key, "version_id": self.sub.version_id, "mature_fp16": self.sub.mature_fingerprint()[:16]}

    def load_benchmarks(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in ("u0_results.json", "u1_u2_results.json", "u3_u4_results.json", "sleep_soak.json"):
            p = RESULTS_DIR / name
            if p.exists():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if name == "u0_results.json":
                        out["u0"] = {
                            "ms_per_tick": round(sum(r["ms_per_tick"] for r in raw["scale_s_throughput"]) / len(raw["scale_s_throughput"]), 3),
                            "peak_vram_mib": max(r["peak_vram_mib"] for r in raw["scale_s_throughput"]),
                            "gap_mean": raw["gap_wm_02b_mean"],
                            "p05_fake_dual": raw["p05_dual_source"]["same_entity_100x_fake_dual"],
                            "bio04_r100": raw["attribution_100round"]["bio04_result"]["final"],
                        }
                    elif name == "u1_u2_results.json":
                        out["u1_u2"] = raw["means"]
                    elif name == "u3_u4_results.json":
                        out["u3_u4"] = raw["means"]
                    elif name == "sleep_soak.json":
                        out["sleep_soak"] = {
                            "cycles": raw["n_cycles_completed"],
                            "applied": raw["sleep_applied_runs"],
                            "rejected": raw["sleep_rejected_conflicts"],
                            "anchors_ok": raw["all_anchors_4of4"],
                            "fp_ok": raw["all_mature_fp_ok"],
                            "nan_hits": raw["total_nan_hits"],
                        }
                except Exception:
                    pass
        return out

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            wm_slots = []
            for s in range(self.cfg.n_wm_slots):
                wm_slots.append({
                    "slot": s,
                    "z": round(float(self.sub.wm_z[s].item()), 4),
                    "mode": self.sub.wm_last_gate_state[s],
                    "last_read_frame": int(self.sub.wm_last_read[s].item()),
                    "src_rel": round(self.sub.wm_prov[s].src_rel, 2),
                    "write_perm": self.sub.wm_prov[s].write_perm,
                })
            # Real recent spike rate sample per population
            act = self.sub.prev_frame_act.detach().cpu()
            pop_rates = {
                "P_vis": round(float(act[self.sub.sl_vis].mean().item()), 4),
                "P_char_in": round(float(act[self.sub.sl_char_in].mean().item()), 4),
                "P_ctx": round(float(act[self.sub.sl_ctx].mean().item()), 4),
                "R_wm": round(float(act[self.sub.sl_wm].mean().item()), 4),
                "R_ep": round(float(act[self.sub.sl_ep].mean().item()), 4),
                "P_char_out": round(float(act[self.sub.sl_char_out].mean().item()), 4),
                "P_inh": round(float(act[self.sub.sl_inh].mean().item()), 4),
            }
            return {
                "version": "0.4.0-rc1",
                "language": "English Only (Chinese UI)",
                "boot_info": self.boot_info,
                "stats": self.sub.stats(),
                "wm_slots": wm_slots,
                "pop_rates": pop_rates,
                "sleep_stats": {
                    "applied": self.sleep.applied_runs,
                    "rejected_conflicts": self.sleep.rejected_conflicts,
                    "skipped_low_vram": self.sleep.skipped_low_vram,
                    "total_runs": self.sleep.total_runs,
                },
                "gpu_stats": query_gpu_stats(),
                "snapshots": [
                    {"id": v["id"], "label": v["label"], "timestamp": v["timestamp"], "version_id": v["version_id"], "ep_active_count": v["ep_active_count"], "mature_fp16": v["mature_fp16"]}
                    for v in self.snapshots.values()
                ],
                "dialogue": self.dialogue[-30:],
                "benchmarks": self.load_benchmarks(),
            }


def create_app(device: str | None = None, sleep_device: str = "cuda:1") -> FastAPI:
    app = FastAPI(title="SynapFlow Bio 0.4 中文实验控制台")
    rt = Bio04Runtime(device=device, sleep_device=sleep_device)
    app.state.rt = rt

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/state")
    def api_state() -> JSONResponse:
        return JSONResponse(rt.get_state())

    @app.post("/api/chat")
    def api_chat(req: ChatRequest) -> JSONResponse:
        text = req.text.strip()
        if not text:
            return JSONResponse({"ok": False, "error": "empty_text"}, status_code=400)
        with rt.lock:
            mode = req.mode
            if mode == "question":
                res = rt.sub.answer_question(text, provenance=Provenance.USER_QUESTION)
                entry = {
                    "ts": time.strftime("%H:%M:%S"),
                    "mode": mode,
                    "user": text,
                    "bio": res.text,
                    "stop_reason": res.stop_reason,
                    "autonomous_stop": res.autonomous_stop,
                    "engram_id": res.top_engram_id,
                    "score": res.top_score,
                    "op_sim": res.op_sim,
                    "src_rel": res.provenance.src_rel,
                    "write_perm": res.provenance.write_perm,
                }
            else:
                prov = {
                    "assertion": Provenance.USER_ASSERTION,
                    "hypothesis": Provenance.USER_HYPOTHESIS,
                    "quote": Provenance.USER_QUOTE,
                }.get(mode, Provenance.USER_ASSERTION)
                info = rt.sub.ingest_statement(text, provenance=prov)
                entry = {
                    "ts": time.strftime("%H:%M:%S"),
                    "mode": mode,
                    "user": text,
                    "bio": info.get("ack_text") or ("已写入情景突触" if info["stored"] else f"未晋升事实 ({info['reason']})"),
                    "stored": info["stored"],
                    "engram_id": info["engram_id"],
                    "wm_slot": info["wm_slot"],
                    "was_dedup": info["was_dedup"],
                    "is_correction": info.get("is_correction", False),
                    "suppressed_ids": info.get("suppressed_ids", []),
                    "write_perm": prov.value,
                }
            rt.dialogue.append(entry)
        return JSONResponse({"ok": True, "entry": entry, "state": rt.get_state()})

    @app.post("/api/sleep")
    def api_sleep(req: SleepRequest) -> JSONResponse:
        with rt.lock:
            inject = (rt.sub.version_id - 1) if req.inject_conflict else None
            sr = rt.sleep.run_shadow_cycle(rt.sub, inject_conflict_version=inject)
        return JSONResponse({"ok": True, "sleep_result": sr, "state": rt.get_state()})

    @app.post("/api/wm/reset")
    def api_wm_reset() -> JSONResponse:
        with rt.lock:
            rt.sub.reset_wm()
        return JSONResponse({"ok": True, "state": rt.get_state()})

    @app.post("/api/snapshot/save")
    def api_snap_save() -> JSONResponse:
        with rt.lock:
            sn = rt.save_snapshot("manual")
        return JSONResponse({"ok": True, "snapshot": sn, "state": rt.get_state()})

    @app.post("/api/snapshot/rollback")
    def api_snap_rollback(req: RollbackRequest) -> JSONResponse:
        with rt.lock:
            res = rt.rollback(req.snapshot_id)
        return JSONResponse({"ok": res["ok"], "result": res, "state": rt.get_state()})

    return app
