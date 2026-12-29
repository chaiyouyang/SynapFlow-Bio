"""FastAPI backend for SynapFlow Bio 0.2.1 independent Chinese WebUI.

STRICT HONESTY:
  - 100% real live neural activity from BioNetwork (CPU/GPU) + MultiTimescaleSequenceSNN (GPU 0)
    + DendriticOperatorQA (zero hardcoded semantic rules!).
  - On-demand async sleep verification runs on GPU 1 (`RTX 3080 Ti`).
  - Zero fabricated spikes, zero hardcoded `if "是什么"` rules!
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from synapflow_bio.bio03.config import Bio03Config
from synapflow_bio.bio03.kernel_gpu import Bio03Kernel
from synapflow_bio.bio03.minigrid_world import BioWorldMiniGrid
from synapflow_bio.bio03.sleep_consolidator import run_bio03_consolidation_cycle
from synapflow_bio.core.config import BioConfig
from synapflow_bio.encoding.chinese import ChineseSparseEncoder
from synapflow_bio.gpu.associative_gpu import GpuAssociativeMemory
from synapflow_bio.gpu.device import query_gpu_stats
from synapflow_bio.language.dendritic_qa import DendriticOperatorQA
from synapflow_bio.language.sequence_snn import MultiTimescaleSequenceSNN
from synapflow_bio.memory.manager import BioNetwork
from synapflow_bio.sleep.worker_gpu1 import run_sleep_consolidation_on_device
from synapflow_bio.visualization.state_exporter import export_webui_state

STATIC_DIR = Path(__file__).parent / "static"
STATE_DIR = Path(os.environ.get("SYNAPFLOW_BIO_STATE_DIR", "/data/synapflow-bio/runs/webui_bio021"))
STATE_DIR.mkdir(parents=True, exist_ok=True)


class TeachRequest(BaseModel):
    text: str
    label: str


class TextRequest(BaseModel):
    text: str


class GenerateRequest(BaseModel):
    prompt: str
    max_len: int = 24


class QaEpisodeRequest(BaseModel):
    statement: str
    question: str
    answer: str


class SnapshotRequest(BaseModel):
    name: str = "demo"


class RollbackRequest(BaseModel):
    version_id: str


def _make_runtime():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "bio1_chinese_webui.yaml"
    cfg = BioConfig.from_yaml(cfg_path) if cfg_path.exists() else BioConfig()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    net = BioNetwork(cfg)
    encoder = ChineseSparseEncoder(n_channels=cfg.n_in, active_k=16, seed=cfg.seed)
    seq_snn = MultiTimescaleSequenceSNN(
        n_in=256, n_e=512, n_i=128, ticks_per_char=4, seed=cfg.seed, device=dev
    )
    dend_qa = DendriticOperatorQA(dim=512, seed=cfg.seed, device=dev)
    gpu_mem = GpuAssociativeMemory(n_in=256, n_e=512, n_out=256, seed=cfg.seed, device=dev)
    bio03_kernel = Bio03Kernel(Bio03Config(seed=cfg.seed, device=dev))
    world, world_tgt = BioWorldMiniGrid.make_stage3_strict_2x2(seed=cfg.seed)
    return {
        "cfg": cfg,
        "device": dev,
        "net": net,
        "encoder": encoder,
        "seq_snn": seq_snn,
        "dend_qa": dend_qa,
        "gpu_mem": gpu_mem,
        "bio03_kernel": bio03_kernel,
        "world": world,
        "world_mode": "strict_2x2",
        "world_target": world_tgt,
        "taught_pairs": {},        # Used ONLY for computing closed-book retention score metric (NEVER read by predict!)
        "qa_episodes": 0,
        "last_trace": None,
        "last_event": None,
        "last_surprisal": None,
        "last_sleep": {"status": "idle", "device": "cuda:1" if torch.cuda.device_count() >= 2 else "cpu"},
        "teach_total": 0,
        "teach_hit_after": 0,
        "seq_sentences_learned": 0,
        "seq_last_acc": 0.0,
        "gpu_mem_cues": [],
        "gpu_mem_targets": [],
    }


RT = _make_runtime()
LOCK = asyncio.Lock()

app = FastAPI(title="SynapFlow Bio 0.2.1 中文实验控制台")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _compute_metrics() -> dict[str, Any]:
    net: BioNetwork = RT["net"]
    encoder: ChineseSparseEncoder = RT["encoder"]
    pairs: dict[str, int] = RT["taught_pairs"]
    if pairs:
        hits = 0
        for txt, target_id in pairs.items():
            cue = encoder.encode(txt)
            tr = net.predict(cue)
            if (not tr.refused) and tr.predicted_out == target_id:
                hits += 1
        ret = round(hits / len(pairs), 4)
    else:
        hits = 0
        ret = 0.0
    return {
        "teach_total": RT["teach_total"],
        "learning_success_rate": round(RT["teach_hit_after"] / max(1, RT["teach_total"]), 4) if RT["teach_total"] else 0.0,
        "retention_hits": hits,
        "retention_total": len(pairs),
        "retention_rate": ret,
        "seq_sentences_learned": RT["seq_sentences_learned"],
        "seq_last_acc": RT["seq_last_acc"],
        "qa_episodes": RT["qa_episodes"],
        "qa_slots": len(RT["dend_qa"].slot_keys),
        "device": RT["device"],
    }


def _full_state() -> dict[str, Any]:
    base = export_webui_state(
        RT["net"],
        metrics=_compute_metrics(),
        last_trace=RT["last_trace"],
        last_event=RT["last_event"],
    )
    base["gpus"] = query_gpu_stats()
    base["last_surprisal"] = RT["last_surprisal"]
    base["last_sleep"] = RT["last_sleep"]
    base["seq_vocab_size"] = len(RT["seq_snn"].codec.char_order)
    base["seq_chars_seen"] = RT["seq_snn"].total_chars_seen
    base["seq_deliveries"] = RT["seq_snn"].total_deliveries
    base["dendritic_qa_slots"] = len(RT["dend_qa"].slot_keys)
    base["dendritic_qa_mode"] = "零硬编码树突乘法门控（禁止 if '是什么'）"
    base["bio03_telemetry"] = RT["bio03_kernel"].telemetry()
    base["world_ui"] = RT["world"].render_ui_grid()
    base["world_mode"] = RT["world_mode"]
    return base


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/state")
async def get_state():
    async with LOCK:
        return _full_state()


@app.post("/api/teach")
async def teach_assoc(req: TeachRequest):
    async with LOCK:
        text = req.text.strip()
        label = req.label.strip()
        if not text or not label:
            raise HTTPException(400, "输入文本与目标标签均不能为空")
        net: BioNetwork = RT["net"]
        enc: ChineseSparseEncoder = RT["encoder"]
        cue = enc.encode(text)
        target_out = net.label_registry.get_or_register(label)
        try:
            res = net.teach(cue, target_out=target_out, note=f"{text} → {label}", record_v_limit=6)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

        post_tr = net.predict(cue, record_v_limit=6)
        ok_after = (not post_tr.refused) and (post_tr.predicted_out == target_out)
        RT["taught_pairs"][text] = target_out
        RT["teach_total"] += 1
        if ok_after:
            RT["teach_hit_after"] += 1

        # Mirror into GPU 0 associative memory for GPU 1 sleep replay verification
        tgt_bits = enc.encode(f"LBL:{label}")
        RT["gpu_mem"].teach_association(cue, tgt_bits)
        RT["gpu_mem_cues"].append(cue)
        RT["gpu_mem_targets"].append(tgt_bits)

        RT["last_trace"] = res.pre_trace.to_compact_dict()
        RT["last_event"] = {
            "type": "teach",
            "text": text,
            "label": label,
            "version_id": res.version_id,
            "was_correct_before": res.was_correct_before,
            "is_correction": res.is_correction,
            "ok_after": ok_after,
            "added_group_id": res.added_group_id,
            "added_edges": len(res.added_edges),
            "deactivated_groups": res.deactivated_groups,
            "fingerprint_ok": res.fingerprint_ok,
        }
        return {"event": RT["last_event"], "state": _full_state()}


@app.post("/api/test")
async def test_closed_book(req: TextRequest):
    async with LOCK:
        text = req.text.strip()
        if not text:
            raise HTTPException(400, "测试文本不能为空")
        net: BioNetwork = RT["net"]
        enc: ChineseSparseEncoder = RT["encoder"]
        cue = enc.encode(text)
        tr = net.predict(cue, record_v_limit=6)
        pred_label = net.label_registry.get_label(tr.predicted_out) if not tr.refused else None
        RT["last_trace"] = tr.to_compact_dict()
        RT["last_event"] = {
            "type": "closed_book_test",
            "text": text,
            "predicted_label": pred_label,
            "predicted_out": tr.predicted_out,
            "refused": tr.refused,
            "refusal_reason": tr.refusal_reason,
            "margin": tr.margin,
            "deliveries": tr.deliveries,
            "e_spikes": tr.e_spike_total,
            "i_spikes": tr.i_spike_total,
        }
        return {"event": RT["last_event"], "state": _full_state()}


@app.post("/api/seq/learn")
async def seq_learn(req: TextRequest):
    async with LOCK:
        text = req.text.strip()
        if not text:
            raise HTTPException(400, "原文不能为空")
        res = RT["seq_snn"].learn_sentence(text, allow_register=True)
        RT["seq_sentences_learned"] += 1
        RT["seq_last_acc"] = res["accuracy"]
        RT["last_surprisal"] = {
            "text": text,
            "chars": [r["target_char"] for r in res["records"]],
            "surprisals": res["surprisals"],
            "accuracy": res["accuracy"],
            "preds": [r["pred_char"] or "拒" for r in res["records"]],
        }
        RT["last_event"] = {
            "type": "seq_learn",
            "text": text,
            "accuracy": res["accuracy"],
            "mean_surprisal": res["mean_surprisal"],
            "steps": res["steps"],
        }
        return {"result": res, "state": _full_state()}


@app.post("/api/seq/generate")
async def seq_generate(req: GenerateRequest):
    async with LOCK:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(400, "提示文本不能为空")
        gen = RT["seq_snn"].generate(prompt, max_len=max(1, min(32, req.max_len)))
        RT["last_event"] = {"type": "seq_generate", **gen}
        return {"result": gen, "state": _full_state()}


@app.post("/api/qa/episode")
async def qa_episode(req: QaEpisodeRequest):
    async with LOCK:
        res = RT["dend_qa"].observe_statement_and_query_episode(
            req.statement.strip(), req.question.strip(), req.answer.strip()
        )
        RT["qa_episodes"] += 1
        RT["last_event"] = {"type": "qa_episode", "statement": req.statement, "question": req.question, "answer": req.answer, **res}
        return {"result": res, "state": _full_state()}


@app.post("/api/qa/absorb")
async def qa_absorb(req: TextRequest):
    async with LOCK:
        sid = RT["dend_qa"].absorb_fact(req.text.strip())
        RT["last_event"] = {"type": "qa_absorb", "statement": req.text.strip(), "slot_id": sid}
        return {"slot_id": sid, "state": _full_state()}


@app.post("/api/qa/ask")
async def qa_ask(req: TextRequest):
    async with LOCK:
        res = RT["dend_qa"].answer_query(
            req.text.strip(),
            min_content_sim=0.15,
            min_op_sim=0.10,
            min_total_score=0.04,
            min_margin=0.0,
        )
        RT["last_event"] = {"type": "qa_ask", "question": req.text.strip(), **res}
        return {"result": res, "state": _full_state()}


@app.post("/api/sleep/run")
async def sleep_run():
    async with LOCK:
        gpu_mem: GpuAssociativeMemory = RT["gpu_mem"]
        cues = RT["gpu_mem_cues"][-32:]
        tgts = RT["gpu_mem_targets"][-32:]
        dev = "cuda:1" if torch.cuda.device_count() >= 2 else "cpu"
        with tempfile.TemporaryDirectory(dir=str(STATE_DIR)) as td:
            snap_p = Path(td) / "parent.json"
            gpu_mem.save_snapshot(snap_p)
            prop = run_sleep_consolidation_on_device(
                str(snap_p), cues, tgts, parent_version_id=RT["net"].current_version_id, device=dev
            )
        RT["last_sleep"] = prop
        RT["last_event"] = {"type": "sleep_consolidation", **prop}
        return {"result": prop, "state": _full_state()}


@app.post("/api/pause")
async def pause_net():
    async with LOCK:
        RT["net"].paused = True
        return _full_state()


@app.post("/api/resume")
async def resume_net():
    async with LOCK:
        RT["net"].paused = False
        return _full_state()


@app.post("/api/rollback")
async def rollback_net(req: RollbackRequest):
    async with LOCK:
        try:
            info = RT["net"].rollback(req.version_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        RT["last_event"] = {"type": "rollback", **info}
        return {"info": info, "state": _full_state()}


@app.post("/api/snapshot/save")
async def save_snap(req: SnapshotRequest):
    async with LOCK:
        safe = "".join(c for c in req.name if c.isalnum() or c in "-_") or "demo"
        path = STATE_DIR / f"{safe}.json"
        info = RT["net"].save_snapshot(path)
        RT["last_event"] = {"type": "snapshot_save", **info}
        return {"info": info, "state": _full_state()}


@app.get("/api/snapshots")
async def list_snaps():
    files = sorted(p.stem for p in STATE_DIR.glob("*.json"))
    return {"snapshots": files}


@app.post("/api/snapshot/load")
async def load_snap(req: SnapshotRequest):
    async with LOCK:
        safe = "".join(c for c in req.name if c.isalnum() or c in "-_") or "demo"
        path = STATE_DIR / f"{safe}.json"
        if not path.exists():
            raise HTTPException(404, f"快照不存在: {safe}")
        RT["net"] = BioNetwork.load_snapshot(path)
        RT["last_event"] = {"type": "snapshot_load", "name": safe}
        return {"state": _full_state()}


@app.post("/api/world/scene")
async def world_scene(req: TextRequest):
    async with LOCK:
        mode = req.text.strip()
        seed = int(time.time() * 1000) % 10000
        if mode == "absent_target":
            w = BioWorldMiniGrid.make_stage3_absent_target(seed=seed)
            tgt = None
        elif mode == "noisy_tv":
            w = BioWorldMiniGrid(width=5, height=3, seed=seed, include_noisy_tv=True)
            from synapflow_bio.bio03.minigrid_world import SceneObjectSpec
            w.reset_with_objects([SceneObjectSpec((1, 1), "red", "circle"), SceneObjectSpec((3, 0), "blue", "square")])
            tgt = None
        elif mode == "left_train":
            w = BioWorldMiniGrid.make_stage1_left_or_right("red", "circle", side="left", seed=seed)
            tgt = (0, 0)
        elif mode == "right_test":
            w = BioWorldMiniGrid.make_stage1_left_or_right("red", "circle", side="right", seed=seed)
            tgt = (3, 0)
        else:
            w, tgt = BioWorldMiniGrid.make_stage3_strict_2x2(seed=seed)
            mode = "strict_2x2"
        RT["world"] = w
        RT["world_mode"] = mode
        RT["world_target"] = tgt
        return {"state": _full_state()}


@app.post("/api/world/step")
async def world_step():
    async with LOCK:
        w: BioWorldMiniGrid = RT["world"]
        k: Bio03Kernel = RT["bio03_kernel"]
        # Pick next fixation strictly using visual peripheral salience (NO target coordinates!)
        sal = w.observe_peripheral_salience()
        gy, gx = (w.gaze_p[1], w.gaze_p[0])
        # Scan cyclically across salient cells
        coords = [(x, y) for y in range(w.height) for x in range(w.width) if sal[y, x] > 0.1]
        if coords:
            cur = (gx, gy)
            nxt = coords[(coords.index(cur) + 1) % len(coords)] if cur in coords else coords[0]
        else:
            nxt = ((gx + 1) % w.width, gy)
        obs_t = torch.from_numpy(w.observe_entangled_vector())
        fovea = w.action_fixate(nxt)
        obs_next = torch.from_numpy(w.observe_entangled_vector())
        step_info = k.step_sensory_frame_predict_dynamic(obs_t, action_id=1, vis_next_true=obs_next, source="REAL_ENV")
        key_v = torch.zeros(64, device=k.device)
        key_v[:8] = torch.from_numpy(fovea).to(k.device)
        kn = float(torch.linalg.norm(key_v).item())
        if kn > 1e-6:
            key_v /= kn
        k.record_episodic(key_v, key_v, event_id=f"w_{k.frame_cursor}_{nxt}", source="REAL_ENV")
        RT["last_event"] = {"type": "world_fixate", "gaze_p": list(nxt), **step_info}
        return {"result": RT["last_event"], "state": _full_state()}


@app.post("/api/world/consolidate")
async def world_consolidate():
    async with LOCK:
        k: Bio03Kernel = RT["bio03_kernel"]
        dev = "cuda:1" if torch.cuda.device_count() >= 2 else "cpu"
        vp = [(e.key_vec, e.val_vec) for e in list(k.episodic_pool)[-4:]]
        res = run_bio03_consolidation_cycle(k, vp, device=dev)
        RT["last_sleep"] = res
        return {"result": res, "state": _full_state()}


@app.post("/api/reset")
async def reset_all():
    async with LOCK:
        RT.clear()
        RT.update(_make_runtime())
        return _full_state()
