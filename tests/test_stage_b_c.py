"""Unit tests for Stage B (GPU associative memory), Stage C (sequence SNN & zero-hardcoding QA)."""

from __future__ import annotations

import pathlib

import pytest
import torch

from synapflow_bio.encoding.sparse_cue import generate_sparse_cues, drop_active_bits, generate_unseen_cues
from synapflow_bio.gpu.associative_gpu import GpuAssociativeMemory
from synapflow_bio.language.char_codec import DynamicSparseCharCodec
from synapflow_bio.language.dendritic_qa import DendriticOperatorQA
from synapflow_bio.language.sequence_snn import MultiTimescaleSequenceSNN


def test_zero_hardcoded_semantic_rules_in_src() -> None:
    """Enforce BIO-0002 hard ban on hardcoded semantic keywords inside src/synapflow_bio/."""
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src" / "synapflow_bio"
    forbidden = ["是什么", "高于", "喜欢吃", "比谁高", "属于什么"]
    hits = []
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for term in forbidden:
            if term in text:
                hits.append((str(py_file), term))
    assert not hits, f"Forbidden hardcoded semantic literals found in src/synapflow_bio/: {hits}"


def test_gpu_associative_memory_stage_b(tmp_path) -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    mem = GpuAssociativeMemory(n_in=256, n_e=512, n_out=256, seed=100, device=dev)
    cues = generate_sparse_cues(n_cues=32, n_channels=256, active_k=16, max_overlap=4, seed=101)
    targets = generate_sparse_cues(n_cues=32, n_channels=256, active_k=16, max_overlap=4, seed=202)
    unseen = generate_unseen_cues(cues, n_unseen=16, n_channels=256, active_k=16, max_overlap=4, seed=303)

    cb = torch.zeros((32, 256), dtype=torch.float32, device=mem.device)
    for i, t in enumerate(targets):
        cb[i, t] = 1.0 / (len(t) ** 0.5)
        mem.teach_association(cues[i], t)

    fp_before = mem.mature_fingerprint()
    hits = sum(1 for i in range(32) if mem.predict_best_match(cues[i], cb, min_score=0.72, min_margin=0.28)[0] == i)
    fp_unseen = sum(1 for u in unseen if mem.predict_best_match(u, cb, min_score=0.72, min_margin=0.28)[0] is not None)
    assert hits >= 28
    assert fp_unseen <= 2

    snap = tmp_path / "assoc.json"
    mem.save_snapshot(snap)
    reloaded = GpuAssociativeMemory.load_snapshot(snap, device=dev)
    assert reloaded.mature_fingerprint() == fp_before
    assert reloaded.predict_best_match(cues[0], cb, min_score=0.72, min_margin=0.28)[0] == 0


def test_char_codec_determinism_and_frozen_vocab() -> None:
    c = DynamicSparseCharCodec(seed=123)
    a = c.register_char("苹")
    b = c.register_char("果")
    assert len(a) == 16 and len(b) == 16 and a != b
    c.frozen = True
    assert c.encode_char("未", allow_register=False) == c.char_to_channels["<UNK>"]
    assert c.unknown_count == 1


def test_sequence_snn_learn_and_generate() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    snn = MultiTimescaleSequenceSNN(n_in=256, n_e=256, n_i=64, ticks_per_char=4, lr_local=0.14, seed=42, device=dev)
    for _ in range(18):
        snn.learn_sentence("苹果是一种水果。")
    res = snn.eval_sentence("苹果是一种水果。")
    assert res["accuracy"] >= 0.5
    gen = snn.generate("苹果", max_len=16)
    assert gen["steps"] <= 16
    assert gen["stop_reason"] in {"eos", "low_confidence", "repetition_suppressed", "max_len"}


def test_dendritic_qa_unseen_entity_transfer() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    qa = DendriticOperatorQA(dim=512, seed=42, device=dev)
    # Teach operator pattern from seen entities (zero hardcoded strings!)
    for s, q, a in [
        ("苹果是一种水果。", "苹果是什么？", "水果"),
        ("香蕉是一种水果。", "香蕉是什么？", "水果"),
        ("小猫喜欢吃鱼。", "小猫喜欢吃什么？", "鱼"),
        ("小狗喜欢吃肉。", "小狗喜欢吃什么？", "肉"),
    ]:
        qa.observe_statement_and_query_episode(s, q, a)

    # Test transfer to unseen entity "西瓜" and "老虎"
    qa.absorb_fact("西瓜是一种水果。")
    ans = qa.answer_query("西瓜是什么？", min_content_sim=0.15, min_op_sim=0.10, min_total_score=0.05, min_margin=0.0)
    assert not ans["refused"]
    assert "水果" in (ans["answer"] or "")
