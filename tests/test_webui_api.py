"""API tests for SynapFlow Bio 0.2.1 independent Chinese WebUI."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webui.app import app


def test_webui_endpoints_end_to_end() -> None:
    client = TestClient(app)
    r = client.post("/api/reset")
    assert r.status_code == 200

    # Teach & closed-book test
    t = client.post("/api/teach", json={"text": "苹果", "label": "水果"})
    assert t.status_code == 200
    assert t.json()["event"]["fingerprint_ok"] is True
    assert len(t.json()["state"]["last_trace"]["spikes_by_tick"]) > 0

    q = client.post("/api/test", json={"text": "苹果"})
    assert q.status_code == 200
    assert q.json()["event"]["predicted_label"] == "水果"

    # Sequence learn & generate
    sl = client.post("/api/seq/learn", json={"text": "苹果是一种水果。"})
    assert sl.status_code == 200
    gn = client.post("/api/seq/generate", json={"prompt": "苹果", "max_len": 12})
    assert gn.status_code == 200

    # Zero-hardcoding dendritic QA
    client.post("/api/qa/episode", json={"statement": "苹果是一种水果。", "question": "苹果是什么？", "answer": "水果"})
    client.post("/api/qa/absorb", json={"text": "西瓜是一种水果。"})
    qa = client.post("/api/qa/ask", json={"text": "西瓜是什么？"})
    assert qa.status_code == 200

    # Sleep consolidation
    sp = client.post("/api/sleep/run")
    assert sp.status_code == 200
    assert sp.json()["result"]["ok"] is True

    # Bio World (MiniGrid) interactive scene + active fixation + GPU1 consolidation
    ws = client.post("/api/world/scene", json={"text": "noisy_tv"})
    assert ws.status_code == 200
    assert ws.json()["state"]["world_ui"]["include_noisy_tv"] is True
    st = client.post("/api/world/step")
    assert st.status_code == 200
    wc = client.post("/api/world/consolidate")
    assert wc.status_code == 200
    assert wc.json()["result"]["ok"] is True
