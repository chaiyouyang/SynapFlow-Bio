"""Smoke & invariant tests for SynapFlow Bio 0.4 Chinese WebUI API."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webui.app_bio04 import create_app


def test_bio04_webui_api_flow() -> None:
    app = create_app(device="cpu", sleep_device="cpu")
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "SynapFlow Bio 0.4" in r_idx.text

    r_st = client.get("/api/state")
    assert r_st.status_code == 200
    st = r_st.json()
    assert st["stats"]["n_neurons"] == 4096
    assert len(st["wm_slots"]) == 4

    # Teach assertion -> Ask question -> Hypothesis blocked -> Sleep conflict rejected
    client.post("/api/chat", json={"text": "A zorf is a fruit.", "mode": "assertion"})
    r_q = client.post("/api/chat", json={"text": "What is a zorf?", "mode": "question"})
    assert r_q.json()["entry"]["bio"] == "A fruit."
    assert r_q.json()["entry"]["stop_reason"] == "eos"

    r_hyp = client.post("/api/chat", json={"text": "A zorf is pink.", "mode": "hypothesis"})
    assert r_hyp.json()["entry"]["stored"] is False

    r_slp = client.post("/api/sleep", json={"inject_conflict": True})
    assert r_slp.json()["sleep_result"]["applied"] is False
    assert "version_conflict" in r_slp.json()["sleep_result"]["status"]
