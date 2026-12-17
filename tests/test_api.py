"""API tests with the keyword FakeLLM (set FAKE_LLM=1), so CI needs no model download."""
import importlib
import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_LLM", "1")
    monkeypatch.setenv("AGENT_DB", str(tmp_path / "api.db"))
    import api
    importlib.reload(api)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_high_risk_request_waits_for_review_then_resumes(client):
    r = client.post("/requests", json={"request": "Did we pay any vendor twice this quarter?"}).json()
    assert r["status"] == "waiting_for_review" and r["intent"] == "duplicate_invoices"
    done = client.post(f"/requests/{r['thread_id']}/review", json={"approve": True, "reviewer": "ap_lead"}).json()
    assert done["status"] == "completed" and done["action"] is not None
    assert [s["step"] for s in done["audit"]][-1] == "respond"


def test_denied_request_executes_nothing(client):
    r = client.post("/requests", json={"request": "Who logged into the ERP at 3am?"}).json()
    done = client.post(f"/requests/{r['thread_id']}/review", json={"approve": False, "reviewer": "secops"}).json()
    assert done["action"] is None and done["response"].startswith("Escalated")


def test_review_twice_is_rejected(client):
    r = client.post("/requests", json={"request": "Did we pay any vendor twice?"}).json()
    client.post(f"/requests/{r['thread_id']}/review", json={"approve": True, "reviewer": "a"})
    again = client.post(f"/requests/{r['thread_id']}/review", json={"approve": True, "reviewer": "a"})
    assert again.status_code == 409


def test_unknown_thread_and_bad_input(client):
    assert client.get("/requests/nope").status_code == 404
    assert client.post("/requests", json={"request": "x"}).status_code == 422


def test_metrics_track_volume_and_escalations(client):
    client.post("/requests", json={"request": "Did we pay any vendor twice?"})
    client.post("/requests", json={"request": "What is the rule for expenses above 5000?"})
    m = client.get("/metrics").json()
    assert m["requests"] == 2 and 0 < m["escalation_rate"] <= 1 and m["latency_ms_median"] is not None
