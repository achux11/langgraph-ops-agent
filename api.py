"""REST API for the agent, so business systems (ticketing, ERP, chat) can call it.

  POST /requests                    submit a request -> runs until done or paused for human review
  POST /requests/{thread_id}/review approve or deny a paused request -> resumes the graph
  GET  /requests/{thread_id}        status, response and full audit trail
  GET  /metrics                     monitoring: volume, escalation rate, latency, LLM fallbacks
  GET  /health                      liveness check for the container platform

Run locally:  FAKE_LLM=1 uvicorn api:app --reload      (docs at http://localhost:8000/docs)
"""
import os
import statistics
import time
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import build_graph
from llm import get_llm

DB_PATH = os.getenv("AGENT_DB", "agent_state.db")
app = FastAPI(title="LangGraph Ops Agent", version="1.0")
graph = build_graph(get_llm(), db_path=DB_PATH)

# In-memory monitoring counters (reset on restart; a production setup would export these to Azure Monitor/Prometheus)
METRICS = {"requests": 0, "escalated": 0, "approved": 0, "denied": 0, "llm_fallbacks": 0, "latency_ms": []}


class SubmitIn(BaseModel):
    request: str = Field(min_length=3, max_length=500, examples=["Did we pay any vendor twice this quarter?"])


class ReviewIn(BaseModel):
    approve: bool
    reviewer: str = Field(min_length=1, max_length=100)


def _cfg(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def _view(thread_id):
    snap = graph.get_state(_cfg(thread_id))
    if not snap.values:
        raise HTTPException(404, "Unknown thread_id")
    v = snap.values
    status = "waiting_for_review" if snap.next == ("human_review",) else "completed"
    return {"thread_id": thread_id, "status": status, "intent": v.get("intent"), "high_risk": v.get("high_risk"),
            "response": v.get("response"), "action": v.get("action"), "audit": v.get("audit", [])}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/requests", status_code=201)
def submit(body: SubmitIn):
    thread_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    graph.invoke({"request": body.request, "audit": []}, _cfg(thread_id))
    METRICS["latency_ms"].append(round((time.perf_counter() - t0) * 1000, 1))
    METRICS["requests"] += 1
    out = _view(thread_id)
    usage = graph.get_state(_cfg(thread_id)).values.get("usage", {})
    METRICS["llm_fallbacks"] += int(bool(usage.get("fallback")))
    METRICS["escalated"] += int(out["status"] == "waiting_for_review")
    return out


@app.post("/requests/{thread_id}/review")
def review(thread_id: str, body: ReviewIn):
    current = _view(thread_id)
    if current["status"] != "waiting_for_review":
        raise HTTPException(409, "This request is not waiting for review")
    graph.update_state(_cfg(thread_id), {"approved": body.approve})
    graph.invoke(None, _cfg(thread_id))
    METRICS["approved" if body.approve else "denied"] += 1
    out = _view(thread_id)
    out["reviewer"] = body.reviewer
    return out


@app.get("/requests/{thread_id}")
def get_request(thread_id: str):
    return _view(thread_id)


@app.get("/metrics")
def metrics():
    lat = METRICS["latency_ms"]
    n = METRICS["requests"]
    return {"requests": n,
            "escalation_rate": round(METRICS["escalated"] / n, 3) if n else 0.0,
            "approved": METRICS["approved"], "denied": METRICS["denied"],
            "llm_fallbacks": METRICS["llm_fallbacks"],
            "latency_ms_median": statistics.median(lat) if lat else None,
            "latency_ms_p95": sorted(lat)[max(0, int(len(lat) * 0.95) - 1)] if lat else None}
