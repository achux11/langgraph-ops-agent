# LangGraph Ops Agent

[![CI](https://github.com/achux11/langgraph-ops-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/achux11/langgraph-ops-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-green)
![Tests](https://img.shields.io/badge/tests-19%20passing-brightgreen)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)

**A LangGraph agent for back-office requests.** It sends each request to the right tool, **pauses for human approval** before acting on risky results, and logs every step so each decision can be traced. It's evaluated against a labeled golden set and tested in CI.

> "Did we pay any vendor twice?" → finds the duplicate invoices → high dollar exposure → **waits for a human** → responds, with the full audit trail.

---

## Architecture

```mermaid
flowchart LR
    A[Request] --> B[classify<br/>LLM: Qwen2.5-1.5B]
    B -->|duplicate_invoices| C[Duplicate-invoice tool]
    B -->|access_anomalies| D[Access-anomaly tool]
    B -->|policy_question| E[Policy lookup tool]
    B -->|other| F[risk gate]
    C --> F
    D --> F
    E --> F
    F -->|low risk| J[act<br/>idempotent ledger]
    F -->|high risk| G[human review<br/>graph pauses]
    G -->|approve / deny| J
    J --> H[respond]
    H --> I[(audit trail)]
    G -.checkpointed to SQLite.- K[(state.db)]
```

| Component | How it works |
|---|---|
| **State graph** | 8 nodes with conditional routing (`StateGraph`) |
| **Human-in-the-loop** | `interrupt_before=["human_review"]`. The run pauses, a person approves or denies, and the run resumes |
| **Durable checkpoints** | State is saved to SQLite (`SqliteSaver`) after every step, so a run paused for review **survives a process restart** and resumes on the same `thread_id` with its full history |
| **Idempotent actions** | Approved results trigger a side-effecting action (payment hold or security ticket). Each gets an idempotency key = hash(thread, action, payload) stored as a primary key, so a **resumed or replayed run never executes the same action twice**. Denied requests execute nothing |
| **Tool calling** | Deterministic Python tools that never change the source data |
| **Guardrails** | **Constrained label scoring**: the LLM rates only the 4 allowed labels, so it can never return an invalid route. Out-of-scope requests, unknown policies, high dollar exposure and any access anomaly all go to a human |
| **Traceability** | Every node appends `{step, detail, timestamp}` to the state's audit trail |

---

## API, Docker and monitoring

The agent runs as a **FastAPI service** so other systems (ticketing, ERP, chat) can call it.

| Endpoint | What it does |
|---|---|
| `POST /requests` | Submit a request. Runs until done, or pauses and returns `waiting_for_review` |
| `POST /requests/{id}/review` | A reviewer approves or denies; the graph resumes from its checkpoint |
| `GET /requests/{id}` | Status, response, action taken and the full audit trail |
| `GET /metrics` | Monitoring: request volume, escalation rate, approvals/denials, LLM fallbacks, median and p95 latency |
| `GET /health` | Liveness check for the container platform |

```bash
docker build -t ops-agent .
docker run -p 8000:8000 -v agent_data:/data ops-agent     # docs at http://localhost:8000/docs
```

CI runs all **19 tests** (graph, tools, durability, API), then **builds the Docker image and smoke-tests the
running container**. Deployment steps for Azure Container Apps are in [`DEPLOY.md`](DEPLOY.md).

---

## Results

Results from `run_eval.py` on a **60-request hand-labeled golden set** (4 intents, 15 each), run on a Google Colab T4 GPU:

| Metric | Value |
|---|---|
| Intent routing accuracy | **95.0%** with Qwen2.5-1.5B and constrained label scoring (baseline: **51.7%** when Qwen2.5-0.5B generated free-text labels) |
| Invalid LLM outputs | **0** by design: the model only scores the 4 allowed labels, so it cannot return an unknown route |
| Escalated to human review | **48 of 60** (risky results and out-of-scope requests wait for a person) |
| Median end-to-end latency | **~1.6 s** per request |

`run_eval.py` also logs tokens and estimated cost per request.

---

## Sample run (`FAKE_LLM=1 python demo.py`)

```text
Request : Did we pay any vendor twice this quarter?
Intent  : duplicate_invoices
Human   : paused for review -> APPROVED
Trail   : classify -> tool:duplicate_invoices -> risk_gate -> human_review -> act:place_payment_hold -> respond

Request : What is the rule for expenses above 5000?
Intent  : policy_question
Human   : not needed (low risk)
Trail   : classify -> tool:policy -> risk_gate -> act -> respond

Request : Who logged into the ERP at 3am?
Intent  : access_anomalies
Human   : paused for review -> DENIED
Response: Escalated: waiting for or denied human approval.
```

---

## Testing and CI

| Layer | What's covered |
|---|---|
| **Unit tests** (`tests/test_tools.py`, 4) | Duplicate detection, clean-data case, anomaly detection, policy fallback |
| **Integration tests** (`tests/test_graph.py`, 5) | The full graph end to end: routing, human approve and deny, low-risk path skips review, out-of-scope escalation, audit trail on every run |
| **Durability tests** (`tests/test_durability.py`, 4) | A paused run survives a simulated restart and resumes with its history; a replayed action is skipped, not repeated; a denied request executes no action; idempotency keys are stable |
| **CI** (`.github/workflows/ci.yml`) | GitHub Actions runs all tests on every push with a fake LLM, so no model download is needed |
| **LLM eval** (`run_eval.py`) | Golden-set accuracy, escalations, latency, tokens and cost with the real model |

---

## Quick start

```bash
git clone https://github.com/achux11/langgraph-ops-agent.git
cd langgraph-ops-agent
pip install -r requirements.txt

FAKE_LLM=1 pytest -v        # 19 tests, no model download
FAKE_LLM=1 python demo.py   # instant demo
python run_eval.py          # real LLM evaluation (GPU recommended, e.g. Google Colab T4)
```

## Operating it
See **[RUNBOOK.md](RUNBOOK.md)** for what a healthy run looks like, why requests escalate, how to resume a paused run, common failures, and a safe change checklist.

## Project structure

```
agent.py        LangGraph state graph, risk gate, human-in-the-loop, SQLite checkpoints, audit trail
actions.py      Idempotent action ledger (payment hold, security ticket)
llm.py          Qwen2.5 classifier with constrained label scoring + fake LLM for tests
tools.py        Duplicate invoices, access anomalies, policy lookup
data.py         Synthetic invoices, access logs, policies (no real data)
run_eval.py     60-case golden-set evaluation
demo.py         3-request walkthrough with decision trail
RUNBOOK.md      Operating guide: escalations, paused runs, failures, safe changes
tests/          Unit + integration tests
```

## Design choices
- **Small open model, scored instead of generated:** Qwen2.5-1.5B runs on a free GPU, so there are no API costs and no data leaves the machine. In a first version the 0.5B model *generated* labels and reached only 51.7% routing accuracy. Switching to constrained label scoring (rank the 4 allowed labels by log-probability) fixed the failure mode.
- **Deterministic tools:** the LLM only decides which tool to run. Numbers come from code, not generated text, which removes hallucination risk for facts.
- **Pause before acting:** risky actions need a recorded human decision, which suits regulated and finance workflows.

## Next steps
- Add an LLM-as-a-judge step to grade response quality
- Add a review UI on top of the persisted state
- Expose the agent as an MCP server so other assistants can call it

---
**Author:** Achintya Vamshi Nudurupati · [GitHub @achux11](https://github.com/achux11) · [LinkedIn](https://linkedin.com/in/achintya11)
All data is synthetic.
