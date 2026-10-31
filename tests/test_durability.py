"""Durability and idempotency: a paused run survives a restart, and actions never execute twice."""
import os
os.environ["FAKE_LLM"] = "1"
from agent import build_graph, run
from actions import ActionLedger
from llm import get_llm


def test_paused_run_survives_process_restart(tmp_path):
    db = str(tmp_path / "state.db")
    cfg = {"configurable": {"thread_id": "restart-1"}}

    first = build_graph(get_llm(), db_path=db)            # process 1: runs until the human-review pause
    first.invoke({"request": "Did we pay any vendor twice?", "audit": []}, cfg)
    assert first.get_state(cfg).next == ("human_review",)
    del first                                             # simulate a crash / redeploy

    second = build_graph(get_llm(), db_path=db)           # process 2: fresh graph, same database
    assert second.get_state(cfg).next == ("human_review",)
    second.update_state(cfg, {"approved": True})
    second.invoke(None, cfg)
    state = second.get_state(cfg).values
    steps = [s["step"] for s in state["audit"]]
    assert steps[0] == "classify" and steps[-1] == "respond"   # history from before the restart is kept
    assert state["action"]["status"] == "executed"
    assert second.ledger.count("restart-1") == 1


def test_replayed_action_is_skipped_not_repeated():
    graph = build_graph(get_llm(), db_path=":memory:")
    first, _ = run(graph, "Did we pay any vendor twice?", "replay-1", approve=True)
    again, _ = run(graph, "Did we pay any vendor twice?", "replay-1", approve=True)   # same thread, same action
    assert first["action"]["status"] == "executed"
    assert again["action"]["status"] == "duplicate_skipped"
    assert graph.ledger.count("replay-1") == 1


def test_denied_request_executes_no_action():
    graph = build_graph(get_llm(), db_path=":memory:")
    state, paused = run(graph, "Any suspicious logins?", "deny-1", approve=False)
    assert paused and graph.ledger.count("deny-1") == 0
    assert state["audit"][-2]["detail"]["status"] == "blocked_without_approval"


def test_idempotency_key_is_stable_and_order_independent():
    a = ActionLedger.key("t1", "place_payment_hold", {"x": 1, "y": [1, 2]})
    b = ActionLedger.key("t1", "place_payment_hold", {"y": [1, 2], "x": 1})
    c = ActionLedger.key("t2", "place_payment_hold", {"x": 1, "y": [1, 2]})
    assert a == b and a != c
