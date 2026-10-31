"""Side-effecting actions, made idempotent.

The read-only tools in tools.py never change anything. The actions here do (they place a payment hold or open a
security ticket), so they must be safe to retry: if a run is resumed after a crash, or the same step is replayed,
the action must not happen twice.

Every action gets an idempotency key = hash(thread_id, action name, payload). The ledger is a SQLite table with that
key as its primary key, so a second attempt with the same key is recorded as a duplicate and skipped.
"""
import hashlib
import json
import sqlite3
import time


class ActionLedger:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS actions ("
            " idempotency_key TEXT PRIMARY KEY, thread_id TEXT, action TEXT, payload TEXT, created_at REAL)"
        )
        self.conn.commit()

    @staticmethod
    def key(thread_id: str, action: str, payload: dict) -> str:
        raw = json.dumps({"thread": thread_id, "action": action, "payload": payload}, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def execute(self, thread_id: str, action: str, payload: dict) -> dict:
        k = self.key(thread_id, action, payload)
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO actions VALUES (?, ?, ?, ?, ?)",
            (k, thread_id, action, json.dumps(payload, sort_keys=True), time.time()),
        )
        self.conn.commit()
        status = "executed" if cur.rowcount == 1 else "duplicate_skipped"
        return {"action": action, "idempotency_key": k, "status": status}

    def count(self, thread_id: str | None = None) -> int:
        if thread_id is None:
            return self.conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM actions WHERE thread_id = ?", (thread_id,)).fetchone()[0]


def plan_action(intent: str, result: dict):
    """Map a tool result to the action it calls for, or None for read-only answers."""
    if intent == "duplicate_invoices" and result.get("duplicate_groups", 0) > 0:
        return "place_payment_hold", {"invoice_groups": result.get("examples", [])}
    if intent == "access_anomalies" and result.get("anomalies", 0) > 0:
        return "open_security_ticket", {"users": result.get("users", [])}
    return None
