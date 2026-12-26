"""SQLite schema + concurrency-safe data-access helpers.

One physical database (config.DB_PATH) holds business data (customers, tickets,
stored_facts, orders) plus audit/workflow tables (actions_log, approvals, responses).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    id          TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    subject     TEXT NOT NULL,
    status      TEXT NOT NULL,        -- open | resolved | escalated
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stored_facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    fact        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id              TEXT PRIMARY KEY,
    customer_id     TEXT NOT NULL REFERENCES customers(id),
    item            TEXT NOT NULL,
    amount          REAL NOT NULL,
    status          TEXT NOT NULL,    -- delivered | in_transit | lost | processing
    carrier         TEXT,
    tracking_number TEXT,
    last_scan       TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS actions_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT,
    customer_id TEXT,
    action      TEXT NOT NULL,
    payload     TEXT,
    result      TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT NOT NULL,
    action      TEXT NOT NULL,
    payload     TEXT,
    status      TEXT NOT NULL,        -- pending | approved | rejected
    decided_by  TEXT,
    created_at  TEXT NOT NULL,
    decided_at  TEXT
);

CREATE TABLE IF NOT EXISTS responses (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT NOT NULL,
    customer_id TEXT,
    ticket_id   TEXT,
    reply       TEXT NOT NULL,
    citations   TEXT,
    created_at  TEXT NOT NULL
);
"""


def now() -> str:
    """UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> sqlite3.Connection:
    """Open a WAL-mode connection with row access by name and FK enforcement."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
    except sqlite3.OperationalError:
        pass
    return conn


def init_db() -> None:
    """Create all tables if they don't already exist (idempotent)."""
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def has_seed_data() -> bool:
    """Return True if at least one customer exists in the database."""
    init_db()
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM customers").fetchone()
    return bool(row and row["c"] > 0)


def log_action(
    action: str,
    payload: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    thread_id: str | None = None,
    customer_id: str | None = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO actions_log (thread_id, customer_id, action, payload, result, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                thread_id,
                customer_id,
                action,
                json.dumps(payload) if payload is not None else None,
                json.dumps(result) if result is not None else None,
                now(),
            ),
        )


def record_approval(thread_id: str, action: str, payload: dict[str, Any]) -> int:
    """Get-or-create a pending approval row (idempotent across LangGraph resumes)."""
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM approvals WHERE thread_id = ? AND action = ? AND status = 'pending'"
            " ORDER BY id DESC LIMIT 1",
            (thread_id, action),
        ).fetchone()
        if existing:
            return int(existing["id"])
        cur = conn.execute(
            "INSERT INTO approvals (thread_id, action, payload, status, created_at)"
            " VALUES (?, ?, ?, 'pending', ?)",
            (thread_id, action, json.dumps(payload), now()),
        )
        return int(cur.lastrowid)


def get_pending_approvals() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, thread_id, action, payload, created_at FROM approvals"
            " WHERE status = 'pending' ORDER BY id"
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d["payload"]) if d["payload"] else {}
        out.append(d)
    return out


def get_recent_approvals(limit: int = 10) -> list[dict[str, Any]]:
    """Return recently decided approvals for staff audit visibility."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, thread_id, action, payload, status, decided_by, created_at, decided_at"
            " FROM approvals WHERE status != 'pending' ORDER BY decided_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d["payload"]) if d["payload"] else {}
        out.append(d)
    return out


def has_issued_refund(order_id: str) -> bool:
    """Return True if a refund was already issued for this order."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM actions_log WHERE action = 'issue_refund'"
            " AND json_extract(payload, '$.order_id') = ?",
            (order_id,),
        ).fetchone()
    return bool(row and row["c"] > 0)


def latest_response_for_thread(thread_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT reply, citations, created_at FROM responses WHERE thread_id = ?"
            " ORDER BY id DESC LIMIT 1",
            (thread_id,),
        ).fetchone()
    return dict(row) if row else None


def decide_approval(approval_id: int, approved: bool, decided_by: str = "human") -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE approvals SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
            ("approved" if approved else "rejected", decided_by, now(), approval_id),
        )


def save_response(
    thread_id: str,
    reply: str,
    citations: list[str],
    customer_id: str | None = None,
    ticket_id: str | None = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO responses (thread_id, customer_id, ticket_id, reply, citations, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (thread_id, customer_id, ticket_id, reply, json.dumps(citations), now()),
        )
