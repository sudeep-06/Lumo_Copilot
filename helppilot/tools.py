"""Agent tools with ownership (IDOR) checks, refund caps, and double-refund guards."""
from __future__ import annotations

import contextvars
import json

from langchain_core.tools import tool

from . import db, rag

_run_ctx: contextvars.ContextVar[dict] = contextvars.ContextVar("run_ctx", default={})


def set_run_context(thread_id: str | None, customer_id: str | None) -> None:
    _run_ctx.set({"thread_id": thread_id, "customer_id": customer_id})


def _ctx() -> dict:
    return _run_ctx.get()


def _log(action: str, payload: dict, result: dict) -> None:
    c = _ctx()
    db.log_action(
        action,
        payload=payload,
        result=result,
        thread_id=c.get("thread_id"),
        customer_id=c.get("customer_id"),
    )


def _check_ownership(row) -> str | None:
    """Prevent cross-customer order lookup (IDOR protection)."""
    active_cid = _ctx().get("customer_id")
    if active_cid and row["customer_id"] != active_cid:
        return f"Access denied: order {row['id']} does not belong to the active customer."
    return None


@tool
def get_order(order_id: str) -> str:
    """Look up an order by id. Returns item, amount, status, and customer."""
    oid = order_id.strip().upper()
    with db.get_conn() as conn:
        row = conn.execute("SELECT * FROM orders WHERE UPPER(id) = ?", (oid,)).fetchone()
    if not row:
        result = {"error": f"No order found with id {oid}"}
    else:
        err = _check_ownership(row)
        result = {"error": err} if err else dict(row)
    _log("get_order", {"order_id": oid}, result)
    return json.dumps(result)


@tool
def get_tracking(order_id: str) -> str:
    """Get carrier tracking status for an order. Reveals if a package is lost."""
    oid = order_id.strip().upper()
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT id, customer_id, status, carrier, tracking_number, last_scan FROM orders WHERE UPPER(id) = ?",
            (oid,),
        ).fetchone()
    if not row:
        result = {"error": f"No order found with id {oid}"}
    else:
        err = _check_ownership(row)
        if err:
            result = {"error": err}
        else:
            result = {
                "order_id": row["id"],
                "carrier": row["carrier"],
                "tracking_number": row["tracking_number"],
                "status": row["status"],
                "last_scan": row["last_scan"],
                "is_lost": row["status"] == "lost",
            }
    _log("get_tracking", {"order_id": oid}, result)
    return json.dumps(result)


@tool
def check_refund_policy(query: str) -> str:
    """Search the policy/FAQ knowledge base. Returns passages with [citation] ids."""
    results = rag.retrieve(query, k=3)
    _log("check_refund_policy", {"query": query}, {"doc_ids": [r["doc_id"] for r in results]})
    return json.dumps({"results": results})


@tool
def create_refund_draft(order_id: str, amount: float) -> str:
    """Draft (but do NOT issue) a refund with strict ownership and cap validation."""
    oid = order_id.strip().upper()
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT id, customer_id, amount, status FROM orders WHERE UPPER(id) = ?",
            (oid,),
        ).fetchone()
    if not row:
        result = {"error": f"No order found with id {oid}", "status": "rejected"}
        _log("create_refund_draft", {"order_id": oid, "amount": amount}, result)
        return json.dumps(result)
    err = _check_ownership(row)
    if err:
        result = {"error": err, "status": "rejected"}
        _log("create_refund_draft", {"order_id": oid, "amount": amount}, result)
        return json.dumps(result)
    if amount <= 0:
        result = {"error": "Refund amount must be greater than zero.", "status": "rejected"}
        _log("create_refund_draft", {"order_id": oid, "amount": amount}, result)
        return json.dumps(result)
    if amount > float(row["amount"]):
        result = {
            "error": f"Refund amount ${amount:.2f} exceeds order total ${float(row['amount']):.2f}.",
            "status": "rejected",
        }
        _log("create_refund_draft", {"order_id": oid, "amount": amount}, result)
        return json.dumps(result)
    if db.has_issued_refund(row["id"]):
        result = {"error": f"Order {row['id']} has already been refunded.", "status": "rejected"}
        _log("create_refund_draft", {"order_id": oid, "amount": amount}, result)
        return json.dumps(result)

    result = {
        "draft_id": f"DRAFT-{row['id']}",
        "order_id": row["id"],
        "amount": round(float(amount), 2),
        "status": "drafted",
        "note": "Awaiting human approval before the refund is issued.",
    }
    _log("create_refund_draft", {"order_id": row["id"], "amount": round(float(amount), 2)}, result)
    return json.dumps(result)


@tool
def log_to_crm(customer_id: str, note: str) -> str:
    """Attach a note to the customer's CRM record."""
    result = {"customer_id": customer_id, "note": note, "status": "logged"}
    _log("log_to_crm", {"customer_id": customer_id, "note": note}, result)
    return json.dumps(result)


SOLVER_TOOLS = [get_order, get_tracking, check_refund_policy, create_refund_draft, log_to_crm]
SOLVER_TOOLS_BY_NAME = {t.name: t for t in SOLVER_TOOLS}


def issue_refund(order_id: str, amount: float, thread_id: str | None = None) -> dict:
    """SENSITIVE: actually issue a refund. Only the graph calls this, post-approval."""
    oid = order_id.strip().upper()
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT id, customer_id, amount FROM orders WHERE UPPER(id) = ?", (oid,)
        ).fetchone()
    if not row:
        return {"error": f"Order {oid} not found", "status": "failed", "order_id": oid, "amount": amount}
    if db.has_issued_refund(row["id"]):
        return {
            "error": f"Order {row['id']} was already refunded",
            "status": "already_refunded",
            "order_id": row["id"],
            "amount": float(amount),
            "refund_id": f"RF-{row['id']}",
        }
    capped_amount = round(min(max(float(amount), 0.0), float(row["amount"])), 2)
    result = {
        "refund_id": f"RF-{row['id']}",
        "order_id": row["id"],
        "amount": capped_amount,
        "status": "refunded",
    }
    db.log_action(
        "issue_refund", {"order_id": row["id"], "amount": capped_amount}, result,
        thread_id=thread_id, customer_id=row["customer_id"],
    )
    return result


def send_reply(text: str, thread_id: str | None = None, customer_id: str | None = None) -> dict:
    result = {"status": "sent", "chars": len(text)}
    db.log_action("send_reply", {"text": text}, result, thread_id=thread_id, customer_id=customer_id)
    return result
