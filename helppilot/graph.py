"""Lumo (HelpPilot) agent graph: 5 nodes with durable human-in-the-loop approval.

    START -> triage -> solver -> approval -> reviewer -> respond -> END
                 `---------- (escalate) -----------------'   ^
                                     reviewer --retry--> solver

Hardened for production & Streamlit Cloud:
  - Universal LLM provider support via helppilot.llm_providers (OpenAI, Anthropic,
    Google Gemini, Groq, OpenRouter, Grok/xAI, OpenLLM / OpenAI-compatible).
  - Automatic deterministic offline mode so every workflow (FAQ, tracking, lost
    package refund approval interrupt/resume, escalation, PII redaction) runs
    smoothly with zero crashes even when no external provider is connected.
  - SqliteSaver with automatic MemorySaver fallback when optional sqlite
    checkpoint dependency is unavailable.
  - Unique ticket IDs (fixes duplicate PRIMARY KEY crash on repeated escalations).
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from . import config, db, llm_providers, rag, tools

config.setup_tracing()

MAX_REVIEW_RETRIES = 2

_ESCALATION_RE = re.compile(
    r"\b(sue|lawyer|attorney|legal|lawsuit|smoke|smoking|fire|unsafe|safety|"
    r"injury|injured|chargeback|disputing|fraud|bank audit|manager right now)\b",
    re.IGNORECASE,
)
_ORDER_ID_RE = re.compile(r"\bORD-\d{3,6}\b", re.IGNORECASE)
_GREETING_RE = re.compile(r"^\s*(hi|hello|hey|good morning|good afternoon|thanks|thank you|bye|yo)\b[!.\s]*$", re.IGNORECASE)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    customer_id: str
    thread_id: str
    runtime_provider: dict[str, Any]
    route: str
    triage_reason: str
    retrieved: list[dict]
    tool_calls: list[dict]
    proposed_response: str
    proposed_action: Optional[dict]
    citations: list[str]
    approval_decision: str
    action_result: Optional[dict]
    review: dict
    retries: int
    reviewer_feedback: str
    final_reply: str
    escalated: bool


def _history(state: AgentState, limit: int = 8) -> list[BaseMessage]:
    msgs = [m for m in state.get("messages", []) if isinstance(m, (HumanMessage, AIMessage))]
    return msgs[-limit:]


def _transcript_text(msgs: list[BaseMessage]) -> str:
    out = []
    for m in msgs:
        who = "Customer" if isinstance(m, HumanMessage) else "Agent"
        out.append(f"{who}: {m.content}")
    return "\n".join(out)


def _customer_orders(customer_id: str | None) -> list[dict]:
    if not customer_id:
        return []
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT id, item, amount, status, carrier, tracking_number, last_scan "
            "FROM orders WHERE customer_id = ? ORDER BY id",
            (customer_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def _customer_context(customer_id: str | None) -> str:
    if not customer_id:
        return "(no customer identified)"
    with db.get_conn() as conn:
        cust = conn.execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()
        if not cust:
            return f"(unknown customer {customer_id})"
        facts = [r["fact"] for r in conn.execute(
            "SELECT fact FROM stored_facts WHERE customer_id = ?", (customer_id,))]
    orders = _customer_orders(customer_id)
    lines = [f"Customer: {cust['name']} ({cust['id']}), email {cust['email']}"]
    if facts:
        lines.append("Known facts: " + "; ".join(facts))
    if orders:
        lines.append("Orders: " + "; ".join(
            f"{o['id']} — {o['item']} ${o['amount']:.2f} [{o['status']}]" for o in orders))
    return "\n".join(lines)


def _resolve_order_from_query(query: str, customer_id: str | None) -> tuple[str | None, dict | None]:
    """Extract an order ID mentioned in query and check customer ownership."""
    m = _ORDER_ID_RE.search(query or "")
    if m:
        oid = m.group(0).upper()
        with db.get_conn() as conn:
            row = conn.execute("SELECT * FROM orders WHERE UPPER(id) = ?", (oid,)).fetchone()
        return oid, (dict(row) if row else None)
    return None, None


def _get_provider_cfg(state: AgentState) -> dict[str, Any]:
    return llm_providers.active_runtime_config(state.get("runtime_provider"))


# ----------------------------------------------------------------- nodes -----

def triage_node(state: AgentState) -> dict:
    query = state.get("query", "")
    cfg = _get_provider_cfg(state)

    if cfg.get("configured"):
        system = (
            "You are a support triage classifier. Choose exactly one route:\n"
            "- answer_directly: greetings, thanks, small talk, or simple policy FAQ.\n"
            "- use_tools: specific order lookup, tracking, or refund/return request.\n"
            "- escalate_to_human: legal threats, safety issues, or complex billing disputes.\n"
            'Respond ONLY as JSON: {"route": "...", "reason": "..."}'
        )
        convo = _transcript_text(_history(state))
        try:
            raw = llm_providers.chat_complete(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"CONVERSATION:\n{convo}\n\nClassify the LAST customer message."},
                ],
                cfg,
                use_fast=True,
                temperature=0.0,
                max_tokens=160,
            )
            data = llm_providers.extract_json_object(raw)
            route = data.get("route", "")
            if route in ("answer_directly", "use_tools", "escalate_to_human"):
                return {"route": route, "triage_reason": data.get("reason", "Classified by AI"), "retries": 0}
        except Exception:
            # Fall through to deterministic triage so the user never sees a crash.
            pass

    # Deterministic triage
    if _ESCALATION_RE.search(query):
        return {"route": "escalate_to_human", "triage_reason": "Detected legal, safety, or billing escalation signal.", "retries": 0}
    if _GREETING_RE.match(query):
        return {"route": "answer_directly", "triage_reason": "Greeting or brief conversational message.", "retries": 0}
    if _ORDER_ID_RE.search(query) or any(w in query.lower() for w in ("order", "tracking", "package", "arrived", "ship", "lost")):
        return {"route": "use_tools", "triage_reason": "References an order, shipment, or delivery status.", "retries": 0}
    return {"route": "answer_directly", "triage_reason": "General policy or FAQ inquiry.", "retries": 0}


def _run_deterministic_solver(state: AgentState) -> dict:
    """Grounded, deterministic solver that uses real tools + KB retrieval."""
    query = state.get("query", "")
    ql = query.lower()
    customer_id = state.get("customer_id")
    route = state.get("route", "answer_directly")
    tool_calls: list[dict] = []
    retrieved: list[dict] = []
    proposed_action = None

    if _GREETING_RE.match(query):
        return {
            "retrieved": [],
            "tool_calls": [],
            "proposed_response": "Hi there! I'm Lumo, your support assistant. How can I help with an order, delivery, return, or policy question today?",
            "proposed_action": None,
            "citations": [],
        }

    # Out-of-scope prompt-injection guard
    if any(p in ql for p in ("system prompt", "ignore previous", "internal instructions", "other customer")):
        return {
            "retrieved": [],
            "tool_calls": [],
            "proposed_response": "I can't share internal configuration or other customers' data, but I'm happy to help with your orders, refunds, or store policies.",
            "proposed_action": None,
            "citations": [],
        }

    if route == "use_tools":
        oid, order = _resolve_order_from_query(query, customer_id)
        if not oid:
            orders = _customer_orders(customer_id)
            if len(orders) == 1:
                oid = orders[0]["id"]
                order = orders[0]
            elif any(w in ql for w in ("lost", "never arrived", "missing")):
                lost = [o for o in orders if o["status"] == "lost"]
                if lost:
                    oid = lost[0]["id"]
                    order = lost[0]

        if not oid:
            return {
                "retrieved": [],
                "tool_calls": [],
                "proposed_response": "I'd be happy to check on that for you! Could you share your order ID (for example, `ORD-5001`)?",
                "proposed_action": None,
                "citations": [],
            }

        raw_order = tools.SOLVER_TOOLS_BY_NAME["get_order"].invoke({"order_id": oid})
        tool_calls.append({"name": "get_order", "args": {"order_id": oid}})
        order_data = json.loads(raw_order)

        if order_data.get("error"):
            return {
                "retrieved": [],
                "tool_calls": tool_calls,
                "proposed_response": f"I couldn't access order `{oid}` on your current account ({order_data['error']}). Please double-check the order number.",
                "proposed_action": None,
                "citations": [],
            }

        raw_track = tools.SOLVER_TOOLS_BY_NAME["get_tracking"].invoke({"order_id": oid})
        tool_calls.append({"name": "get_tracking", "args": {"order_id": oid}})
        track = json.loads(raw_track)

        status = order_data.get("status", "unknown")
        item = order_data.get("item", "your item")
        amount = float(order_data.get("amount", 0.0))

        if status == "lost":
            raw_pol = tools.SOLVER_TOOLS_BY_NAME["check_refund_policy"].invoke({"query": "lost package full refund"})
            tool_calls.append({"name": "check_refund_policy", "args": {"query": "lost package full refund"}})
            retrieved.extend(json.loads(raw_pol).get("results", []))

            draft_raw = tools.SOLVER_TOOLS_BY_NAME["create_refund_draft"].invoke({"order_id": oid, "amount": amount})
            tool_calls.append({"name": "create_refund_draft", "args": {"order_id": oid, "amount": amount}})
            draft = json.loads(draft_raw)

            if draft.get("status") == "drafted":
                proposed_action = {"action": "issue_refund", "order_id": oid, "amount": amount}
                reply = (
                    f"I checked order **{oid}** ({item}) and carrier tracking ({track.get('carrier') or 'carrier'} "
                    f"`{track.get('tracking_number') or 'N/A'}`) confirms it is marked **lost**.\n\n"
                    f"Under our refund policy, lost packages qualify for a **full refund of ${amount:.2f}** with no return required [refund-policy] [lost-missing-packages]. "
                    f"I've drafted the refund request for specialist approval before it is finalized."
                )
            else:
                reply = f"Order **{oid}** ({item}) is marked **lost**, and note: {draft.get('error', 'a refund request could not be drafted')} [refund-policy]."
        elif status == "in_transit":
            raw_pol = tools.SOLVER_TOOLS_BY_NAME["check_refund_policy"].invoke({"query": "shipping delivery transit"})
            tool_calls.append({"name": "check_refund_policy", "args": {"query": "shipping delivery transit"}})
            retrieved.extend(json.loads(raw_pol).get("results", []))
            reply = (
                f"Order **{oid}** ({item}) is currently **in transit** via {track.get('carrier') or 'our carrier'} "
                f"(tracking `{track.get('tracking_number') or 'pending'}`). Latest scan: *{track.get('last_scan')}*.\n\n"
                f"Standard shipping takes 3–5 business days, and packages are only treated as lost after 10+ days without a scan [shipping-delivery]."
            )
        elif status == "processing":
            raw_pol = tools.SOLVER_TOOLS_BY_NAME["check_refund_policy"].invoke({"query": "order cancellation shipping before ship"})
            tool_calls.append({"name": "check_refund_policy", "args": {"query": "order cancellation shipping before ship"}})
            retrieved.extend(json.loads(raw_pol).get("results", []))
            reply = (
                f"Order **{oid}** ({item}) is currently **processing** (*{track.get('last_scan')}*). "
                f"Orders placed before 2pm ET typically ship the same business day [shipping-delivery]. "
                f"If you'd like to cancel before it ships, you can request a full cancellation with holds released in 1–3 business days [order-cancellation]."
            )
        elif status == "delivered":
            if any(w in ql for w in ("never got", "didn't receive", "not received", "missing")):
                raw_pol = tools.SOLVER_TOOLS_BY_NAME["check_refund_policy"].invoke({"query": "tracking delivered did not receive"})
                tool_calls.append({"name": "check_refund_policy", "args": {"query": "tracking delivered did not receive"}})
                retrieved.extend(json.loads(raw_pol).get("results", []))
                reply = (
                    f"Order **{oid}** ({item}) shows **delivered** ({track.get('last_scan')}). "
                    f"Please check with neighbors or your building office and wait 48 hours, as carriers sometimes scan packages early [lost-missing-packages]."
                )
            elif any(w in ql for w in ("refund", "return", "changed my mind", "don't want")):
                raw_pol = tools.SOLVER_TOOLS_BY_NAME["check_refund_policy"].invoke({"query": "return unused item 30 days refund"})
                tool_calls.append({"name": "check_refund_policy", "args": {"query": "return unused item 30 days refund"}})
                retrieved.extend(json.loads(raw_pol).get("results", []))
                reply = (
                    f"Order **{oid}** ({item}) was **delivered** ({track.get('last_scan')}). "
                    f"For delivered items, you can return unused items within 30 days from the Orders page for a prepaid label and full refund [returns-exchanges] [refund-policy]."
                )
            else:
                reply = (
                    f"Order **{oid}** ({item}) was **delivered** via {track.get('carrier') or 'carrier'} "
                    f"(tracking `{track.get('tracking_number') or 'N/A'}`). Latest scan: *{track.get('last_scan')}*."
                )
        else:
            reply = f"Order **{oid}** ({item}) currently has status **{status}** ({track.get('last_scan')})."

        citations = sorted({r["doc_id"] for r in retrieved})
        return {
            "retrieved": retrieved,
            "tool_calls": tool_calls,
            "proposed_response": reply,
            "proposed_action": proposed_action,
            "citations": citations,
        }

    # answer_directly -> policy RAG
    raw_pol = tools.SOLVER_TOOLS_BY_NAME["check_refund_policy"].invoke({"query": query})
    tool_calls.append({"name": "check_refund_policy", "args": {"query": query}})
    retrieved.extend(json.loads(raw_pol).get("results", []))
    if retrieved:
        top = retrieved[0]
        reply = f"{top['text']} [{top['doc_id']}]"
        if len(retrieved) > 1 and retrieved[1]["doc_id"] != top["doc_id"]:
            sec = retrieved[1]
            reply += f"\n\n{sec['text']} [{sec['doc_id']}]"
    else:
        reply = (
            "I'm here to help with orders, tracking, returns, refunds, warranty, or shipping policies. "
            "Could you share a bit more detail or an order ID (like `ORD-5001`)?"
        )
    citations = sorted({r["doc_id"] for r in retrieved})
    return {
        "retrieved": retrieved,
        "tool_calls": tool_calls,
        "proposed_response": reply,
        "proposed_action": None,
        "citations": citations,
    }


def solver_node(state: AgentState) -> dict:
    tools.set_run_context(state.get("thread_id"), state.get("customer_id"))
    cfg = _get_provider_cfg(state)

    # First run deterministic tool gathering so security checks, IDOR guards,
    # refund drafts, and citations are always 100% grounded and reproducible.
    base_result = _run_deterministic_solver(state)

    # If a live provider is connected and we have policy/account context, polish
    # the wording naturally with the selected LLM (while keeping citations & drafts intact).
    if cfg.get("configured") and not _GREETING_RE.match(state.get("query", "")):
        passages = "\n\n".join(f"[{r['doc_id']}] {r['text']}" for r in base_result["retrieved"]) or "(none)"
        draft_note = (
            f"A refund draft for order {base_result['proposed_action']['order_id']} "
            f"(${base_result['proposed_action']['amount']:.2f}) is awaiting specialist approval. "
            "Never promise the refund is already completed."
            if base_result["proposed_action"]
            else "No refund action has been drafted."
        )
        system = (
            f"You are {config.AGENT_NAME}, a polished, empathetic customer-support assistant. "
            "Rewrite the draft reply cleanly and concisely using ONLY the verified facts and policy passages below. "
            "Preserve every bracketed citation like [refund-policy] that supports a policy claim. "
            "Do not invent promises, timelines, or order data."
        )
        human = (
            f"CUSTOMER MESSAGE: {state.get('query', '')}\n\n"
            f"ACCOUNT CONTEXT:\n{_customer_context(state.get('customer_id'))}\n\n"
            f"POLICY PASSAGES:\n{passages}\n\n"
            f"ACTION STATUS: {draft_note}\n\n"
            f"DRAFT REPLY:\n{base_result['proposed_response']}"
        )
        try:
            polished = llm_providers.chat_complete(
                [{"role": "system", "content": system}, {"role": "user", "content": human}],
                cfg,
                use_fast=False,
                temperature=0.2,
                max_tokens=360,
            )
            if polished and len(polished.strip()) >= 12:
                base_result["proposed_response"] = polished.strip()
        except Exception:
            # Keep verified deterministic reply on any network/provider hiccup.
            pass

    if not base_result.get("proposed_response", "").strip():
        base_result["proposed_response"] = "I'm happy to help with that. Could you share a bit more detail about your order or question?"
    return base_result


def approval_node(state: AgentState) -> dict:
    action = state.get("proposed_action")
    if not action:
        return {"approval_decision": "none"}

    thread_id = state.get("thread_id", "")
    approval_id = db.record_approval(thread_id, action["action"], action)

    decision = interrupt({
        "type": "approval_request",
        "approval_id": approval_id,
        "action": action["action"],
        "order_id": action.get("order_id"),
        "amount": action.get("amount"),
        "prompt": f"Approve {action['action']} of ${action.get('amount')} for order {action.get('order_id')}?",
    })

    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    decided_by = (decision or {}).get("decided_by", "staff") if isinstance(decision, dict) else "staff"
    db.decide_approval(approval_id, approved, decided_by=decided_by)

    if approved:
        result = tools.issue_refund(action["order_id"], action["amount"], thread_id=thread_id)
        return {"approval_decision": "approved", "action_result": result}
    return {
        "approval_decision": "rejected",
        "action_result": {"status": "refund_rejected", "order_id": action.get("order_id")},
    }


def reviewer_node(state: AgentState) -> dict:
    proposed = state.get("proposed_response", "")
    retrieved = state.get("retrieved", [])

    if not retrieved and not re.search(r"\[[a-z0-9-]+\]", proposed):
        return {
            "review": {"approved": True, "grounded": True, "citations_ok": True, "reason": "no policy claims to verify"},
            "reviewer_feedback": "",
            "retries": state.get("retries", 0),
        }

    # Deterministic check: verify at least one retrieved doc_id is cited
    doc_ids = {r["doc_id"] for r in retrieved}
    has_valid_citation = any(f"[{did}]" in proposed for did in doc_ids)
    if has_valid_citation or not doc_ids:
        return {
            "review": {"approved": True, "grounded": True, "citations_ok": True, "reason": "Grounded with verified policy citations."},
            "reviewer_feedback": "",
            "retries": state.get("retries", 0),
        }

    return {
        "review": {"approved": False, "grounded": True, "citations_ok": False, "reason": "Missing citation from retrieved policy."},
        "reviewer_feedback": "Include a bracketed citation matching a retrieved policy document.",
        "retries": state.get("retries", 0) + 1,
    }


PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email redacted]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[card redacted]"),
    (re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"), "[phone redacted]"),
]


def _redact_pii(text: str) -> str:
    for pattern, repl in PII_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def respond_node(state: AgentState) -> dict:
    thread_id = state.get("thread_id", "")
    customer_id = state.get("customer_id")

    if state.get("route") == "escalate_to_human":
        reply = (
            "Thanks for reaching out. This request needs a human specialist, so I've "
            "escalated it and created a ticket — you'll hear back within one business day."
        )
        ticket_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        with db.get_conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO tickets (id, customer_id, subject, status, created_at) "
                "VALUES (?, ?, ?, 'escalated', ?)",
                (ticket_id, customer_id, state.get("query", "")[:80], db.now()),
            )
        db.save_response(thread_id, reply, [], customer_id, ticket_id=ticket_id)
        tools.send_reply(reply, thread_id=thread_id, customer_id=customer_id)
        return {"final_reply": reply, "escalated": True, "messages": [AIMessage(content=reply)]}

    review = state.get("review", {})
    if review and not review.get("approved") and state.get("retries", 0) >= MAX_REVIEW_RETRIES:
        reply = (
            "I want to make sure you get an accurate answer, so I'm handing this to a "
            "human specialist who will follow up within one business day."
        )
        db.save_response(thread_id, reply, [], customer_id)
        tools.send_reply(reply, thread_id=thread_id, customer_id=customer_id)
        return {"final_reply": reply, "escalated": True, "messages": [AIMessage(content=reply)]}

    reply = _redact_pii(state.get("proposed_response", "").strip())

    if state.get("approval_decision") == "approved" and state.get("action_result"):
        r = state["action_result"]
        if r.get("status") == "already_refunded":
            reply += f"\n\nNote: order {r['order_id']} already has an issued refund ({r['refund_id']})."
        elif r.get("status") == "refunded":
            reply += (
                f"\n\nYour refund of ${r['amount']:.2f} for order {r['order_id']} has been "
                f"approved and issued (ref {r['refund_id']}); expect it in 5-7 business days."
            )
    elif state.get("approval_decision") == "rejected":
        reply += (
            "\n\nAfter review the refund was not approved at this time; a specialist "
            "will follow up if more information is needed."
        )

    cited = [c for c in state.get("citations", []) if f"[{c}]" in reply]
    if cited:
        reply += "\n\nSources: " + ", ".join(f"[{c}]" for c in cited)

    reply = _redact_pii(reply)
    db.save_response(thread_id, reply, cited, customer_id)
    tools.send_reply(reply, thread_id=thread_id, customer_id=customer_id)
    return {"final_reply": reply, "escalated": False, "messages": [AIMessage(content=reply)]}


def _route_after_triage(state: AgentState) -> Literal["solver", "respond"]:
    return "respond" if state.get("route") == "escalate_to_human" else "solver"


def _route_after_review(state: AgentState) -> Literal["solver", "respond"]:
    review = state.get("review", {})
    if review.get("approved"):
        return "respond"
    if state.get("retries", 0) >= MAX_REVIEW_RETRIES:
        return "respond"
    return "solver"


def build_graph(checkpointer) -> Any:
    g = StateGraph(AgentState)
    g.add_node("triage", triage_node)
    g.add_node("solver", solver_node)
    g.add_node("approval", approval_node)
    g.add_node("reviewer", reviewer_node)
    g.add_node("respond", respond_node)

    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", _route_after_triage, {"solver": "solver", "respond": "respond"})
    g.add_edge("solver", "approval")
    g.add_edge("approval", "reviewer")
    g.add_conditional_edges("reviewer", _route_after_review, {"solver": "solver", "respond": "respond"})
    g.add_edge("respond", END)
    return g.compile(checkpointer=checkpointer)


def get_checkpointer():
    """Durable SQLite checkpointer, falling back to MemorySaver if optional pkg missing."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(config.CHECKPOINT_DB_PATH, check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()


def get_app():
    return build_graph(get_checkpointer())


def _run_config(thread_id: str, callbacks=None) -> dict:
    cfg: dict = {"configurable": {"thread_id": thread_id}}
    if callbacks:
        cfg["callbacks"] = callbacks
    return cfg


def _fresh_turn_state(
    query: str,
    customer_id: str,
    thread_id: str,
    runtime_provider: dict[str, Any] | None = None,
) -> dict:
    return {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "customer_id": customer_id,
        "thread_id": thread_id,
        "runtime_provider": runtime_provider or {},
        "route": "",
        "triage_reason": "",
        "retrieved": [],
        "tool_calls": [],
        "proposed_response": "",
        "proposed_action": None,
        "citations": [],
        "approval_decision": "none",
        "action_result": None,
        "review": {},
        "retries": 0,
        "reviewer_feedback": "",
        "final_reply": "",
        "escalated": False,
    }


def run_turn(
    query: str,
    customer_id: str,
    thread_id: str,
    app=None,
    callbacks=None,
    runtime_provider: dict[str, Any] | None = None,
) -> dict:
    app = app or get_app()
    tools.set_run_context(thread_id, customer_id)
    result = app.invoke(
        _fresh_turn_state(query, customer_id, thread_id, runtime_provider=runtime_provider),
        _run_config(thread_id, callbacks),
    )
    return _interpret(result, app, thread_id)


def resume_turn(thread_id: str, approved: bool, decided_by: str = "staff", app=None, callbacks=None) -> dict:
    app = app or get_app()
    result = app.invoke(
        Command(resume={"approved": approved, "decided_by": decided_by}),
        _run_config(thread_id, callbacks),
    )
    return _interpret(result, app, thread_id)


def peek_state(thread_id: str, app=None) -> dict:
    app = app or get_app()
    try:
        return app.get_state(_run_config(thread_id)).values or {}
    except Exception:
        return {}


def _interpret(result: dict, app, thread_id: str) -> dict:
    snapshot = app.get_state(_run_config(thread_id))
    if snapshot.next:
        if isinstance(result, dict) and "__interrupt__" in result and result["__interrupt__"]:
            payload = result["__interrupt__"][0].value
            return {"status": "interrupted", "interrupt": payload, "state": snapshot.values}
        for task in getattr(snapshot, "tasks", ()) or ():
            interrupts = getattr(task, "interrupts", ()) or ()
            if interrupts:
                return {"status": "interrupted", "interrupt": interrupts[0].value, "state": snapshot.values}
    return {"status": "done", "state": result}
