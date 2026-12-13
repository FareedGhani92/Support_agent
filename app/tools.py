"""Tools the support agent can call.

`issue_refund` is a *sensitive* action: it pauses the graph with `interrupt()` and waits
for a human supervisor to approve or reject before anything changes.
"""
from __future__ import annotations

import json
import uuid
from functools import lru_cache

from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langgraph.types import interrupt

from app import config

# In a real project this is your database / Shopify / ERP API.
ORDERS: dict[str, dict] = json.loads((config.DATA_DIR / "orders.json").read_text())
TICKETS: list[dict] = []


@lru_cache(maxsize=1)
def _policy_store() -> InMemoryVectorStore:
    text = (config.DATA_DIR / "policies.md").read_text()
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "section")])
    docs = splitter.split_text(text)
    return InMemoryVectorStore.from_documents(docs, config.get_embeddings())


def _normalize(order_id: str) -> str:
    oid = order_id.strip().upper()
    return oid if oid.startswith("ORD-") else f"ORD-{oid}"


@tool
def get_order_status(order_id: str) -> str:
    """Look up an order's status, items, total, shipping and tracking details by order ID (e.g. ORD-1002)."""
    oid = _normalize(order_id)
    order = ORDERS.get(oid)
    if not order:
        return f"No order found with ID {oid}. Ask the customer to double-check the order ID."
    return json.dumps({"order_id": oid, **order})


@tool
def search_policies(query: str) -> str:
    """Search the store's official policies (shipping, returns, refunds, warranty, contact hours).
    Always use this before answering a policy question."""
    docs = _policy_store().similarity_search(query, k=2)
    return "\n\n".join(f"## {d.metadata.get('section', '')}\n{d.page_content}" for d in docs)


@tool
def issue_refund(order_id: str, amount: float, reason: str) -> str:
    """Issue a refund for an order. Requires human supervisor approval.
    Only call this after confirming the order exists and the request fits the refund policy."""
    oid = _normalize(order_id)
    order = ORDERS.get(oid)
    if not order:
        return f"Cannot refund: order {oid} not found."
    refundable = round(order["total"] - order.get("refunded", 0), 2)
    if amount <= 0 or amount > refundable:
        return f"Cannot refund ${amount:.2f}: refundable balance on {oid} is ${refundable:.2f}."

    # ---- Human-in-the-loop: the graph pauses here until a supervisor responds ----
    decision = interrupt({
        "type": "refund_approval",
        "order_id": oid,
        "customer": order["customer"],
        "amount": amount,
        "reason": reason,
        "order_total": order["total"],
    })

    if decision.get("approved"):
        order["refunded"] = round(order.get("refunded", 0) + amount, 2)
        return (f"Refund APPROVED by supervisor: ${amount:.2f} for {oid} will reach the original "
                f"payment method in 5-7 business days.")
    note = decision.get("note") or "no reason given"
    return f"Refund REJECTED by supervisor ({note}). Explain this politely and offer alternatives."


@tool
def escalate_to_human(summary: str, priority: str = "normal") -> str:
    """Create a ticket for the human support team when the customer is upset, asks for a human,
    or the issue cannot be solved with the other tools. priority: low | normal | high."""
    ticket = {"ticket_id": f"TCK-{uuid.uuid4().hex[:6].upper()}", "summary": summary, "priority": priority}
    TICKETS.append(ticket)
    return f"Ticket {ticket['ticket_id']} created ({priority} priority). A human agent will reply within 24 hours."


TOOLS = [get_order_status, search_policies, issue_refund, escalate_to_human]
