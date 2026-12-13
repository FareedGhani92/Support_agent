"""FastAPI backend. Run: uvicorn app.api:app --reload"""
import uuid

from fastapi import FastAPI
from pydantic import BaseModel

from app.graph import build_graph, resolve_approval, send_message
from app.tools import ORDERS, TICKETS

app = FastAPI(title="Support Agent API (LangGraph)", version="1.0.0")
graph = build_graph()


class ChatIn(BaseModel):
    message: str
    thread_id: str | None = None


class ApprovalIn(BaseModel):
    thread_id: str
    approved: bool
    note: str = ""


@app.post("/chat")
def chat(body: ChatIn):
    thread_id = body.thread_id or str(uuid.uuid4())
    return {"thread_id": thread_id, **send_message(graph, thread_id, body.message)}


@app.post("/approval")
def approval(body: ApprovalIn):
    return {"thread_id": body.thread_id, **resolve_approval(graph, body.thread_id, body.approved, body.note)}


@app.get("/admin/tickets")
def tickets():
    return TICKETS


@app.get("/admin/orders")
def orders():
    return ORDERS
