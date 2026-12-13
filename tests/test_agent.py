"""Offline tests with a scripted fake LLM: proves the tool loop and the refund
interrupt/resume flow work without any API key."""
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.graph import build_graph, resolve_approval, send_message
from app.tools import ORDERS, get_order_status


class ToolFakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # tools are already "known" to the script
        return self


def test_order_lookup_tool():
    assert "DHL7781230" in get_order_status.invoke({"order_id": "1002"})
    assert "No order found" in get_order_status.invoke({"order_id": "ORD-9999"})


def test_refund_pauses_for_approval_then_resumes():
    script = iter([
        AIMessage(content="", tool_calls=[{
            "name": "issue_refund", "id": "call_1",
            "args": {"order_id": "ORD-1001", "amount": 89.99, "reason": "Defective earbuds"},
        }]),
        AIMessage(content="Good news, your refund of $89.99 was approved."),
    ])
    graph = build_graph(llm=ToolFakeModel(messages=script))
    before = ORDERS["ORD-1001"]["refunded"]

    first = send_message(graph, "t1", "Refund my earbuds please")
    assert first["status"] == "awaiting_approval"
    assert first["approval"]["amount"] == 89.99
    assert ORDERS["ORD-1001"]["refunded"] == before  # nothing changed yet

    final = resolve_approval(graph, "t1", approved=True)
    assert final["status"] == "done"
    assert "approved" in final["reply"].lower()
    assert ORDERS["ORD-1001"]["refunded"] == round(before + 89.99, 2)
