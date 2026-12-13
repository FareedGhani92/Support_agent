"""Streamlit demo: customer chat on the left, supervisor approval console on the right.
Run: streamlit run streamlit_app.py"""
import uuid

import streamlit as st

from app.graph import build_graph, resolve_approval, send_message
from app.tools import ORDERS, TICKETS

st.set_page_config(page_title="AI Support Agent", page_icon="🛎️", layout="wide")


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()
ss = st.session_state
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("chat", [])
ss.setdefault("pending", None)

chat_col, admin_col = st.columns([3, 2])

with chat_col:
    st.title("🛎️ ShopNova Support")
    st.caption("LangGraph agent • tool calling • memory per conversation • human approval for refunds")
    st.info("Try: *Where is my order ORD-1002?* · *What's your return policy for opened electronics?* · "
            "*My earbuds from ORD-1001 stopped working, I want a refund.*")
    for role, text in ss.chat:
        st.chat_message(role).markdown(text)

    if ss.pending:
        st.chat_message("assistant").markdown("⏳ Your refund request is waiting for supervisor approval…")

    if prompt := st.chat_input("Type your message", disabled=bool(ss.pending)):
        ss.chat.append(("user", prompt))
        with st.spinner("Thinking…"):
            result = send_message(graph, ss.thread_id, prompt)
        if result["status"] == "awaiting_approval":
            ss.pending = result["approval"]
        else:
            ss.chat.append(("assistant", result["reply"]))
        st.rerun()

    if st.button("🔄 New conversation"):
        ss.thread_id, ss.chat, ss.pending = str(uuid.uuid4()), [], None
        st.rerun()

with admin_col:
    st.subheader("👩‍💼 Supervisor console")
    if ss.pending:
        p = ss.pending
        st.warning(f"**Refund request** for **{p['order_id']}** ({p['customer']})")
        st.metric("Amount requested", f"${p['amount']:.2f}", help=f"Order total ${p['order_total']:.2f}")
        st.write(f"**Reason:** {p['reason']}")
        note = st.text_input("Note to agent (optional)")
        approve, reject = st.columns(2)
        decision = None
        if approve.button("✅ Approve", type="primary", use_container_width=True):
            decision = True
        if reject.button("❌ Reject", use_container_width=True):
            decision = False
        if decision is not None:
            with st.spinner("Resuming agent…"):
                result = resolve_approval(graph, ss.thread_id, decision, note)
            ss.pending = result["approval"] if result["status"] == "awaiting_approval" else None
            if result["reply"]:
                ss.chat.append(("assistant", result["reply"]))
            st.rerun()
    else:
        st.success("No pending approvals.")

    with st.expander("📦 Orders (live data)"):
        st.json(ORDERS)
    with st.expander(f"🎫 Escalation tickets ({len(TICKETS)})"):
        st.json(TICKETS)
    st.caption(f"Thread ID: `{ss.thread_id}`")
