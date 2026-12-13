# 🛎️ AI Customer Support Agent with Human-in-the-Loop (LangGraph)

An e-commerce support agent that **looks up real orders, answers policy questions from a knowledge base, issues refunds and escalates tickets**. Every refund **pauses the agent and waits for a human supervisor** to approve or reject it before any money moves.

> **Business use cases:** Shopify/WooCommerce support bots, helpdesk automation, booking & reservation assistants, any agent that must take real actions *safely*.

## ✨ Features

| Feature | How |
|---|---|
| **Tool-calling agent** | LangGraph `StateGraph` with an agent ⇄ `ToolNode` loop |
| **4 business tools** | Order lookup · policy search (RAG) · refund · escalate to human |
| **Human-in-the-loop approval** | `interrupt()` inside the refund tool pauses the graph; `Command(resume=...)` continues it |
| **Conversation memory** | Checkpointer keeps every thread's history (`thread_id`); swap `MemorySaver` for Postgres/SQLite in production |
| **Grounded policy answers** | Markdown policies split by header and searched via embeddings |
| **Guardrails** | Refund amount validated against the order's refundable balance; the agent never invents order data |
| **Supervisor console** | Streamlit UI with a customer chat and an approval panel side by side |
| **REST API** | `/chat`, `/approval`, `/admin/tickets`, `/admin/orders` |
| **Offline tests** | A scripted fake LLM tests the full interrupt → approve → resume flow |

## 🏗️ Graph

```
        ┌──────────────────────────────┐
        ▼                              │
START ─► agent ──(tool calls?)──► tools ┘
          │                         │
          └──(final answer)──► END  └─ issue_refund ──► ⏸ interrupt → supervisor approves/rejects → resume
```

## 🆓 Free open-source models (no OpenAI key needed)
| Part | Default | Cost |
|---|---|---|
| LLM | **GPT-OSS 120B** (open-weight, Apache 2.0) hosted on **Groq** | Free tier, no credit card: https://console.groq.com/keys |
| Embeddings | **BAAI/bge-small-en-v1.5** via FastEmbed, running locally on CPU | Free, no key |
| Alternatives | `groq:qwen/qwen3.6-27b`, `groq:openai/gpt-oss-20b` (faster) | Free tier |
| 100% offline | Install [Ollama](https://ollama.com), `ollama pull qwen3`, then set `CHAT_MODEL=ollama:qwen3` and `pip install langchain-ollama` | Free, runs on your PC |

Change models in `.env` without touching the code.

## 🚀 Quick start

```bash
pip install -r requirements.txt
cp .env.example .env               # add your free GROQ_API_KEY (console.groq.com/keys)
streamlit run streamlit_app.py     # UI
uvicorn app.api:app --reload       # API docs at /docs
pytest -q                          # offline tests
```

## ☁️ Free live demo on Streamlit Community Cloud
1. Push this folder to its own GitHub repo (`.env` is git-ignored, so your key stays private).
2. Go to https://share.streamlit.io → **Create app** → choose the repo → main file `streamlit_app.py`.
3. **Advanced settings → Secrets:**
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
4. Click **Deploy**. You get a link like `https://your-app.streamlit.app` to put on Upwork, Freelancer and your CV.

> The first run downloads the open-source embedding model (~130 MB), so it takes a minute. Later runs are fast.

### Demo script (good for a Loom video)
1. *"Where is my order ORD-1002?"* → carrier, tracking, ETA
2. *"Can I return opened electronics?"* → answer from the policy, mentioning the 10% restocking fee
3. *"My earbuds from ORD-1001 stopped working, I want a refund"* → the approval card appears in the supervisor console → click Approve → the agent confirms
4. *"This is ridiculous, I want to talk to a human"* → a ticket is created

### API example
```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"message":"Refund ORD-1001, it arrived broken"}'
# -> {"thread_id":"...","status":"awaiting_approval","approval":{...}}
curl -X POST localhost:8000/approval -H "Content-Type: application/json" \
     -d '{"thread_id":"<id>","approved":true}'
```

## 🛣️ Extensions for clients
- Connect real systems: Shopify, Stripe, Zendesk, or a SQL database instead of `orders.json`
- Postgres checkpointer + LangGraph Platform deployment
- WhatsApp / Messenger / website chat-widget front-end
- LangSmith tracing and evaluation datasets
