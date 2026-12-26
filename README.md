<div align="center">

# Lumo

### Intelligent Support Copilot — grounded answers, human-approved actions

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)



https://github.com/user-attachments/assets/1e6e317b-2966-4ff3-ab84-be00f0b213c2


</div>

**Lumo** is a customer-support agent that investigates orders on its own, grounds every policy reply in verifiable citations, and pauses before any refund so a human always has the final say.

<p align="center">
  <video src="docs/lumo_showcase.mp4" controls autoplay loop muted playsinline width="100%"></video>
</p>
<p align="center"><sub><a href="docs/lumo_showcase.mp4">Watch the 12-second showcase (1080p · 60fps)</a></sub></p>

The interface uses a Framer Motion–inspired Apple/Meta design system: a dedicated landing page with a **How it works** walkthrough, smooth transitions, shimmer loading skeletons, zero layout shift (CLS), dark/light mode toggle, toast notifications, and clear inline form validation.

## Highlights

- **Separate Landing Page & Workspace** — Product overview and workflow walkthrough with a **Launch Lumo Workspace →** CTA that transitions smoothly into the app.
- **5-Step LangGraph Workflow** — `Triage → Solver → Approval Gate → Reviewer → Respond`.
- **Durable Human-in-the-Loop Safety** — Refunds pause via LangGraph `interrupt()` and resume only after a staff member approves or rejects in the **Staff Queue**.
- **Universal Provider Hub (Settings Tab)** — Supports OpenAI, Anthropic Claude, Google Gemini, Groq, OpenRouter, Grok (xAI), and OpenLLM / custom OpenAI-compatible endpoints with hidden password inputs, live format hints, and auto-detection.
- **Hardened Security & Guardrails** — Customer ownership (IDOR) checks, refund cap validation, duplicate-refund prevention, unique escalation ticket IDs, and automatic PII redaction before every reply.
- **Resilient Retrieval** — Uses Chroma + cross-encoder reranking when installed, with a built-in zero-dependency BM25 fallback for lightweight cloud deployments.
- **Ready-to-Run Demo Dataset** — Includes `demo_data/demo_orders.csv` and `demo_data/demo_tickets.json` with one-click scenario loading inside the **About & Demo Data** tab.

## How it works

```text
  Customer message
       │
       ▼
  1. Triage (route: FAQ / Order Lookup / Escalate)
       │
       ▼
  2. Solver (IDOR-checked order/tracking tools + policy RAG citations)
       │
       ▼
  3. Approval Gate (interrupt() pauses refunds for Staff Queue review)
       │
       ▼
  4. Reviewer (citation & groundedness verification)
       │
       ▼
  5. Respond (PII redaction, audit log, async customer follow-up)
```

1. **Customers chat freely.** When a lost package qualifies for a refund, Lumo creates a draft and queues it for review without blocking the conversation.
2. **Staff review with full context.** In the **Staff Queue**, specialists see the drafted reply, order details, and policy citations, then click **Approve** or **Reject**.
3. **Resumes safely.** LangGraph resumes the exact paused thread, executes the refund (if approved), redacts PII, and sends the follow-up update to the customer.

## Quick start (local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app automatically initializes and seeds the SQLite database on first launch. It works immediately in local deterministic mode, and you can connect any supported LLM provider anytime inside the **Settings** tab.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (`sudeep-06/Lumo_Copilot`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Configure:
   - **Repository:** `sudeep-06/Lumo_Copilot`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. *(Optional)* Open **Advanced settings → Secrets** to pre-configure a provider:

```toml
OPENAI_API_KEY = "sk-proj-..."
# or ANTHROPIC_API_KEY = "sk-ant-..."
# or GOOGLE_API_KEY = "AIza..."
# or GROQ_API_KEY = "gsk_..."
# or OPENROUTER_API_KEY = "sk-or-v1-..."
# or XAI_API_KEY = "xai-..."
```

5. Click **Deploy!** You can also manage or switch providers anytime from the **Settings** tab inside the deployed app.

## Supported providers (in Settings tab)

| Provider | Expected Format | Default Model |
| --- | --- | --- |
| OpenAI | `sk-...` or `sk-proj-...` | `gpt-4o-mini` |
| Anthropic (Claude) | `sk-ant-...` | `claude-3-5-sonnet-latest` |
| Google Gemini | `AIza...` | `gemini-2.0-flash` |
| Groq | `gsk_...` | `openai/gpt-oss-120b` |
| OpenRouter | `sk-or-v1-...` | `openai/gpt-4o-mini` |
| Grok (xAI) | `xai-...` | `grok-2-latest` |
| OpenLLM / Custom | Base URL (`http://` or `https://`) + optional token | Custom model ID |

## Demo dataset

Test all workflows right away using the bundled files in `demo_data/`:
- `demo_orders.csv` — 8 sample orders across `lost`, `delivered`, `in_transit`, and `processing` statuses.
- `demo_tickets.json` — 8 curated scenarios covering lost-package refunds, tracking lookups, delivered returns, FAQ citations, safety escalations, and IDOR protection.

Both files are downloadable and one-click runnable from the **About & Demo Data** tab.

## Project structure

```text
app.py                      Streamlit UI (Landing, Support Chat, Staff Queue, Settings, About)
.streamlit/config.toml      Dark-first theme & server configuration
demo_data/                  Sample orders CSV & test ticket scenarios JSON
eval.py                     30-ticket evaluation harness
helppilot/
  config.py                 Agent branding, paths, dynamic tracing setup
  db.py                     WAL-mode SQLite schema & helpers
  seed.py                   Idempotent database & KB seeding
  kb_docs.py                Policy & FAQ knowledge base documents
  rag.py                    Chroma + cross-encoder reranker with BM25 fallback
  llm_providers.py          Universal multi-provider registry, validators & client
  tools.py                  IDOR-checked order/tracking tools & guarded refund flow
  graph.py                  5-node LangGraph orchestration with interrupt/resume
```

## License

MIT — see [LICENSE](LICENSE).
