# MaroPaisa Website & App Development AI Concierge

[![Live Demo](https://img.shields.io/badge/Live%20App-Render-46E3B7?style=for-the-badge&logo=render&logoColor=0F172A)](https://credit-card-recommendation-agent.onrender.com)
[![API Docs](https://img.shields.io/badge/API%20Docs-Swagger%20UI-85EA2D?style=for-the-badge&logo=swagger&logoColor=0F172A)](https://credit-card-recommendation-agent.onrender.com/docs)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

A stateful, tool-calling LangGraph AI Solutions Architect for **MaroPaisa** (Indian market, INR `₹` pricing) that scopes websites, mobile apps, and full-stack bundles across a 5-stage consultative flow—delivering transparent tech stacks, deliverables, timelines, and lead capture.

**Live Deployment:** [https://credit-card-recommendation-agent.onrender.com](https://credit-card-recommendation-agent.onrender.com)

---

## Key Capabilities

- **2-Node Tool-Calling LangGraph Agent (`graph_agent.py`):** Routes between `agent` and `tools` nodes with cached `ChatGroq` runnables (`openai/gpt-oss-20b` primary, `openai/gpt-oss-120b` fallback, `reasoning_effort="low"`) and deterministic offline fallback.
- **Code-Level Scoping Gate:** `_is_ready_for_packages` restricts `search_maropaisa_packages` until budget/timeline is shared or packages are explicitly requested, preventing premature recommendations while allowing `lookup_agency_faq` for policy questions.
- **Hybrid Neural + BM25 RRF Retrieval (`rag_engine.py`):** Fuses `FastEmbed` ONNX embeddings (`BAAI/bge-small-en-v1.5`, with hashed character n-gram offline fallback) and Okapi BM25 (`k1=1.5`, `b=0.75`) via Reciprocal Rank Fusion (`1 / (60 + rank)`).
- **Strict Platform & Vertical Isolation:** Prevents website-only queries from matching `combo_web_plus_app` or mobile apps, isolates specialized verticals (`edtech`, `healthcare`, `realestate`, `fintech`, `marketplace`), and triggers `budget_stretch` fallbacks when budgets are below catalog minimums.
- **Context-Aware Quick-Reply Chips & Lead Capture:** Sanitizes `<think>` blocks, deduplicates prefixes, validates inline `CHIPS:` suggestions with stage-aware fallbacks, and captures architecture call requests via `POST /lead` (`LEAD_CAPTURED` structured logs + `leads.json`).

---

## Architecture

```text
services_data.json (22 INR Packages) + agency_faq.json (14 Agency FAQs)
        │
        ▼
rag_engine.py (FastEmbed BAAI/bge-small-en-v1.5 + Okapi BM25 + RRF + Strict Filtering)
        │
        ▼
graph_agent.py (2-Node LangGraph Tool-Calling Agent + ChatGroq gpt-oss-20b/120b + Tool Gate)
        │
        ▼
api.py (FastAPI Microservice: /, /health, /questionnaire, /packages, /chat, /lead)
        │
        ▼
index.html (Single-Page MaroPaisa Concierge UI with Inline Chips & Lead Booking)
```

---

## Project Structure

| File | Purpose |
|---|---|
| `api.py` | Stateless FastAPI REST server exposing UI, health, catalog, chat (with `X-Response-Time-Ms`), and lead booking endpoints |
| `graph_agent.py` | 2-node `LangGraph` tool-calling agent (`CONCIERGE_GRAPH`), `_LLM_CACHE`, tool gating, industry/platform normalizers, and chip sanitizer |
| `rag_engine.py` | Hybrid neural + BM25 RRF retriever (`retrieve_and_rank_packages`), FAQ search (`search_agency_faq`), and strict platform/vertical scoring |
| `services_data.json` | Catalog of 22 Indian Website, App, and Bundle packages with INR pricing, timelines, tech stacks, and deliverables |
| `agency_faq.json` | 14 MaroPaisa agency policy FAQs (IP ownership, GST, payment milestones, Play/App Store fees, NDA, AMC, Phased MVP) |
| `index.html` | Single-page frontend UI served at `/` |
| `Dockerfile` | Python 3.11 container build pre-warming `BAAI/bge-small-en-v1.5` for zero-cold-start embeddings on Render |

---

## Discovery Flow & Hybrid Ranking

### 5-Stage Client Discovery (`QUESTIONNAIRE_FLOW`)
1. **`platform`** — Business Website, E-Commerce Store, Android + iOS App, or Website + Mobile App
2. **`business_type`** — D2C / Retail Brand, Service / Clinic Booking, Startup / SaaS MVP, or Corporate / B2B
3. **`core_features`** — Day-one integrations (Razorpay UPI, WhatsApp alerts, booking calendar, admin panel)
4. **`readiness_state`** — Starting from scratch, domain & branding, Figma designs, or existing store/API
5. **`budget_and_timeline`** — Target INR budget (supports shorthand such as `50k`, `2.5L`) and launch timeline

### Hybrid Ranking Weights (`RANKING_WEIGHTS`)
| Dimension | Weight | What It Evaluates |
|---|---:|---|
| `hybrid_rag_rrf` | `0.40` | Reciprocal Rank Fusion of `BAAI/bge-small-en-v1.5` cosine similarity and Okapi BM25 |
| `platform_fit` | `0.25` | Strict matching across `website`, `pwa`, `android`, `ios`, `cross_platform`, and `web_and_app` |
| `budget_fit` | `0.20` | Within budget (`1.0`), `1.25x` stretch (`0.70`), `1.60x` upper tier (`0.30`), or `budget_stretch` fallback |
| `timeline_and_value` | `0.15` | Delivery-week feasibility (`min_weeks`) and package `value_score` |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the single-page web UI (`index.html`) |
| `GET` | `/health` | Returns readiness, framework info, loaded package count, and `GROQ_API_KEY` status |
| `GET` | `/questionnaire` | Returns discovery stages (`QUESTIONNAIRE_FLOW`) and `RANKING_WEIGHTS` |
| `GET` | `/packages` | Lists packages with optional `vertical` and `max_budget_inr` query filters |
| `POST` | `/chat` | Executes one stateful `run_agent_turn` and returns reply, package cards, chips, and `X-Response-Time-Ms` |
| `POST` | `/lead` | Logs `LEAD_CAPTURED` JSON to stdout and persists lead bookings to `leads.json` |

---

## Local Setup

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Windows PowerShell: Copy-Item .env.example .env
   ```
   Set `GROQ_API_KEY` (and optionally `PORT=8000`) inside `.env`.

3. **Run the server:**
   ```bash
   python api.py
   ```
   Open **`http://localhost:8000`** for the web UI or **`http://localhost:8000/docs`** for Swagger API docs.

4. **Run self-tests:**
   ```bash
   python rag_engine.py
   python graph_agent.py
   ```

---

## Docker & Render Deployment

The `Dockerfile` pre-warms `BAAI/bge-small-en-v1.5` at build time and bundles all runtime assets (`services_data.json`, `agency_faq.json`, `rag_engine.py`, `graph_agent.py`, `api.py`, `index.html`):

```bash
docker build -t maropaisa-concierge .
docker run -p 8000:8000 --env-file .env maropaisa-concierge
```

Production deployment is live at **[https://credit-card-recommendation-agent.onrender.com](https://credit-card-recommendation-agent.onrender.com)**.
