# MaroPaisa Website & App Development AI Concierge

A stateful, consultative AI solutions architect for the MaroPaisa platform that helps startups, MSMEs, D2C brands, and enterprises scope websites, mobile apps, and full-stack bundles with transparent 2026 INR pricing, tech stacks, deliverables, and timelines.

## Architecture

```text
services_data.json (22 INR Packages)
        │
        ▼
rag_engine.py (FastEmbed BAAI/bge-small-en-v1.5 + Sparse BM25 + RRF)
        │
        ▼
graph_agent.py (5-Node LangGraph StateGraph + ChatGroq gpt-oss-20b/120b)
        │
        ▼
api.py (FastAPI REST Microservice: /, /health, /questionnaire, /packages, /chat, /lead)
        │
        ▼
index.html (MaroPaisa Cream/Crimson UI with Inline Chips & 6-Pill Progress)
```

- **Catalog (`services_data.json`):** 22 Indian agency packages across Website Development, App Development, and Website + App Bundles.
- **Hybrid Neural RAG (`rag_engine.py`):** Fuses `FastEmbed` ONNX neural embeddings (`BAAI/bge-small-en-v1.5`, with deterministic hashed character n-gram offline fallback) and Okapi BM25 (`k1=1.5`, `b=0.75`) via Reciprocal Rank Fusion (`1/(60+rank)`), with strict vertical isolation and platform bundle prioritization.
- **Stateful Agent (`graph_agent.py`):** 5-node `LangGraph` workflow (`router_and_extractor`, `guardrail_and_consultant`, `adaptive_discovery`, `hybrid_rag_retriever`, `proposal_synthesizer`) powered by `ChatGroq` (`openai/gpt-oss-20b` primary, `openai/gpt-oss-120b` fallback) with deterministic quick-chip protection, profanity/off-topic guardrails, and anti-hallucination rules.
- **FastAPI Microservice (`api.py`):** CORS-enabled REST API (`/`, `/health`, `/questionnaire`, `/packages`, `/chat`, `/lead`) ready for Next.js frontends or standalone deployment.
- **Single-Page UI (`index.html`):** Warm-cream & crimson MaroPaisa UI with inline suggestion chips inside assistant bubbles, 6-pill discovery progress bar, package cards, Ranking Logic modal, and Free Architecture Call booking wired to `POST /lead`.

## 5-Stage Client Discovery & Ranking Weights

### Discovery Questionnaire (`QUESTIONNAIRE_FLOW`)
1. **`platform`** — Business Website, E-Commerce Store, Android + iOS App, or Website + Mobile App
2. **`business_type`** — D2C / Retail Brand, Service / Clinic Booking, Startup / SaaS MVP, or Corporate / B2B
3. **`core_features`** — Day-one integrations (Razorpay UPI, WhatsApp alerts, booking calendar, admin panel)
4. **`readiness_state`** — Starting from scratch, domain & branding, Figma designs, or existing store/API
5. **`budget_and_timeline`** — Target INR budget (supports shorthand like `50k`, `2.5L`) and launch timeline

### Hybrid Ranking Weights (`RANKING_WEIGHTS`)
| Dimension | Weight | What It Evaluates |
|---|---:|---|
| `hybrid_rag_rrf` | `0.40` | Reciprocal Rank Fusion of `BAAI/bge-small-en-v1.5` cosine similarity and Okapi BM25 |
| `platform_fit` | `0.25` | Website, PWA, Android, iOS, Cross-Platform, or `web_and_app` bundle match |
| `budget_fit` | `0.20` | Exact budget match (`1.0`), `1.25x` stretch (`0.70`), `1.60x` upper tier (`0.30`) |
| `timeline_and_value` | `0.15` | Delivery week feasibility + package `value_score` |

## Local Setup (3 Steps)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   *(PowerShell: `Copy-Item .env.example .env`)* — then set your `GROQ_API_KEY` inside `.env`.
3. **Start the server:**
   ```bash
   python api.py
   ```
   Open **`http://localhost:8000`** for the web UI or **`http://localhost:8000/docs`** for Swagger API docs.

## Docker Deployment

The `Dockerfile` pre-warms `BAAI/bge-small-en-v1.5` at build time for instant container startup:

```bash
docker build -t maropaisa-concierge .
docker run -p 8000:8000 --env-file .env maropaisa-concierge
```
