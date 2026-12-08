# MaroPaisa Website & App Development AI Concierge

A fast, lightweight, consultative AI solutions architect for the MaroPaisa platform that helps startups, MSMEs, D2C brands, and enterprises scope websites, mobile apps, and full-stack bundles with transparent 2026 INR pricing, tech stacks, deliverables, and timelines.

## Architecture

```text
services_data.json (22 INR Packages)
        │
        ▼
rag_engine.py (Pure-Python Okapi BM25 + Weighted Rule Scoring, ~0.5 ms)
        │
        ▼
api.py (FastAPI + Direct Groq REST via httpx: gpt-oss-20b -> gpt-oss-120b fallback)
        │
        ▼
index.html (Single-Page MaroPaisa UI served at GET / + Swagger at /docs)
```

- **Catalog (`services_data.json`):** 22 realistic Indian agency packages across Website Development, App Development, and Website + App Bundles.
- **Zero-Dependency Retrieval (`rag_engine.py`):** Python standard-library Okapi BM25 scorer (`LightweightBM25`) + adaptive 5-stage client discovery (`QUESTIONNAIRE_FLOW`).
- **FastAPI Backend (`api.py`):** Sub-second REST service (`/`, `/health`, `/questionnaire`, `/packages`, `/chat`, `/lead`) using a reusable `httpx.Client`.
- **Single-Page UI (`index.html`):** Warm-cream & crimson MaroPaisa UI with live 5-step slot progress pills, package cards, Ranking Logic modal, and Free Architecture Call booking.

## 5-Stage Client Discovery & Ranking Weights

### Discovery Questionnaire (`QUESTIONNAIRE_FLOW`)
1. **`platform`** — Website, mobile app (Android/iOS), or both
2. **`business_type`** — Startup, MSME, D2C, e-commerce, service booking, SaaS, B2B, etc.
3. **`core_features`** — Day-one integrations (Razorpay UPI, WhatsApp alerts, admin panel, GPS tracking)
4. **`budget_inr`** — Approximate launch budget in ₹ (supports shorthand like `50k`, `2.5 lakhs`)
5. **`timeline_weeks`** — Target go-live window (auto-skipped once core platform, domain/features, and budget are captured)

### Hybrid Ranking Weights (`RANKING_WEIGHTS`)
| Dimension | Weight | What It Evaluates |
|---|---:|---|
| `platform_fit` | `0.30` | Website, PWA, Android, iOS, Cross-Platform, or Web+App tag overlap |
| `domain_and_feature_fit` | `0.30` | Business vertical match + Okapi BM25 relevance over deliverables & tech stack |
| `budget_fit` | `0.25` | Exact budget match (`1.0`), `1.25x` stretch (`0.65`), `1.75x` upper tier (`0.25`) |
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

```bash
docker build -t maropaisa-concierge .
docker run -p 8000:8000 --env-file .env maropaisa-concierge
```
