# CardAdvisor — AI Credit Card Concierge

An agentic Indian credit card advisor that combines deterministic banking eligibility filters with FAISS semantic RAG and Groq low-latency inference to match users with verified credit cards. It evaluates age and income rules, estimates annual rupee rewards and fee-waiver thresholds, and surfaces verified official application links through both a Streamlit web UI and a FastAPI REST API.

**Live App:** [CardAdvisor on Streamlit Community Cloud](https://credit-card-recommendation-agent-l6rk7b6s4yxyscaabfgaly.streamlit.app/)

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-1C3C3C?logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-CPU-0467DF)
![Groq](https://img.shields.io/badge/Groq-gpt--oss--120b-F55036)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

---

## Key Engineering Features

- **Hybrid Retrieval & Tool Calling (`rag_tools.py`):** Pairs deterministic rule filtering (`filter_cards_by_criteria`) with normalized `sentence-transformers/all-MiniLM-L6-v2` FAISS similarity search (`search_card_knowledge`) and exact catalog lookup (`get_card_details_and_link`) across 16 Indian credit cards in `cards_data.json`.
- **Indian Bank Eligibility & Rupee Math (`agent.py`):** Enforces age tiers (`<18` ineligible with no apply links, `18–20` prioritized toward 18+-eligible/starter options, `21–60` full catalog), parses Indian numeric shorthand (`100` / `100k` → ₹1,00,000/month), estimates annual ₹ rewards, checks fee-waiver spend targets, and surfaces key category exclusions.
- **Resilient Low-Latency LLM Routing (`agent.py`):** Uses Groq (`openai/gpt-oss-120b` primary) with deprecated-model sanitization, automatic fallback to `openai/gpt-oss-20b` on `400` (`tool_use_failed`), `404`, or `429` errors, unbound `_build_plain_llm` synthesis without `tool_choice="none"`, a 3-iteration tool-loop cap, and 6-message history trimming (`chat_history[-6:]`).
- **Dual-Mode Deployment Architecture (`app.py` + `api.py`):** Runs standalone via `@st.cache_resource` (`load_agent_runner`) for single-process Streamlit hosting or routes requests over HTTP when `API_URL` points to the decoupled FastAPI backend for web and mobile clients.

---

## System Architecture

```text
+-----------------------+
|  User (Web / Mobile)  |
+-----------+-----------+
            |
            v
+-----------------------------------+
|  Streamlit Fintech UI (app.py)    |
|  - Dark Slate UI & SVG Avatars    |
|  - URL Sanitizer & Apply Strip    |
+-----------+-----------------------+
            |
            +--> [API_URL set] --------+
            |                          v
            |         +----------------------------------+
            |         |  FastAPI REST API (api.py)       |
            |         |  GET /health, /cards | POST /chat|
            |         +----------------+-----------------+
            |                          |
            +--> [Standalone] ---------+
                                       v
                     +----------------------------------+
                     |  LangChain Tool Agent (agent.py) |
                     |  - Groq 120B -> 20B Fallback     |
                     |  - Max 3 Tool Steps & Age Rules  |
                     +-----------------+----------------+
                                       |
                                       v
                     +----------------------------------+
                     |  Hybrid Engine (rag_tools.py)    |
                     |  - Deterministic Criteria Filter |
                     |  - FAISS (all-MiniLM-L6-v2)      |
                     +-----------------+----------------+
                                       |
                                       v
                     +----------------------------------+
                     |  Verified Catalog                |
                     |  (cards_data.json — 16 Cards)    |
                     +----------------------------------+
```

---

## Repository Structure

```text
card_agent/
├── app.py                   # Editorial dark-slate Streamlit chat UI with SVG avatars, URL sanitizer, and Apply strip
├── api.py                   # FastAPI REST service exposing /, /health, /cards, /chat, and Swagger /docs with CORS
├── agent.py                 # LangChain + ChatGroq concierge orchestrator with age rules and 400/404/429 model fallback
├── rag_tools.py             # Catalog loader, singleton FAISS index, and 3 @tool functions for filtering/RAG/lookup
├── cards_data.json          # Structured 16-card Indian credit card repository (fees, waivers, caps, exclusions, URLs)
├── requirements.txt         # Runtime dependencies for FastAPI, Streamlit, LangChain, Groq, FAISS, and embeddings
├── Dockerfile               # python:3.11-slim build with CPU-only PyTorch and pre-warmed all-MiniLM-L6-v2 weights
└── .streamlit/config.toml   # Headless Streamlit server flags, disabled telemetry, and dark theme tokens
```

---

## Local Setup & Running

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/manojmulammagari/Credit-Card-Recommendation-Agent.git
cd Credit-Card-Recommendation-Agent
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure `.env`

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
# Optional:
# GROQ_MODEL=openai/gpt-oss-120b
# API_URL=http://127.0.0.1:8000
```

### 4. Run the application

- **Streamlit UI (standalone single-process mode):**
  ```bash
  streamlit run app.py
  ```
- **FastAPI REST Backend (Swagger UI at `http://localhost:8000/docs`):**
  ```bash
  python api.py
  ```
  *(To connect `app.py` to `api.py`, set `API_URL=http://127.0.0.1:8000` in `.env` or your shell before running `streamlit run app.py`.)*

---

## REST API Reference (`api.py`)

### `GET /health`
Returns service readiness, loaded card count, and configured model:

```json
{
  "status": "ok",
  "cards_loaded": 16,
  "model": "openai/gpt-oss-120b"
}
```

### `GET /cards`
Filters the card catalog and returns results sorted by `user_value_score` descending.

Query parameters (all optional):
- `category` (`string`): Lowercase category tag (e.g., `upi`, `amazon`, `swiggy`, `travel`, `movies`)
- `rupay_upi` (`boolean`): Filter for RuPay UPI-enabled cards (`true` / `false`)
- `max_annual_fee_inr` (`integer`): Maximum annual fee in INR (e.g., `0` or `500`)

Example:
```bash
curl "http://localhost:8000/cards?category=upi&rupay_upi=true&max_annual_fee_inr=500"
```

### `POST /chat`
Executes one concierge turn inside FastAPI's worker threadpool.

**Request:**
```json
{
  "message": "I am 25 with ₹40,000 monthly income. Best RuPay UPI card under ₹500 fee?",
  "chat_history": [],
  "user_profile": {
    "monthly_spend_inr": 20000,
    "max_annual_fee_inr": 500,
    "require_rupay_upi": true,
    "preferred_category": "upi",
    "user_monthly_income_inr": 40000
  }
}
```

**Response:**
```json
{
  "reply": "**YES BANK Kiwi Klick RuPay Credit Card** *(YES BANK • RuPay • ₹0 Free)*...",
  "recommended_cards": [
    {
      "card_id": "yes_bank_kiwi_rupay",
      "name": "YES BANK Kiwi Klick RuPay Credit Card",
      "bank": "YES BANK",
      "network": "RuPay",
      "annual_fee_inr": 0,
      "headline_benefit": "Lifetime-free RuPay virtual credit card delivering up to 2% to 5% cashback on Scan & Pay UPI transactions via Kiwi.",
      "user_value_score": 9,
      "apply_url": "https://www.yesbank.in/personal-banking/yes-individual/cards/credit-cards/yes-bank-kiwi-credit-card"
    }
  ],
  "tools_used": [
    "filter_cards_by_criteria",
    "search_card_knowledge",
    "get_card_details_and_link"
  ],
  "updated_history": [
    {
      "role": "user",
      "content": "I am 25 with ₹40,000 monthly income. Best RuPay UPI card under ₹500 fee?"
    },
    {
      "role": "assistant",
      "content": "**YES BANK Kiwi Klick RuPay Credit Card**..."
    }
  ],
  "latency_ms": 842
}
```

---

## Docker Deployment

Build the image (installs CPU-only PyTorch and pre-caches `sentence-transformers/all-MiniLM-L6-v2` during build):

```bash
docker build -t card-advisor .
```

Run the **Streamlit frontend** (`http://localhost:8501`):

```bash
docker run -p 8501:8501 --env-file .env card-advisor
```

Run the **FastAPI backend** (`http://localhost:8000/docs`):

```bash
docker run -p 8000:8000 --env-file .env card-advisor uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## Disclaimer

Credit card joining/annual fees, fee-waiver spend thresholds, reward rates, cashback caps, exclusions, and eligibility rules in `cards_data.json` are compiled for informational purposes only and are subject to periodic revision by issuing banks. Always verify final terms, charges, and Key Fact Statements (KFS) on the issuing bank's official portal before submitting an application.
