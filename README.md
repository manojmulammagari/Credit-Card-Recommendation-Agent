# CardAdvisor — Credit Card Concierge AI

An end-to-end Indian credit card recommendation system powered by **LangChain**, **Groq** (`openai/gpt-oss-120b` primary with `openai/gpt-oss-20b` fallback), **FAISS** semantic RAG (`sentence-transformers/all-MiniLM-L6-v2`), **FastAPI**, **Streamlit**, and **Docker**. It combines deterministic eligibility filtering with semantic search to match cards, verify caps and fee waivers, and return verified official application links.

## Project Structure

```text
card_agent/
├── agent.py                 # LangChain + ChatGroq concierge, age rules, 400/404/429 fallback, run_concierge_turn
├── rag_tools.py             # 16-card loader, cached FAISS vector store, and 3 @tool definitions
├── cards_data.json          # Structured catalog of 16 Indian credit cards (fees, waivers, perks, URLs)
├── api.py                   # FastAPI REST backend (/, /health, /cards, /chat) with CORS & /docs
├── app.py                   # Streamlit dark-slate chat UI (CardAdvisor) with SVG avatars & Apply strip
├── .streamlit/config.toml   # Headless Streamlit server config and dark theme palette
├── Dockerfile               # CPU-only PyTorch + pre-warmed MiniLM container (ports 8501 / 8000)
├── requirements.txt         # FastAPI, Uvicorn, Pydantic, Streamlit, LangChain, Groq, FAISS & Sentence-Transformers
├── .env                     # Environment variables (GROQ_API_KEY, optional GROQ_MODEL / API_URL; git-ignored)
└── .gitignore               # Excludes .venv/, .env, __pycache__/, *.pyc
```

## How It Works

### LangChain Tools (`rag_tools.py`)
1. **`filter_cards_by_criteria(max_annual_fee_inr, require_rupay_upi, preferred_category, user_monthly_income_inr, preferred_reward_type, require_emi_cashback)`**
   - Deterministically filters `cards_data.json` by annual fee, RuPay UPI support, category tag, monthly income eligibility, reward type, and EMI cashback eligibility.
   - Returns up to the top 5 matches sorted by `user_value_score` descending (with semantic fallback guidance on `0` matches).
2. **`search_card_knowledge(query, top_k=5)`**
   - Runs semantic similarity search (`similarity_search_with_score`) over a singleton in-memory `FAISS` index (`sentence-transformers/all-MiniLM-L6-v2`, normalized embeddings) to verify cashback caps, annual fee-waiver spend thresholds, exclusions, or closest trade-offs.
3. **`get_card_details_and_link(card_ids)`**
   - Looks up verified full card specs and official `apply_url` values by exact `card_id`s, populating `recommended_cards` for the UI's interactive Apply strip.

### Agent Behavior & Resilience (`agent.py`)
- **Age Eligibility & Shorthand:** Enforces Indian bank age guidelines (`<18` ineligible with no apply links, `18–20` prioritizes 18+-eligible or FD-backed/add-on starter options, `21–60` full catalog) and interprets shorthand inputs like `100` / `100k` as ₹1,00,000/month.
- **Model Fallback & Loop Safety:** Sanitizes deprecated `GROQ_MODEL` names to `openai/gpt-oss-120b`, caps tool loops at 3 iterations (`_build_bound_llm` + unbound `_build_plain_llm` synthesis), and automatically retries `400` (`tool_use_failed`), `404`, and `429` errors on `openai/gpt-oss-20b`.

### REST API (`api.py`)
- `GET /` — Service status and endpoint links
- `GET /health` — Readiness status, loaded card count (`16`), and active model
- `GET /cards` — Filter catalog by `category`, `rupay_upi`, and `max_annual_fee_inr`
- `POST /chat` — Threadpool-safe concierge endpoint returning `reply`, `recommended_cards`, `tools_used`, `updated_history`, and `latency_ms`

## Quickstart

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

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

Create a `.env` file in `card_agent/`:

```env
GROQ_API_KEY=your_groq_api_key_here
# Optional overrides:
# GROQ_MODEL=openai/gpt-oss-120b
# API_URL=http://127.0.0.1:8000
```

### 4. Run the application

- **Streamlit Web UI (recommended standalone mode):**
  ```bash
  streamlit run app.py
  ```
- **FastAPI REST Server + Swagger Docs (`/docs`):**
  ```bash
  python api.py
  ```
  *(Open `http://127.0.0.1:8000/docs` in your browser. If running `app.py` against `api.py`, set `API_URL=http://127.0.0.1:8000` before launching Streamlit.)*
- **CLI Smoke Test:**
  ```bash
  python agent.py
  ```

## Docker

Build the image (uses CPU-only PyTorch and pre-caches `all-MiniLM-L6-v2`):

```bash
docker build -t card-advisor .
```

Run the **Streamlit UI** (`http://localhost:8501`):

```bash
docker run -p 8501:8501 --env-file .env card-advisor
```

Or run the **FastAPI service** (`http://localhost:8000/docs`):

```bash
docker run -p 8000:8000 --env-file .env card-advisor uvicorn api:app --host 0.0.0.0 --port 8000
```
