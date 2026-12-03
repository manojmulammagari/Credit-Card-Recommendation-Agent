# Credit Card Recommendation Agent

A CLI-based Indian credit card recommendation agent built with **LangChain**, **Groq** (`ChatGroq` using `openai/gpt-oss-120b`), **FAISS**, and **HuggingFace** embeddings (`sentence-transformers/all-MiniLM-L6-v2`). It combines deterministic questionnaire filtering with semantic RAG search to recommend matching credit cards, verify caps and exclusions, and return official application links.

## Project Structure

```text
card_agent/
├── agent.py            # CLI questionnaire runner, Groq LLM config, and LangChain agent setup
├── rag_tools.py        # Card loader, FAISS vector store builder, and @tool definitions
├── cards_data.json     # Structured catalog of 8 Indian credit cards (fees, perks, caps, URLs)
├── requirements.txt    # Direct Python dependencies
├── .env                # Environment variables (GROQ_API_KEY, git-ignored)
└── .gitignore          # Excludes .venv/, .env, __pycache__/, *.pyc
```

## How the Tools Work

The agent in `agent.py` orchestrates three `@tool` functions defined in `rag_tools.py`:

1. **`filter_cards_by_questionnaire(max_fee_inr, require_rupay_upi, preferred_category, require_emi_cashback)`**
   - Applies deterministic hard filters over the card records loaded from `cards_data.json`.
   - Enforces maximum joining fee (`joining_fee_inr <= max_fee_inr`), RuPay UPI support (`rupay_upi == True`), EMI cashback eligibility (`emi_cashback_eligible == True`), and case-insensitive category matching against `primary_categories` or `cashback_summary`.
   - Returns JSON containing `matched_count` and matching card summaries.

2. **`search_card_repository(query, top_k=4)`**
   - Runs semantic similarity search against an in-memory `FAISS` index built from `cards_data.json` using `sentence-transformers/all-MiniLM-L6-v2` embeddings.
   - Used to verify monthly cashback caps, annual fee waiver spend thresholds, lounge perks, merchant offers, and exclusions—or to find fallback matches when strict filtering returns zero cards.
   - Returns JSON records containing each card's `id` and full indexed `details`.

3. **`get_card_apply_link(card_id)`**
   - Looks up a specific card by its exact `id` (case-insensitive) in the loaded card dataset.
   - Returns JSON with the card's `id`, `name`, `joining_fee_inr`, `annual_fee_inr`, and official `apply_url` (or an error message if the ID is not found).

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

### 3. Configure environment variables

Create a `.env` file in the `card_agent` directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the agent

```bash
python agent.py
```

Follow the interactive questionnaire prompts (monthly spend, credit limit tier, max joining fee, RuPay UPI preference, primary spend category, EMI cashback preference, and custom query) to receive recommendations and official apply links.
