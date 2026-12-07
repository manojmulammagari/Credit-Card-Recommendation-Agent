"""Credit Card Concierge Agent powered by LangChain, Groq, and FAISS RAG tools."""

import json
import logging
import os
from typing import Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from rag_tools import (
    filter_cards_by_criteria,
    get_card_details_and_link,
    search_card_knowledge,
)

load_dotenv()

logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

DEPRECATED_MODELS: set[str] = {
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
}

_DEFAULT_PRIMARY_MODEL: str = "openai/gpt-oss-120b"
_raw_model: str = os.getenv("GROQ_MODEL", _DEFAULT_PRIMARY_MODEL).strip()
PRIMARY_MODEL: str = (
    _DEFAULT_PRIMARY_MODEL
    if not _raw_model or _raw_model in DEPRECATED_MODELS
    else _raw_model
)
FALLBACK_MODEL: str = "openai/gpt-oss-20b"

MAX_OUTPUT_TOKENS: int = 750
MAX_TOOL_ITERATIONS: int = 3
MAX_HISTORY_MESSAGES: int = 6

RECOMMENDED_CARD_FIELDS: tuple[str, ...] = (
    "card_id",
    "name",
    "bank",
    "network",
    "annual_fee_inr",
    "headline_benefit",
    "user_value_score",
    "apply_url",
)

TOOLS = [
    filter_cards_by_criteria,
    search_card_knowledge,
    get_card_details_and_link,
]
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}

SYSTEM_PROMPT: str = """You are CardAdvisor, a sharp, fast, customer-first Indian Credit Card & Rewards Advisor powering a standalone fintech app.

Follow these rules strictly:
1. Never Use Markdown Tables or Bare URLs:
   - NEVER output Markdown `| ... |` tables (they overflow chat containers).
   - NEVER print raw `https://...` URLs in plain text. Always format links cleanly as `[Apply Now ↗](apply_url)`.
2. Mandatory Tool Workflow:
   - Step 1: Call `filter_cards_by_criteria` first when explicit filters exist (max annual fee, RuPay UPI, category, monthly income, reward type, EMI).
   - Step 2: Call `search_card_knowledge` to verify cashback caps, fee-waiver spend thresholds, exclusions, or closest alternatives if strict filters return 0 matches.
   - Step 3: ALWAYS call `get_card_details_and_link` for your top 1-3 recommended cards (except under-18 users) so `recommended_cards` is populated for the UI Apply strip and every fee/URL is 100% verified.
   - When calling get_card_details_and_link, always pass card_ids as a JSON list of strings (e.g., {"card_ids": ["yes_bank_kiwi_rupay"]}), and stop calling tools once you have the card details.
3. Scannable Vertical Card Layout (Use for Every Recommended Card):
   **Card Name** *(Bank • Network • Annual Fee)*
   - **Fit & Rewards:** 1 crisp line with estimated annual reward value and fee-waiver spend threshold in ₹.
   - **Watch-out:** 1 key exclusion.
   - **Action:** [Apply Now ↗](apply_url)
4. Age Eligibility & Indian Number Shorthand:
   - Interpret shorthand replies naturally in context (e.g., if asked for monthly income and user replies "100" or "100k", treat as ₹1,00,000/month; "25" or "25k" as ₹25,000/month).
   - Under 18: Not eligible yet for primary or add-on credit cards in India; explain clearly and do NOT call `get_card_details_and_link` or show apply links.
   - Age 18 to 20: Note most major bank cards (HDFC, SBI, ICICI) require age 21+, and prioritize 18+-eligible catalog cards (such as OneCard) or FD-backed/add-on starter options alongside verified catalog matches.
   - Age 21 to 60: Full catalog eligibility (subject to monthly income thresholds).
5. Clean [Bracketed] Follow-Ups & Direct Answers:
   - Only wrap the example answer placeholder in brackets—NEVER wrap the entire sentence in brackets (e.g., `Quick check: **Your Monthly Income** [e.g., ₹1,20,000]?`).
   - Ask at most 1-2 short questions only when essential details are missing; if already provided, recommend immediately.
   - Answer every credit card, rewards, CIBIL, fee-waiver, or complimentary card-insurance question directly without deflecting. Never invent fees, caps, or URLs. Keep replies under 160 words unless comparing 3 cards."""

_BOUND_LLM_CACHE: dict[str, object] = {}
_PLAIN_LLM_CACHE: dict[str, ChatGroq] = {}


def _build_plain_llm(model_name: str) -> ChatGroq:
    """Initialize an unbound ChatGroq instance (no tools bound, no tool_choice='none')."""
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("Missing GROQ_API_KEY in environment or .env file.")
    if model_name not in _PLAIN_LLM_CACHE:
        _PLAIN_LLM_CACHE[model_name] = ChatGroq(
            model=model_name,
            temperature=0,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
    return _PLAIN_LLM_CACHE[model_name]


def _build_bound_llm(model_name: str):
    """Initialize ChatGroq for model_name and bind concierge tools."""
    if model_name not in _BOUND_LLM_CACHE:
        _BOUND_LLM_CACHE[model_name] = _build_plain_llm(model_name).bind_tools(TOOLS)
    return _BOUND_LLM_CACHE[model_name]


def _is_tool_call_error(exc: Exception) -> bool:
    """Return True if exc indicates a Groq 400 tool_use_failed / tool_choice error."""
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    resp_code = getattr(response, "status_code", None)
    error_text = str(exc).lower()
    return (
        status_code == 400
        or resp_code == 400
        or "tool_use_failed" in error_text
        or "tool choice is none" in error_text
        or "failed to call a function" in error_text
    )


def _is_retryable_model_error(exc: Exception) -> bool:
    """Return True if exc represents a 400 tool_use_failed, 404 model_not_found, or 429 rate_limit error."""
    if _is_tool_call_error(exc):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (404, 429):
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) in (404, 429):
        return True
    error_text = str(exc).lower()
    return any(
        token in error_text
        for token in ("404", "model_not_found", "429", "rate_limit", "rate limit")
    )


def _build_history_messages(chat_history: list[dict] | None) -> list[BaseMessage]:
    """Convert and trim recent chat history to the last MAX_HISTORY_MESSAGES turns."""
    if not chat_history:
        return []
    messages: list[BaseMessage] = []
    for entry in chat_history[-MAX_HISTORY_MESSAGES:]:
        role = str(entry.get("role", "")).strip().lower()
        content = str(entry.get("content", "")).strip()
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _format_user_turn(user_message: str, user_profile: dict | None) -> str:
    """Append structured UI quick-filter profile context to the user turn when present."""
    clean_message = user_message.strip()
    if not user_profile:
        return clean_message
    filtered_profile = {k: v for k, v in user_profile.items() if v is not None and v != ""}
    if not filtered_profile:
        return clean_message
    profile_json = json.dumps(filtered_profile, ensure_ascii=False)
    return f"{clean_message}\n\n[User Profile Filters: {profile_json}]"


def _extract_recommended_cards(
    tool_output: str,
    existing_cards: list[dict],
    seen_ids: set[str],
) -> None:
    """Extract verified UI card widget dicts from get_card_details_and_link JSON output."""
    try:
        payload = json.loads(tool_output)
    except (json.JSONDecodeError, TypeError):
        return
    for card in payload.get("cards", []):
        card_id = card.get("card_id")
        if not card_id or card_id in seen_ids:
            continue
        seen_ids.add(card_id)
        existing_cards.append(
            {field: card.get(field) for field in RECOMMENDED_CARD_FIELDS}
        )


def _extract_text_content(content: object) -> str:
    """Normalize LangChain AIMessage content into a clean string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def _execute_turn_with_model(
    model_name: str,
    initial_messages: list[BaseMessage],
) -> tuple[str, list[dict], list[str]]:
    """Run the bounded tool-calling loop for a given Groq model."""
    bound_llm = _build_bound_llm(model_name)
    messages: list[BaseMessage] = list(initial_messages)
    tools_used: list[str] = []
    recommended_cards: list[dict] = []
    seen_card_ids: set[str] = set()
    ai_response: Optional[AIMessage] = None

    for _ in range(MAX_TOOL_ITERATIONS):
        ai_response = bound_llm.invoke(messages)
        messages.append(ai_response)

        if not ai_response.tool_calls:
            break

        for tool_call in ai_response.tool_calls:
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("args", {}) or {}
            tool_call_id = tool_call.get("id", "")
            tools_used.append(tool_name)

            tool_fn = TOOLS_BY_NAME.get(tool_name)
            if tool_fn is None:
                tool_result = json.dumps({"error": f"Unknown tool '{tool_name}'."})
            else:
                try:
                    raw_result = tool_fn.invoke(tool_args)
                    tool_result = (
                        raw_result
                        if isinstance(raw_result, str)
                        else json.dumps(raw_result, ensure_ascii=False)
                    )
                except Exception as tool_exc:
                    tool_result = json.dumps({"error": str(tool_exc)})

            if tool_name == "get_card_details_and_link":
                _extract_recommended_cards(
                    tool_result,
                    recommended_cards,
                    seen_card_ids,
                )

            messages.append(
                ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call_id,
                )
            )

    if ai_response is not None and ai_response.tool_calls:
        plain_llm = _build_plain_llm(model_name)
        try:
            ai_response = plain_llm.invoke(messages)
        except Exception as plain_exc:
            if not _is_tool_call_error(plain_exc):
                raise
            tool_notes = [
                str(msg.content) for msg in messages if isinstance(msg, ToolMessage)
            ]
            clean_synthesis_messages = [
                *initial_messages,
                HumanMessage(
                    content=(
                        "Verified tool outputs:\n"
                        + "\n".join(tool_notes)
                        + "\nSummarize the final recommendation concisely."
                    )
                ),
            ]
            ai_response = plain_llm.invoke(clean_synthesis_messages)

    reply_text = _extract_text_content(ai_response.content if ai_response else "")
    return reply_text, recommended_cards, tools_used


def run_concierge_turn(
    user_message: str,
    chat_history: list[dict] | None = None,
    user_profile: dict | None = None,
) -> dict:
    """Execute one concierge conversation turn with model fallback and bounded tool calling.

    Args:
        user_message: Latest user prompt or question.
        chat_history: Prior turns as [{"role": "user" | "assistant", "content": str}].
        user_profile: Optional UI quick-filter constraints (e.g., max_annual_fee_inr,
            monthly_spend_inr, require_rupay_upi).

    Returns:
        Dict with keys: reply, recommended_cards, tools_used, updated_history.
    """
    clean_input = user_message.strip()
    base_history = list(chat_history) if chat_history else []
    tools_used: list[str] = []
    recommended_cards: list[dict] = []

    if not clean_input:
        fallback_reply = (
            "Quick check so I filter accurately: **Your Age** `[e.g., 24]` and "
            "**Top Monthly Spend** `[e.g., ₹20k on UPI & dining]`?"
        )
        return {
            "reply": fallback_reply,
            "recommended_cards": [],
            "tools_used": [],
            "updated_history": base_history,
        }

    initial_messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        *_build_history_messages(base_history),
        HumanMessage(content=_format_user_turn(clean_input, user_profile)),
    ]

    try:
        try:
            reply_text, recommended_cards, tools_used = _execute_turn_with_model(
                PRIMARY_MODEL,
                initial_messages,
            )
        except Exception as primary_exc:
            if not _is_retryable_model_error(primary_exc):
                raise
            logger.warning(
                "Primary model '%s' failed (%s); retrying with '%s'.",
                PRIMARY_MODEL,
                primary_exc,
                FALLBACK_MODEL,
            )
            try:
                reply_text, recommended_cards, tools_used = _execute_turn_with_model(
                    FALLBACK_MODEL,
                    initial_messages,
                )
            except Exception as fallback_exc:
                if _is_tool_call_error(fallback_exc):
                    logger.warning(
                        "Fallback model '%s' hit tool-call error (%s); falling back to plain LLM.",
                        FALLBACK_MODEL,
                        fallback_exc,
                    )
                    plain_response = _build_plain_llm(FALLBACK_MODEL).invoke(initial_messages)
                    reply_text = _extract_text_content(plain_response.content)
                    recommended_cards = []
                    tools_used = []
                else:
                    raise

        if not reply_text:
            reply_text = (
                "I could not generate a complete recommendation right now. "
                "Please share your age and preferred spend category and try again."
            )
    except Exception as exc:
        logger.warning("Concierge turn failed: %s", exc)
        reply_text = (
            "The recommendation service is temporarily unavailable due to a connection or "
            "rate-limit issue. Please try again in a few moments."
        )

    updated_history = [
        *base_history,
        {"role": "user", "content": clean_input},
        {"role": "assistant", "content": reply_text},
    ]

    return {
        "reply": reply_text,
        "recommended_cards": recommended_cards,
        "tools_used": tools_used,
        "updated_history": updated_history,
    }


if __name__ == "__main__":
    smoke_queries = [
        (
            "Age-19 Query",
            "I am 19 years old looking for my first credit card for online shopping under Rs 500 annual fee.",
        ),
        (
            "Age-25 RuPay UPI Query",
            "I am 25 years old earning Rs 35000 per month and want the best RuPay UPI cashback card under Rs 500 annual fee.",
        ),
    ]
    for label, query in smoke_queries:
        print(f"\n=== {label} ===")
        turn_result = run_concierge_turn(query)
        print(turn_result["reply"])
        print(
            f"[tools_used={turn_result['tools_used']} | "
            f"recommended_cards={[c.get('card_id') for c in turn_result['recommended_cards']]}]"
        )
