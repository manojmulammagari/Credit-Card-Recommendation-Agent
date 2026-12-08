"""FastAPI backend for the MaroPaisa Website & App Development AI Concierge."""

import json
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from rag_engine import (
    QUESTIONNAIRE_FLOW,
    RANKING_WEIGHTS,
    SERVICES_DATA,
    get_next_question,
    list_all_packages,
    retrieve_and_rank_packages,
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_API_URL: str = "https://api.groq.com/openai/v1/chat/completions"
PRIMARY_MODEL: str = "openai/gpt-oss-20b"
FALLBACK_MODEL: str = "openai/gpt-oss-120b"

ROOT_DIR: Path = Path(__file__).resolve().parent
INDEX_PATH: Path = ROOT_DIR / "index.html"
LEADS_PATH: Path = ROOT_DIR / "leads.json"
DEFAULT_PORT: int = 8000
MS_PER_SECOND: int = 1000
MAX_GROQ_TOKENS: int = 1024
GROQ_TEMPERATURE: float = 0.2
DEFAULT_BUDGET_INR: int = 150000
DEFAULT_TIMELINE_WEEKS: int = 8

GREETING_WORDS: frozenset[str] = frozenset({"hi", "hii", "hello", "hey", "helo"})
DIRECT_QUERY_KEYWORDS: tuple[str, ...] = (
    "show",
    "recommend",
    "price",
    "cost",
    "package",
    "quote",
    "under",
    "difference",
    "vs",
    "how much",
    "which stack",
    "flutter",
    "react native",
    "next.js",
)
FEATURE_KEYWORDS: tuple[str, ...] = (
    "razorpay",
    "upi",
    "payment",
    "whatsapp",
    "admin",
    "gps",
    "tracking",
    "booking",
    "dashboard",
    "catalog",
    "crm",
    "chatbot",
    "ai",
    "seo",
    "shiprocket",
    "auth",
    "subscription",
)
DEFAULT_FOLLOWUP_CHIPS: list[str] = [
    "Book Free Architecture Call",
    "Compare tech stacks",
    "Adjust budget",
]

_LEADS_LOCK = threading.Lock()
_http_client = httpx.Client(timeout=20.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Log service readiness on startup and close shared HTTP client on shutdown."""
    logger.info(
        "MaroPaisa Web & App Concierge starting: %d packages loaded | GROQ_API_KEY=%s",
        len(SERVICES_DATA),
        bool(GROQ_API_KEY),
    )
    logger.info("Local UI ready at http://localhost:8000  |  API Docs at http://localhost:8000/docs")
    yield
    _http_client.close()
    logger.info("MaroPaisa Web & App Concierge shut down cleanly.")


app = FastAPI(
    title="MaroPaisa Web & App Development Concierge API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    """Single conversation turn between user and assistant."""

    role: Literal["user", "assistant"]
    content: str


class ClientSlots(BaseModel):
    """Structured discovery slots collected across the conversation."""

    platform: Optional[str] = None
    business_type: Optional[str] = None
    core_features: Optional[str] = None
    budget_inr: Optional[int] = Field(default=None, ge=0)
    timeline_weeks: Optional[int] = Field(default=None, ge=1)


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    message: str = Field(..., min_length=1, max_length=1000)
    chat_history: list[ChatMessage] = Field(default_factory=list)
    collected_slots: ClientSlots = Field(default_factory=ClientSlots)


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    reply: str
    recommended_packages: list[dict] = Field(default_factory=list)
    collected_slots: dict
    next_question: Optional[dict] = None
    quick_chips: list[str] = Field(default_factory=list)
    latency_ms: int


class LeadRequest(BaseModel):
    """Client architecture call inquiry payload for POST /lead."""

    name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(..., min_length=7, max_length=25)
    package_id: Optional[str] = None
    package_name: Optional[str] = None
    notes: Optional[str] = None


def _detect_platform(msg_lower: str) -> Optional[str]:
    """Deterministically detect platform target from user message."""
    if (
        "website + app" in msg_lower
        or "website + mobile app" in msg_lower
        or "web and app" in msg_lower
        or "website and app" in msg_lower
        or "web + app" in msg_lower
        or re.search(r"\bboth\b", msg_lower)
    ):
        return "web_and_app"

    has_web = any(
        kw in msg_lower
        for kw in ("website", "web", "site", "landing", "portal", "store")
    )
    has_app = any(
        kw in msg_lower
        for kw in ("app", "mobile", "flutter", "react native", "android", "ios", "iphone")
    )
    if "pwa" in msg_lower or "progressive web" in msg_lower:
        return "pwa"
    if has_web and has_app:
        return "web_and_app"

    has_android = "android" in msg_lower
    has_ios = "ios" in msg_lower or "iphone" in msg_lower
    if has_android and not has_ios:
        return "android"
    if has_ios and not has_android:
        return "ios"
    if has_app:
        return "cross_platform"
    if has_web:
        return "website"
    return None


def _detect_business_type(msg_lower: str) -> Optional[str]:
    """Deterministically detect business vertical/domain from user message."""
    rules: tuple[tuple[tuple[str, ...], str], ...] = (
        (("d2c",), "d2c"),
        (("e-commerce", "ecommerce", "online store", "shop", "store"), "ecommerce"),
        (("clinic", "salon", "booking", "appointment", "service booking"), "service_booking"),
        (("course", "coaching", "lms", "edtech"), "edtech"),
        (("doctor", "hospital", "telemed", "healthcare", "health"), "healthcare"),
        (("real estate", "realestate", "property"), "realestate"),
        (("b2b", "wholesale", "rfq"), "b2b"),
        (("saas", "mvp"), "saas"),
        (("marketplace", "multi-vendor"), "marketplace"),
        (("fintech", "wealth", "finance"), "fintech"),
        (("startup",), "startup"),
        (("msme", "corporate", "business", "company"), "msme"),
    )
    for keywords, label in rules:
        if any(kw in msg_lower for kw in keywords):
            return label
    return None


def _parse_budget_inr(msg_lower: str) -> Optional[int]:
    """Parse Indian currency budgets (lakhs, crores, k, raw INR) from text."""
    clean = msg_lower.replace(",", "")
    amounts: list[int] = []

    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)\b", clean):
        amounts.append(int(float(m.group(1)) * 100_000))
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:cr|crore|crores)\b", clean):
        amounts.append(int(float(m.group(1)) * 10_000_000))
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*k\b", clean):
        amounts.append(int(float(m.group(1)) * 1_000))
    for m in re.finditer(r"(?:₹|rs\.?\s*)?(\d{4,})\b", clean):
        amounts.append(int(m.group(1)))

    return max(amounts) if amounts else None


def _parse_timeline_weeks(msg_lower: str) -> Optional[int]:
    """Parse delivery timeline in weeks from text."""
    weeks: list[int] = []
    for m in re.finditer(r"(\d+)\s*(?:week|weeks|wk|wks)\b", msg_lower):
        weeks.append(max(1, int(m.group(1))))
    if weeks:
        return max(weeks)

    months = [int(m.group(1)) * 4 for m in re.finditer(r"(\d+)\s*(?:month|months|mo)\b", msg_lower)]
    if months:
        return max(1, max(months))

    days = [max(1, round(int(m.group(1)) / 7)) for m in re.finditer(r"(\d+)\s*(?:day|days)\b", msg_lower)]
    if days:
        return max(days)

    if "urgent" in msg_lower or "asap" in msg_lower:
        return 2
    return None


def _extract_slots_deterministic(
    message: str,
    existing_slots: dict,
    last_assistant_msg: str = "",
) -> dict:
    """Extract slots deterministically in <2ms using rules and question context."""
    slots = {k: v for k, v in existing_slots.items() if v is not None and v != ""}
    clean_msg = message.strip()
    msg_lower = clean_msg.lower()
    last_q_lower = last_assistant_msg.lower()

    platform = _detect_platform(msg_lower)
    if platform is not None:
        slots["platform"] = platform

    business_type = _detect_business_type(msg_lower)
    if business_type is not None:
        slots["business_type"] = business_type

    budget = _parse_budget_inr(msg_lower)
    if budget is not None:
        slots["budget_inr"] = budget

    timeline = _parse_timeline_weeks(msg_lower)
    if timeline is not None:
        slots["timeline_weeks"] = timeline

    matched_features = [kw for kw in FEATURE_KEYWORDS if kw in msg_lower]
    if matched_features and "core_features" not in slots:
        slots["core_features"] = clean_msg[:120]

    # Context-aware fallback capture based on the immediately preceding assistant question
    is_uncertain = any(tok in msg_lower for tok in ("not sure", "flexible", "standard", "anything", "any"))

    if any(tok in last_q_lower for tok in ("key features", "day one", "integrations")):
        if clean_msg and "core_features" not in slots:
            slots["core_features"] = clean_msg[:120]
    elif any(tok in last_q_lower for tok in ("go live", "timeline", "aiming")):
        if is_uncertain and "timeline_weeks" not in slots:
            slots["timeline_weeks"] = DEFAULT_TIMELINE_WEEKS
    elif "budget" in last_q_lower:
        if is_uncertain and "budget_inr" not in slots:
            slots["budget_inr"] = DEFAULT_BUDGET_INR
    elif "type of business" in last_q_lower or "use case" in last_q_lower:
        if clean_msg and "business_type" not in slots:
            slots["business_type"] = "msme"
    elif "looking to build" in last_q_lower:
        if is_uncertain and "platform" not in slots:
            slots["platform"] = "website"

    return slots


def _resolve_next_question(merged_slots: dict, chat_history: list[dict]) -> Optional[dict]:
    """Return the next unanswered question while preventing repeated prompts."""
    recent_assistant_msgs = [
        str(msg.get("content", "")).lower()
        for msg in chat_history
        if str(msg.get("role", "")).lower() == "assistant"
    ][-2:]

    slot_defaults: dict[str, object] = {
        "platform": "website",
        "business_type": "msme",
        "core_features": "standard",
        "budget_inr": DEFAULT_BUDGET_INR,
        "timeline_weeks": DEFAULT_TIMELINE_WEEKS,
    }

    for _ in range(len(QUESTIONNAIRE_FLOW)):
        question = get_next_question(merged_slots)
        if question is None:
            return None

        q_text = question["question"].lower()
        already_asked = any(q_text in prev for prev in recent_assistant_msgs)
        if not already_asked:
            return question

        slot_name = question["slot"]
        merged_slots[slot_name] = slot_defaults.get(slot_name, "standard")

    return None


def _clean_plain_text(raw_text: str) -> str:
    """Strip reasoning tags and surrounding Markdown code fences from LLM output."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json|markdown|md)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_json_safe(raw_text: str) -> Optional[dict]:
    """Safely extract and parse the outermost JSON object from LLM text."""
    cleaned = _clean_plain_text(raw_text)
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _call_groq_resilient(system_prompt: str, user_prompt: str) -> dict:
    """Call Groq with 3-tier fallback (JSON mode -> plain 20B -> plain 120B)."""
    if not GROQ_API_KEY:
        raise RuntimeError("Missing GROQ_API_KEY")

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # Tier 1: Primary model with JSON mode
    tier1_payload = {
        "model": PRIMARY_MODEL,
        "temperature": GROQ_TEMPERATURE,
        "max_tokens": MAX_GROQ_TOKENS,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    resp1 = _http_client.post(GROQ_API_URL, headers=headers, json=tier1_payload)
    if resp1.status_code == 200:
        content1 = resp1.json()["choices"][0]["message"].get("content", "")
        parsed1 = _parse_json_safe(content1)
        if parsed1 and str(parsed1.get("reply", "")).strip():
            return parsed1

    logger.warning("Groq Tier 1 failed (status=%d); retrying Tier 2 plain mode.", resp1.status_code)

    # Tier 2: Primary model without response_format
    tier2_payload = {
        "model": PRIMARY_MODEL,
        "temperature": GROQ_TEMPERATURE,
        "max_tokens": MAX_GROQ_TOKENS,
        "reasoning_effort": "low",
        "messages": messages,
    }
    resp2 = _http_client.post(GROQ_API_URL, headers=headers, json=tier2_payload)
    if resp2.status_code == 200:
        content2 = resp2.json()["choices"][0]["message"].get("content", "")
        parsed2 = _parse_json_safe(content2)
        if parsed2 and str(parsed2.get("reply", "")).strip():
            return parsed2
        plain2 = _clean_plain_text(content2)
        if plain2:
            return {"reply": plain2, "quick_chips": []}

    logger.warning("Groq Tier 2 failed (status=%d); retrying Tier 3 fallback model.", resp2.status_code)

    # Tier 3: Fallback 120B model plain completion
    tier3_payload = {
        "model": FALLBACK_MODEL,
        "temperature": GROQ_TEMPERATURE,
        "max_tokens": MAX_GROQ_TOKENS,
        "messages": messages,
    }
    resp3 = _http_client.post(GROQ_API_URL, headers=headers, json=tier3_payload)
    if resp3.status_code == 200:
        content3 = resp3.json()["choices"][0]["message"].get("content", "")
        parsed3 = _parse_json_safe(content3)
        if parsed3 and str(parsed3.get("reply", "")).strip():
            return parsed3
        plain3 = _clean_plain_text(content3)
        if plain3:
            return {"reply": plain3, "quick_chips": []}

    raise RuntimeError(
        f"Groq API unavailable across all tiers (last status={resp3.status_code})."
    )


def _build_offline_recommendation(matches: list[dict]) -> str:
    """Build a crisp deterministic recommendation reply if Groq is unreachable."""
    if not matches:
        return "Please share your preferred platform (website or app) and budget in ₹ so I can match packages."
    lines = ["Here are the top matching MaroPaisa packages for your requirements:\n"]
    for idx, pkg in enumerate(matches[:3], start=1):
        stack = ", ".join(pkg.get("tech_stack", [])[:3])
        lines.append(
            f"{idx}. **{pkg['name']}** — Starts at **₹{pkg['starting_price_inr']:,}** "
            f"({pkg['timeline_weeks']}, `{stack}`). {pkg['headline_value']}"
        )
    return "\n".join(lines)


def run_concierge_pipeline(
    user_message: str,
    chat_history: list[dict],
    existing_slots: dict,
) -> dict:
    """Execute single-pass slot extraction, BM25 retrieval, and resilient Groq generation."""
    clean_msg = user_message.strip()
    msg_lower = clean_msg.lower()

    if msg_lower.rstrip("!.") in GREETING_WORDS and not chat_history:
        first_question = QUESTIONNAIRE_FLOW[0]
        return {
            "reply": f"Hi! I'm your MaroPaisa Website & App Advisor. {first_question['question']}",
            "recommended_packages": [],
            "collected_slots": dict(existing_slots),
            "next_question": first_question,
            "quick_chips": list(first_question.get("quick_chips", [])),
        }

    last_assistant_msg = next(
        (
            str(m.get("content", ""))
            for m in reversed(chat_history)
            if str(m.get("role", "")).lower() == "assistant"
        ),
        "",
    )
    merged_slots = _extract_slots_deterministic(clean_msg, existing_slots, last_assistant_msg)
    next_q = _resolve_next_question(merged_slots, chat_history)

    is_direct_query = any(kw in msg_lower for kw in DIRECT_QUERY_KEYWORDS)

    rag_result = retrieve_and_rank_packages(
        query=clean_msg,
        platform=merged_slots.get("platform"),
        business_type=merged_slots.get("business_type"),
        max_budget_inr=merged_slots.get("budget_inr"),
        max_weeks=merged_slots.get("timeline_weeks"),
        top_k=3,
    )
    top_matches = rag_result["matches"]

    if not GROQ_API_KEY:
        return {
            "reply": (
                "GROQ_API_KEY is not configured. Please add `GROQ_API_KEY=your_groq_api_key_here` "
                "to your `.env` file (see `.env.example`) and restart the server."
            ),
            "recommended_packages": [],
            "collected_slots": merged_slots,
            "next_question": next_q,
            "quick_chips": list(next_q.get("quick_chips", [])) if next_q else [],
        }

    # Discovery mode: ask ONLY the next unanswered question
    if next_q is not None and not is_direct_query:
        discovery_sys = (
            "You are MaroPaisa's consultative Website & App Solutions Architect.\n"
            "Acknowledge what the client just shared in 1 short warm sentence, then ask ONLY the "
            "provided next_question. Never ask multiple questions.\n"
            'Return JSON: {"reply": "..."}'
        )
        discovery_user = json.dumps(
            {
                "user_message": clean_msg,
                "collected_slots": merged_slots,
                "next_question": next_q["question"],
            },
            ensure_ascii=False,
        )
        try:
            res = _call_groq_resilient(discovery_sys, discovery_user)
            reply_text = str(res.get("reply") or next_q["question"]).strip()
        except Exception as exc:
            logger.warning("Discovery Groq call failed; using direct question: %s", exc)
            reply_text = next_q["question"]

        return {
            "reply": reply_text,
            "recommended_packages": [],
            "collected_slots": merged_slots,
            "next_question": next_q,
            "quick_chips": list(next_q.get("quick_chips", [])),
        }

    # Recommendation / Q&A mode: single LLM pass grounded in top_matches
    compact_matches = [
        {
            "package_id": pkg["package_id"],
            "name": pkg["name"],
            "vertical": pkg["vertical"],
            "starting_price_inr": pkg["starting_price_inr"],
            "price_range_inr": pkg["price_range_inr"],
            "timeline_weeks": pkg["timeline_weeks"],
            "tech_stack": pkg["tech_stack"],
            "deliverables": pkg["deliverables"][:4],
            "post_launch_support": pkg["post_launch_support"],
            "recurring_third_party_costs": pkg["recurring_third_party_costs"],
            "match_score": pkg["match_score"],
            "fit_reason": pkg["fit_reason"],
        }
        for pkg in top_matches
    ]

    rec_sys = (
        "You are MaroPaisa's senior Website & App Solutions Architect.\n"
        "Return valid JSON: "
        '{"reply": "crisp scannable Markdown under 150 words", '
        '"quick_chips": ["2 to 3 relevant next-step follow-up prompts"]}.\n'
        "If the user asked a general tech/comparison question, answer it directly and clearly. "
        "Otherwise recommend the best 2-3 matched packages with exact ₹ starting prices, "
        "timelines, tech stack, key deliverables, and transparent third-party/AMC notes."
    )
    rec_user = json.dumps(
        {
            "user_message": clean_msg,
            "collected_slots": merged_slots,
            "matched_packages": compact_matches,
        },
        ensure_ascii=False,
    )

    try:
        res = _call_groq_resilient(rec_sys, rec_user)
        reply_text = str(res.get("reply") or _build_offline_recommendation(top_matches)).strip()
        raw_chips = res.get("quick_chips")
        quick_chips = (
            [str(c) for c in raw_chips[:3]]
            if isinstance(raw_chips, list) and raw_chips
            else list(DEFAULT_FOLLOWUP_CHIPS)
        )
    except Exception as exc:
        logger.warning("Recommendation Groq call failed; returning deterministic summary: %s", exc)
        reply_text = _build_offline_recommendation(top_matches)
        quick_chips = list(DEFAULT_FOLLOWUP_CHIPS)

    return {
        "reply": reply_text,
        "recommended_packages": top_matches,
        "collected_slots": merged_slots,
        "next_question": None,
        "quick_chips": quick_chips,
    }


@app.get("/")
def root():
    """Serve index.html if present in root directory, otherwise return API status JSON."""
    if INDEX_PATH.is_file():
        return FileResponse(INDEX_PATH)
    return JSONResponse(
        {"message": "MaroPaisa Web & App Concierge API is running. Visit /docs for endpoints."}
    )


@app.get("/health")
def health() -> dict:
    """Return service readiness, loaded package count, and primary Groq model."""
    return {
        "status": "ok",
        "service": "maropaisa-web-app-concierge",
        "packages_loaded": len(SERVICES_DATA),
        "model": PRIMARY_MODEL,
    }


@app.get("/questionnaire")
def get_questionnaire() -> dict:
    """Return the 5-stage adaptive discovery tree and transparent ranking weights."""
    return {
        "stages": QUESTIONNAIRE_FLOW,
        "ranking_weights": RANKING_WEIGHTS,
    }


@app.get("/packages")
def get_packages(
    vertical: Optional[str] = Query(default=None),
    max_budget_inr: Optional[int] = Query(default=None, ge=0),
) -> dict:
    """List packages optionally filtered by vertical and maximum starting budget in INR."""
    items = list_all_packages(vertical=vertical)
    if max_budget_inr is not None:
        items = [pkg for pkg in items if pkg["starting_price_inr"] <= max_budget_inr]
    return {
        "total": len(items),
        "packages": items,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Run the single-pass concierge pipeline inside FastAPI's worker threadpool."""
    start = time.perf_counter()
    try:
        history_dicts = [msg.model_dump() for msg in request.chat_history]
        slots_dict = request.collected_slots.model_dump(exclude_none=True)
        result = run_concierge_pipeline(
            user_message=request.message,
            chat_history=history_dicts,
            existing_slots=slots_dict,
        )
        latency_ms = int((time.perf_counter() - start) * MS_PER_SECOND)
        return ChatResponse(
            reply=result["reply"],
            recommended_packages=result["recommended_packages"],
            collected_slots=result["collected_slots"],
            next_question=result["next_question"],
            quick_chips=result["quick_chips"],
            latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.exception("Unhandled error in /chat endpoint")
        raise HTTPException(status_code=500, detail=f"Concierge error: {str(exc)}") from exc


@app.post("/lead")
def create_lead(request: LeadRequest) -> dict:
    """Append a timestamped architecture call inquiry to leads.json."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "name": request.name.strip(),
        "phone": request.phone.strip(),
        "package_id": request.package_id,
        "package_name": request.package_name,
        "notes": request.notes,
    }
    with _LEADS_LOCK:
        leads: list[dict] = []
        if LEADS_PATH.is_file():
            try:
                loaded = json.loads(LEADS_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    leads = loaded
            except (json.JSONDecodeError, OSError):
                leads = []
        leads.append(entry)
        LEADS_PATH.write_text(
            json.dumps(leads, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return {
        "status": "booked",
        "message": "Architecture call request received!",
    }


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", DEFAULT_PORT)),
        reload=False,
    )
