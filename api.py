"""FastAPI REST backend for the Credit Card Concierge AI Agent."""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv

load_dotenv()

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent import run_concierge_turn
from rag_tools import CARDS_DATA

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-120b"
API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
API_PORT: int = 8000
MS_PER_SECOND: int = 1000


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Log card catalog and Groq API key readiness on startup and clean shutdown on exit."""
    groq_key_present = bool(os.getenv("GROQ_API_KEY"))
    logger.info(
        "Credit Card Concierge API starting: %d cards loaded | GROQ_API_KEY configured=%s",
        len(CARDS_DATA),
        groq_key_present,
    )
    yield
    logger.info("Credit Card Concierge API shutting down.")


app = FastAPI(
    title="Credit Card Concierge AI API",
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
    """Single conversation message exchanged between user and assistant."""

    role: Literal["user", "assistant"]
    content: str


class UserProfile(BaseModel):
    """Optional UI quick-filter constraints passed alongside a chat request."""

    monthly_spend_inr: Optional[int] = Field(default=None, ge=0, examples=[20000])
    max_annual_fee_inr: Optional[int] = Field(default=None, ge=0, examples=[500])
    require_rupay_upi: Optional[bool] = Field(default=None, examples=[True])
    preferred_category: Optional[str] = Field(default=None, examples=["upi"])
    user_monthly_income_inr: Optional[int] = Field(default=None, ge=0, examples=[40000])


class ChatRequest(BaseModel):
    """Request payload for the concierge /chat endpoint."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        examples=["Best RuPay UPI credit card under ₹500 fee"],
    )
    chat_history: list[ChatMessage] = Field(default_factory=list)
    user_profile: Optional[UserProfile] = None


class ChatResponse(BaseModel):
    """Structured concierge response for web, mobile, and Streamlit frontends."""

    reply: str
    recommended_cards: list[dict]
    tools_used: list[str]
    updated_history: list[dict]
    latency_ms: int


@app.get("/")
def root() -> dict:
    """Provide API status and quick endpoint links when opened in a browser."""
    return {
        "service": "Credit Card Concierge AI API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "cards": "/cards",
        "chat": "/chat",
    }


@app.get("/health")
def health() -> dict:
    """Return service health, loaded card count, and configured Groq model."""
    return {
        "status": "ok",
        "cards_loaded": len(CARDS_DATA),
        "model": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
    }


@app.get("/cards")
def list_cards(
    category: Optional[str] = None,
    rupay_upi: Optional[bool] = None,
    max_annual_fee_inr: Optional[int] = None,
) -> dict:
    """Filter and return cards sorted by user_value_score descending for UI carousels."""
    normalized_category = category.strip().lower() if category else None

    results: list[dict] = []
    for card in CARDS_DATA:
        if normalized_category is not None:
            card_categories = {cat.lower() for cat in card["primary_categories"]}
            if normalized_category not in card_categories:
                continue
        if rupay_upi is not None and card["rupay_upi"] is not rupay_upi:
            continue
        if max_annual_fee_inr is not None and card["annual_fee_inr"] > max_annual_fee_inr:
            continue
        results.append(card)

    results.sort(key=lambda item: item["user_value_score"], reverse=True)
    return {
        "count": len(results),
        "cards": results,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Run one synchronous concierge turn inside FastAPI's worker threadpool."""
    start = time.perf_counter()
    try:
        history_dicts = [msg.model_dump() for msg in request.chat_history]
        profile_dict = (
            request.user_profile.model_dump(exclude_none=True)
            if request.user_profile is not None
            else None
        )
        result = run_concierge_turn(
            user_message=request.message,
            chat_history=history_dicts,
            user_profile=profile_dict,
        )
        latency_ms = int((time.perf_counter() - start) * MS_PER_SECOND)
        return ChatResponse(
            reply=result["reply"],
            recommended_cards=result["recommended_cards"],
            tools_used=result["tools_used"],
            updated_history=result["updated_history"],
            latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.exception("Unhandled error in /chat endpoint")
        raise HTTPException(status_code=500, detail=f"Agent error: {str(exc)}") from exc


if __name__ == "__main__":
    enable_reload = os.getenv("API_RELOAD", "false").lower() == "true"
    uvicorn.run(
        "api:app" if enable_reload else app,
        host=API_HOST,
        port=API_PORT,
        reload=enable_reload,
    )
