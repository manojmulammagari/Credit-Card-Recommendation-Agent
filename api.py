"""Stateless FastAPI microservice exposing the MaroPaisa LangGraph agent and Hybrid RAG."""

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from graph_agent import run_agent_turn
from rag_engine import (
    QUESTIONNAIRE_FLOW,
    RANKING_WEIGHTS,
    SERVICES_DATA,
    list_all_packages,
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("maropaisa.api")

ROOT_DIR: Path = Path(__file__).resolve().parent
INDEX_PATH: Path = ROOT_DIR / "index.html"
LEADS_PATH: Path = ROOT_DIR / "leads.json"
DEFAULT_PORT: int = 8000
MS_PER_SECOND: int = 1000
MAX_HISTORY_TURNS: int = 10

_LEADS_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Log startup readiness, loaded package count, and local UI/docs URLs."""
    logger.info("Loaded %d service packages into Hybrid RAG catalog.", len(SERVICES_DATA))
    logger.info("Local UI ready at http://localhost:8000  |  API Docs at http://localhost:8000/docs")
    yield
    logger.info("MaroPaisa Web & App Concierge API shut down cleanly.")


app = FastAPI(
    title="MaroPaisa Web & App Development Concierge API",
    version="2.1.0",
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


class ChatRequest(BaseModel):
    """Stateless request payload for POST /chat."""

    message: str = Field(..., min_length=1, max_length=1200)
    chat_history: list[ChatMessage] = Field(default_factory=list)
    collected_slots: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """Structured response payload for POST /chat."""

    reply: str
    recommended_packages: list[dict] = Field(default_factory=list)
    collected_slots: dict[str, Any] = Field(default_factory=dict)
    next_question: Optional[dict] = None
    quick_chips: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    graph_trace: list[str] = Field(default_factory=list)
    intent: str = "conversational_agent"
    latency_ms: int


class LeadRequest(BaseModel):
    """Client architecture call booking payload for POST /lead."""

    name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(..., min_length=7, max_length=25)
    package_id: Optional[str] = None
    package_name: Optional[str] = None
    notes: Optional[str] = Field(default=None, max_length=500)


@app.get("/")
def root():
    """Serve index.html if present alongside api.py, otherwise return API status JSON."""
    if INDEX_PATH.is_file():
        return FileResponse(INDEX_PATH)
    return JSONResponse({"status": "ok", "docs": "/docs"})


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service readiness, agent framework, RAG engine, and config status."""
    return {
        "status": "ok",
        "service": "maropaisa-web-app-concierge",
        "agent_framework": "LangGraph Tool-Calling + ChatGroq",
        "rag_engine": "FastEmbed (BAAI/bge-small-en-v1.5) + BM25 RRF",
        "packages_loaded": len(SERVICES_DATA),
        "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
    }


@app.get("/questionnaire")
def get_questionnaire() -> dict[str, Any]:
    """Return discovery stages, ranking weights, and architecture description."""
    return {
        "stages": QUESTIONNAIRE_FLOW,
        "ranking_weights": RANKING_WEIGHTS,
        "architecture": "LangGraph Tool-Calling Agent + FastEmbed/BM25 RRF",
    }


@app.get("/packages")
def get_packages(
    vertical: Optional[str] = Query(default=None),
    max_budget_inr: Optional[int] = Query(default=None, ge=0),
) -> dict[str, Any]:
    """List packages optionally filtered by vertical and maximum starting budget in INR."""
    items = list_all_packages(vertical=vertical)
    if max_budget_inr is not None:
        items = [pkg for pkg in items if pkg["starting_price_inr"] <= max_budget_inr]
    return {
        "total": len(items),
        "packages": items,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, response: Response) -> ChatResponse:
    """Execute one LangGraph tool-calling turn in FastAPI's worker threadpool."""
    if not os.getenv("GROQ_API_KEY", "").strip():
        response.headers["X-Response-Time-Ms"] = "0"
        return ChatResponse(
            reply=(
                "GROQ_API_KEY is not configured yet. Please add it to your "
                "environment variables or .env file."
            ),
            latency_ms=0,
        )

    start = time.perf_counter()
    try:
        result = run_agent_turn(
            user_message=req.message.strip(),
            chat_history=[m.model_dump() for m in req.chat_history[-MAX_HISTORY_TURNS:]],
            collected_slots=req.collected_slots,
        )
        latency_ms = int((time.perf_counter() - start) * MS_PER_SECOND)
        response.headers["X-Response-Time-Ms"] = str(latency_ms)
        return ChatResponse(
            reply=result["reply"],
            recommended_packages=result.get("recommended_packages", []),
            collected_slots=result.get("collected_slots", {}),
            next_question=result.get("next_question"),
            quick_chips=result.get("quick_chips", []),
            tools_used=result.get("tools_used", []),
            graph_trace=result.get("graph_trace", []),
            intent=result.get("intent", "conversational_agent"),
            latency_ms=latency_ms,
        )
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * MS_PER_SECOND)
        response.headers["X-Response-Time-Ms"] = str(latency_ms)
        logger.exception("Error in /chat endpoint: %s", exc)
        return ChatResponse(
            reply=(
                "Sorry, I ran into a temporary issue while processing your request. "
                "Please try again in a moment."
            ),
            collected_slots=req.collected_slots,
            latency_ms=latency_ms,
        )


@app.post("/lead")
def create_lead(request: LeadRequest) -> dict[str, str]:
    """Log captured lead to stdout for cloud log streams and persist to leads.json."""
    lead_record: dict[str, Optional[str]] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "name": request.name.strip(),
        "phone": request.phone.strip(),
        "package_id": request.package_id,
        "package_name": request.package_name,
        "notes": request.notes,
    }
    logger.info("LEAD_CAPTURED %s", json.dumps(lead_record, ensure_ascii=False))

    with _LEADS_LOCK:
        try:
            leads: list[dict] = []
            if LEADS_PATH.is_file():
                loaded = json.loads(LEADS_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    leads = loaded
            leads.append(lead_record)
            LEADS_PATH.write_text(
                json.dumps(leads, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not persist lead to leads.json: %s", exc)

    return {
        "status": "booked",
        "message": (
            "Architecture call request received! Our MaroPaisa solutions architect "
            "will reach out shortly."
        ),
    }


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", DEFAULT_PORT)),
        reload=False,
    )
