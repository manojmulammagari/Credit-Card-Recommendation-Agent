"""FastAPI REST microservice wrapping LangGraph + ChatGroq and Hybrid Neural RAG."""

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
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
logger = logging.getLogger(__name__)

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
ROOT_DIR: Path = Path(__file__).resolve().parent
INDEX_PATH: Path = ROOT_DIR / "index.html"
LEADS_PATH: Path = ROOT_DIR / "leads.json"
DEFAULT_PORT: int = 8000
MS_PER_SECOND: int = 1000

_LEADS_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Log startup readiness and local UI/API docs URLs."""
    logger.info(
        "MaroPaisa Web & App Concierge starting: %d packages loaded | GROQ_API_KEY=%s",
        len(SERVICES_DATA),
        bool(GROQ_API_KEY),
    )
    logger.info("Local UI ready at http://localhost:8000  |  API Docs at http://localhost:8000/docs")
    yield
    logger.info("MaroPaisa Web & App Concierge shut down cleanly.")


app = FastAPI(
    title="MaroPaisa Web & App Development Concierge API",
    version="2.0.0",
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
    readiness_state: Optional[str] = None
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
    graph_trace: list[str] = Field(default_factory=list)
    intent: str = "discovery_answer"
    latency_ms: int


class LeadRequest(BaseModel):
    """Client architecture call inquiry payload for POST /lead."""

    name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(..., min_length=7, max_length=25)
    package_id: Optional[str] = None
    package_name: Optional[str] = None
    notes: Optional[str] = None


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
    """Return service readiness, agent framework, RAG engine, and package count."""
    return {
        "status": "ok",
        "service": "maropaisa-web-app-concierge",
        "agent_framework": "LangGraph + ChatGroq",
        "rag_engine": "FastEmbed (BAAI/bge-small-en-v1.5) + BM25 RRF",
        "packages_loaded": len(SERVICES_DATA),
    }


@app.get("/questionnaire")
def get_questionnaire() -> dict:
    """Return the 5-stage adaptive discovery tree, ranking weights, and architecture."""
    return {
        "stages": QUESTIONNAIRE_FLOW,
        "ranking_weights": RANKING_WEIGHTS,
        "architecture": "5-Node LangGraph StateGraph + Neural Hybrid RRF",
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
def chat(req: ChatRequest) -> ChatResponse:
    """Run one LangGraph concierge turn inside FastAPI's worker threadpool."""
    start = time.perf_counter()
    if not GROQ_API_KEY:
        first_q = QUESTIONNAIRE_FLOW[0]
        return ChatResponse(
            reply=(
                "GROQ_API_KEY is not configured. Please add `GROQ_API_KEY=your_groq_api_key_here` "
                "to your `.env` file and restart the server."
            ),
            recommended_packages=[],
            collected_slots=req.collected_slots.model_dump(exclude_none=True),
            next_question=first_q,
            quick_chips=list(first_q.get("quick_chips", [])),
            graph_trace=[],
            intent="discovery_answer",
            latency_ms=int((time.perf_counter() - start) * MS_PER_SECOND),
        )

    try:
        result = run_agent_turn(
            user_message=req.message,
            chat_history=[m.model_dump() for m in req.chat_history],
            collected_slots=req.collected_slots.model_dump(),
        )
        latency_ms = int((time.perf_counter() - start) * MS_PER_SECOND)
        return ChatResponse(
            reply=result["reply"],
            recommended_packages=result["recommended_packages"],
            collected_slots=result["collected_slots"],
            next_question=result["next_question"],
            quick_chips=result["quick_chips"],
            graph_trace=result["graph_trace"],
            intent=result["intent"],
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
