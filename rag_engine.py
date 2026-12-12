"""Production Hybrid RAG (FastEmbed ONNX Neural Embeddings + BM25 + RRF) engine."""

import json
import logging
import math
import re
import time
import zlib
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

DATA_PATH: Path = Path(__file__).resolve().parent / "services_data.json"
FAQ_PATH: Path = Path(__file__).resolve().parent / "agency_faq.json"

RANKING_WEIGHTS: dict[str, float] = {
    "hybrid_rag_rrf": 0.40,
    "platform_fit": 0.25,
    "budget_fit": 0.20,
    "timeline_and_value": 0.15,
}

QUESTIONNAIRE_FLOW: list[dict] = [
    {
        "slot": "platform",
        "stage": 1,
        "question": (
            "What are you planning to build first—a business website, an e-commerce store, "
            "a mobile app (Android/iOS), or both?"
        ),
        "why_we_ask": "Determines frontend/mobile stack and app store deployment scope.",
        "quick_chips": [
            "Business Website",
            "E-Commerce Store",
            "Android + iOS App",
            "Website + Mobile App",
        ],
    },
    {
        "slot": "business_type",
        "stage": 2,
        "question": "What type of business or industry is this for?",
        "why_we_ask": "Matches domain workflows like D2C checkout, clinic bookings, EdTech, or SaaS.",
        "quick_chips": [
            "D2C / Retail Brand",
            "Service / Clinic Booking",
            "Startup / SaaS MVP",
            "Corporate / B2B",
        ],
    },
    {
        "slot": "core_features",
        "stage": 3,
        "question": (
            "Which must-have features do you need on day one (e.g., Razorpay UPI, "
            "WhatsApp alerts, booking calendar, admin panel)?"
        ),
        "why_we_ask": "Identifies payment gateways, third-party APIs, and backend complexity.",
        "quick_chips": [
            "Razorpay UPI + Cart",
            "Booking + WhatsApp Alerts",
            "Lead Form + Admin Panel",
            "Custom User Dashboard",
        ],
    },
    {
        "slot": "readiness_state",
        "stage": 4,
        "question": (
            "Are you starting from scratch, or do you already have a domain, "
            "Figma design, or existing store/backend?"
        ),
        "why_we_ask": "Adjusts UI/UX design scope and API integration effort.",
        "quick_chips": [
            "Starting from scratch",
            "Have domain & branding",
            "Have Figma designs",
            "Have existing store/API",
        ],
    },
    {
        "slot": "budget_and_timeline",
        "stage": 5,
        "question": "What approximate budget (in ₹) and target launch timeline are you aiming for?",
        "why_we_ask": "Balances fast MVP launch (1–3 weeks) against full custom builds within your budget.",
        "quick_chips": [
            "Under ₹50k • 2–3 Weeks",
            "₹50k–₹1.5L • 4–6 Weeks",
            "₹1.5L–₹3L • 6–10 Weeks",
            "₹3L+ • Full Custom Build",
        ],
    },
]

SPECIALIZED_VERTICALS: set[str] = {
    "edtech",
    "healthcare",
    "realestate",
    "fintech",
    "marketplace",
}
_ISOLATED_GENERAL_TYPES: set[str] = {"d2c", "ecommerce", "msme", "saas", "startup"}
_GENERAL_BUSINESS_TYPES: set[str] = {"startup", "msme", "b2b", "saas"}
_COMMERCE_SIBLINGS: set[str] = {"d2c", "ecommerce"}

_PLATFORM_SYNONYMS: dict[str, str] = {
    "web": "website",
    "website": "website",
    "business website": "website",
    "site": "website",
    "app": "cross_platform",
    "mobile": "cross_platform",
    "mobile app": "cross_platform",
    "cross_platform": "cross_platform",
    "cross-platform": "cross_platform",
    "flutter": "cross_platform",
    "react native": "cross_platform",
    "android + ios": "cross_platform",
    "android + ios app": "cross_platform",
    "android": "android",
    "ios": "ios",
    "pwa": "pwa",
    "both": "web_and_app",
    "combo": "web_and_app",
    "web_and_app": "web_and_app",
    "website + mobile app": "web_and_app",
}

_EMBED_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
_FALLBACK_DIM: int = 384  # Matches BAAI/bge-small-en-v1.5 dimensionality
_RRF_K: int = 60  # Standard Reciprocal Rank Fusion smoothing constant
_STRETCH_BUDGET_FACTOR: float = 1.25
_MAX_BUDGET_FACTOR: float = 1.60
_SCORE_SCALE: int = 100
_MIN_NGRAM_LEN: int = 3
_MAX_NGRAM_LEN: int = 4


def _load_services_data(path: Path = DATA_PATH) -> list[dict]:
    """Load the service package catalog from JSON."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _tokenize_words(text: str) -> list[str]:
    """Extract lowercase alphanumeric word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _package_to_text(pkg: dict) -> str:
    """Build a searchable document string from key service package fields."""
    parts = [
        pkg.get("name", ""),
        pkg.get("vertical", ""),
        " ".join(pkg.get("platform_tags", [])),
        " ".join(pkg.get("business_types", [])),
        " ".join(pkg.get("tech_stack", [])),
        pkg.get("headline_value", ""),
        " ".join(pkg.get("deliverables", [])),
        " ".join(pkg.get("integrations", [])),
    ]
    return " ".join(parts)


def _hashed_ngram_embedding(text: str, dim: int = _FALLBACK_DIM) -> np.ndarray:
    """Deterministic L2-normalized hashed word + char n-gram embedding fallback."""
    vec = np.zeros(dim, dtype=np.float32)
    words = _tokenize_words(text)
    if not words:
        return vec

    features: list[str] = []
    for word in words:
        features.append(f"w:{word}")
        wlen = len(word)
        if wlen >= _MIN_NGRAM_LEN:
            for n in range(_MIN_NGRAM_LEN, _MAX_NGRAM_LEN + 1):
                if wlen >= n:
                    for idx in range(wlen - n + 1):
                        features.append(f"c{n}:{word[idx : idx + n]}")

    for feat in features:
        bucket = zlib.crc32(feat.encode("utf-8")) % dim
        vec[bucket] += 1.0

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class SparseBM25Scorer:
    """Pure-Python Okapi BM25 scorer over lowercase word tokens."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        """Precompute document frequencies, term counts, and IDF values."""
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = [_tokenize_words(doc) for doc in documents]
        self.num_docs: int = len(self.doc_tokens)
        self.doc_lengths: list[int] = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_len: float = (
            sum(self.doc_lengths) / self.num_docs if self.num_docs > 0 else 1.0
        )

        self.term_freqs: list[dict[str, int]] = []
        doc_freq: dict[str, int] = {}

        for tokens in self.doc_tokens:
            freqs: dict[str, int] = {}
            for token in tokens:
                freqs[token] = freqs.get(token, 0) + 1
            self.term_freqs.append(freqs)
            for unique_token in freqs:
                doc_freq[unique_token] = doc_freq.get(unique_token, 0) + 1

        self.idf: dict[str, float] = {
            token: math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)
            for token, df in doc_freq.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Return raw BM25 relevance scores aligned with the indexed documents."""
        query_tokens = _tokenize_words(query)
        if not query_tokens or self.num_docs == 0:
            return [0.0] * self.num_docs

        scores: list[float] = []
        for idx, freqs in enumerate(self.term_freqs):
            doc_len = self.doc_lengths[idx]
            norm_factor = 1.0 - self.b + self.b * (doc_len / self.avg_doc_len)
            doc_score = 0.0
            for token in query_tokens:
                tf = freqs.get(token, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(token, 0.0)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * norm_factor
                doc_score += idf * (numerator / denominator)
            scores.append(doc_score)
        return scores


class HybridNeuralRetriever:
    """Hybrid retriever fusing FastEmbed ONNX neural embeddings and BM25 via RRF."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        """Initialize FastEmbed (with offline fallback), precompute doc embeddings, and BM25."""
        self.num_docs: int = len(documents)
        self.bm25_scorer = SparseBM25Scorer(documents, k1=k1, b=b)
        self._embed_model = None
        self.engine_name: str = "FastEmbed (BAAI/bge-small-en-v1.5) + BM25 RRF"

        t0 = time.perf_counter()
        try:
            from fastembed import TextEmbedding

            self._embed_model = TextEmbedding(model_name=_EMBED_MODEL_NAME)
            raw_vecs = list(self._embed_model.embed(documents))
            mat = np.asarray(raw_vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            self.doc_embeddings: np.ndarray = mat / norms
        except Exception as exc:
            logger.warning("FastEmbed unavailable (%s); using hashed char-ngram fallback.", exc)
            self._embed_model = None
            self.engine_name = "Hashed Char-Ngram Fallback + BM25 RRF"
            self.doc_embeddings = (
                np.vstack([_hashed_ngram_embedding(doc) for doc in documents])
                if documents
                else np.zeros((0, _FALLBACK_DIM), dtype=np.float32)
            )
        self.embed_load_ms: float = (time.perf_counter() - t0) * 1000.0

    def _embed_query(self, query: str) -> np.ndarray:
        """Encode and L2-normalize a query string into a 1D numpy vector."""
        if self._embed_model is not None:
            q_vec = np.asarray(next(self._embed_model.embed([query])), dtype=np.float32)
            norm = float(np.linalg.norm(q_vec))
            return (q_vec / norm) if norm > 0.0 else q_vec
        return _hashed_ngram_embedding(query)

    @staticmethod
    def _compute_ranks(scores: list[float]) -> list[int]:
        """Assign 1-based descending ranks, breaking ties deterministically by index."""
        ordered = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        ranks = [0] * len(scores)
        for rank_idx, doc_idx in enumerate(ordered, start=1):
            ranks[doc_idx] = rank_idx
        return ranks

    def score_all(self, query: str) -> list[dict[str, float]]:
        """Return per-document vector_cosine, bm25_score, and normalized rrf_score."""
        if self.num_docs == 0:
            return []

        if not query.strip():
            return [
                {"vector_cosine": 0.0, "bm25_score": 0.0, "rrf_score": 0.0}
                for _ in range(self.num_docs)
            ]

        q_vec = self._embed_query(query)
        cosine_scores = [
            float(np.dot(q_vec, self.doc_embeddings[i])) for i in range(self.num_docs)
        ]
        bm25_scores = self.bm25_scorer.score_all(query)

        dense_ranks = self._compute_ranks(cosine_scores)
        bm25_ranks = self._compute_ranks(bm25_scores)

        raw_rrf = [
            (1.0 / (_RRF_K + dense_ranks[i])) + (1.0 / (_RRF_K + bm25_ranks[i]))
            for i in range(self.num_docs)
        ]
        max_rrf = max(raw_rrf) if raw_rrf else 0.0

        results: list[dict[str, float]] = []
        for i in range(self.num_docs):
            rrf_norm = (raw_rrf[i] / max_rrf) if max_rrf > 0.0 else 0.0
            results.append(
                {
                    "vector_cosine": round(cosine_scores[i], 3),
                    "bm25_score": round(bm25_scores[i], 2),
                    "rrf_score": round(rrf_norm, 3),
                }
            )
        return results


SERVICES_DATA: list[dict] = _load_services_data()
_PACKAGES_BY_ID: dict[str, dict] = {pkg["package_id"]: pkg for pkg in SERVICES_DATA}
_HYBRID_RETRIEVER: HybridNeuralRetriever = HybridNeuralRetriever(
    [_package_to_text(pkg) for pkg in SERVICES_DATA]
)


def _load_agency_faqs(path: Path = FAQ_PATH) -> list[dict]:
    """Load agency FAQ knowledge base, returning an empty list if missing."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


AGENCY_FAQS: list[dict] = _load_agency_faqs()
_FAQ_BM25: SparseBM25Scorer = SparseBM25Scorer(
    [
        f"{faq.get('topic', '')} {faq.get('question', '')} {faq.get('answer', '')}"
        for faq in AGENCY_FAQS
    ]
)


def search_agency_faq(query: str, top_k: int = 3) -> list[dict]:
    """Return top matching agency FAQ entries using lightweight BM25 scoring."""
    if not AGENCY_FAQS or not query or not query.strip():
        return []
    bounded_k = max(1, min(top_k, len(AGENCY_FAQS)))
    scores = _FAQ_BM25.score_all(query)
    ranked = sorted(
        ((score, idx) for idx, score in enumerate(scores) if score > 0.0),
        key=lambda pair: (-pair[0], pair[1]),
    )
    return [dict(AGENCY_FAQS[idx]) for _, idx in ranked[:bounded_k]]


def _has_slot_value(collected_slots: dict, slot_name: str) -> bool:
    """Check whether a discovery slot has a non-empty value."""
    value = collected_slots.get(slot_name)
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    return True


def _has_budget_slot(collected_slots: dict) -> bool:
    """Check whether budget info is present via budget_and_timeline or budget_inr."""
    return _has_slot_value(collected_slots, "budget_and_timeline") or _has_slot_value(
        collected_slots, "budget_inr"
    )


def get_next_question(collected_slots: dict) -> Optional[dict]:
    """Return the next unanswered discovery question, or None when ready to recommend."""
    slots = collected_slots or {}

    has_core_bundle = (
        _has_slot_value(slots, "platform")
        and _has_budget_slot(slots)
        and (_has_slot_value(slots, "business_type") or _has_slot_value(slots, "core_features"))
    )
    if has_core_bundle:
        timeline_requested = bool(slots.get("ask_timeline"))
        has_timeline = _has_slot_value(slots, "budget_and_timeline") or _has_slot_value(
            slots, "timeline_weeks"
        )
        if timeline_requested and not has_timeline:
            return next(
                (q for q in QUESTIONNAIRE_FLOW if q["slot"] == "budget_and_timeline"),
                None,
            )
        return None

    for question in QUESTIONNAIRE_FLOW:
        slot_name = question["slot"]
        if slot_name == "budget_and_timeline" and _has_budget_slot(slots):
            continue
        if not _has_slot_value(slots, slot_name):
            return question
    return None


def _resolve_platform_mode(platform: Optional[str]) -> Optional[str]:
    """Normalize user platform input into a canonical platform mode."""
    if not platform or not platform.strip():
        return None
    normalized = platform.strip().lower()
    if normalized in _PLATFORM_SYNONYMS:
        return _PLATFORM_SYNONYMS[normalized]
    tokens = set(_tokenize_words(normalized))
    if {"web", "website"} & tokens and {"app", "mobile", "android", "ios"} & tokens:
        return "web_and_app"
    if "pwa" in tokens:
        return "pwa"
    if "android" in tokens and "ios" in tokens:
        return "cross_platform"
    if "android" in tokens:
        return "android"
    if "ios" in tokens:
        return "ios"
    if {"app", "mobile"} & tokens:
        return "cross_platform"
    if {"web", "website"} & tokens:
        return "website"
    return normalized


def _score_platform(pkg_tags: set[str], platform_mode: Optional[str]) -> tuple[float, bool]:
    """Compute platform fit (0.0-1.0) and eligibility under strict platform rules."""
    if platform_mode is None:
        return 0.75, True

    if platform_mode == "web_and_app":
        if "web_and_app" in pkg_tags:
            return 1.0, True
        if "cross_platform" in pkg_tags or "website" in pkg_tags:
            return 0.55, True
        return 0.0, False

    if platform_mode in {"android", "ios", "cross_platform"}:
        if platform_mode == "cross_platform" and "cross_platform" in pkg_tags:
            return 1.0, True
        if platform_mode in {"android", "ios"} and (
            platform_mode in pkg_tags or "cross_platform" in pkg_tags
        ):
            return 1.0, True
        if "web_and_app" in pkg_tags:
            return 0.55, True
        return 0.0, False

    if platform_mode in {"website", "pwa"}:
        if "website" in pkg_tags or "pwa" in pkg_tags:
            return 1.0, True
        if "web_and_app" in pkg_tags:
            return 0.50, True
        return 0.0, False

    return (1.0, True) if platform_mode in pkg_tags else (0.0, False)


def _score_domain(pkg_biz: set[str], normalized_biz: Optional[str]) -> tuple[float, bool]:
    """Compute domain fit (0.0-1.0) and strict vertical isolation flag."""
    if normalized_biz is None:
        return 0.5, True

    pkg_specialized = pkg_biz & SPECIALIZED_VERTICALS
    if normalized_biz in _ISOLATED_GENERAL_TYPES and pkg_specialized:
        return 0.0, False
    if pkg_specialized and normalized_biz not in pkg_specialized:
        return 0.0, False

    if normalized_biz in pkg_biz:
        return 1.0, True

    if normalized_biz in _COMMERCE_SIBLINGS and (pkg_biz & _COMMERCE_SIBLINGS):
        return 0.85, True

    if pkg_biz & _GENERAL_BUSINESS_TYPES:
        return 0.45, True

    return 0.20, True


def _score_budget(starting_price: int, max_budget_inr: Optional[int]) -> tuple[float, bool, str]:
    """Compute budget fit (0.0-1.0), eligibility flag, and short budget note."""
    if max_budget_inr is None or max_budget_inr <= 0:
        return 0.75, True, f"starts at ₹{starting_price:,}"
    if starting_price <= max_budget_inr:
        return 1.0, True, f"within ₹{max_budget_inr:,} budget (₹{starting_price:,})"
    if starting_price <= _STRETCH_BUDGET_FACTOR * max_budget_inr:
        return 0.70, True, f"slight stretch over ₹{max_budget_inr:,} (₹{starting_price:,})"
    if starting_price <= _MAX_BUDGET_FACTOR * max_budget_inr:
        return 0.30, True, f"higher tier at ₹{starting_price:,}"
    return 0.0, False, f"above budget at ₹{starting_price:,}"


def retrieve_and_rank_packages(
    query: str = "",
    platform: Optional[str] = None,
    business_type: Optional[str] = None,
    max_budget_inr: Optional[int] = None,
    max_weeks: Optional[int] = None,
    top_k: int = 3,
) -> dict:
    """Retrieve and rank service packages using FastEmbed + BM25 RRF and business rules."""
    bounded_k = max(1, min(top_k, len(SERVICES_DATA)))
    platform_mode = _resolve_platform_mode(platform)
    normalized_biz = business_type.strip().lower() if business_type and business_type.strip() else None

    rag_signals_all = _HYBRID_RETRIEVER.score_all(query)
    has_query = bool(query.strip())

    strict_candidates: list[dict] = []
    general_fallback_candidates: list[dict] = []

    for idx, pkg in enumerate(SERVICES_DATA):
        pkg_platforms = {tag.lower() for tag in pkg.get("platform_tags", [])}
        platform_score, platform_ok = _score_platform(pkg_platforms, platform_mode)

        pkg_biz = {b.lower() for b in pkg.get("business_types", [])}
        biz_score, domain_ok = _score_domain(pkg_biz, normalized_biz)

        signals = rag_signals_all[idx]
        if has_query:
            hybrid_rag_score = (
                0.75 * signals["rrf_score"] + 0.25 * biz_score
                if normalized_biz is not None
                else signals["rrf_score"]
            )
        else:
            hybrid_rag_score = biz_score

        budget_score, budget_ok, budget_note = _score_budget(
            pkg["starting_price_inr"],
            max_budget_inr,
        )

        timeline_ok = max_weeks is None or pkg["min_weeks"] <= max_weeks
        timeline_score = 1.0 if timeline_ok else 0.4
        value_norm = pkg["value_score"] / 10.0
        timeline_value_score = 0.5 * timeline_score + 0.5 * value_norm

        combined = (
            RANKING_WEIGHTS["hybrid_rag_rrf"] * hybrid_rag_score
            + RANKING_WEIGHTS["platform_fit"] * platform_score
            + RANKING_WEIGHTS["budget_fit"] * budget_score
            + RANKING_WEIGHTS["timeline_and_value"] * timeline_value_score
        )
        match_score = max(0, min(_SCORE_SCALE, round(combined * _SCORE_SCALE)))

        reasons: list[str] = []
        if platform_mode is not None and platform_score == 1.0:
            reasons.append("exact platform match")
        if normalized_biz is not None and (
            normalized_biz in pkg_biz
            or (normalized_biz in _COMMERCE_SIBLINGS and (pkg_biz & _COMMERCE_SIBLINGS))
        ):
            reasons.append(f"built for {normalized_biz}")
        reasons.append(budget_note)
        if max_weeks is not None:
            reasons.append(
                f"{pkg['timeline_weeks']} delivery"
                if timeline_ok
                else f"takes {pkg['timeline_weeks']} (longer than {max_weeks}w target)"
            )

        candidate = dict(pkg)
        candidate["match_score"] = match_score
        candidate["fit_reason"] = "; ".join(reasons).capitalize()
        candidate["rag_signals"] = signals

        if platform_ok and domain_ok and budget_ok:
            strict_candidates.append(candidate)
        elif domain_ok and budget_ok:
            general_fallback_candidates.append(candidate)

    def _sort_key(item: dict) -> tuple[int, int, float, int]:
        return (
            item["match_score"],
            item["value_score"],
            item["rag_signals"]["rrf_score"],
            -item["starting_price_inr"],
        )

    strict_candidates.sort(key=_sort_key, reverse=True)
    general_fallback_candidates.sort(key=_sort_key, reverse=True)

    budget_stretch = False
    selected = strict_candidates[:bounded_k]
    if not selected:
        selected = general_fallback_candidates[:bounded_k]
    if not selected:
        budget_stretch = True
        platform_pool = [
            (idx, pkg)
            for idx, pkg in enumerate(SERVICES_DATA)
            if _score_platform(
                {tag.lower() for tag in pkg.get("platform_tags", [])},
                platform_mode,
            )[1]
        ]
        fallback_pool = platform_pool if platform_pool else list(enumerate(SERVICES_DATA))
        fallback_pool.sort(key=lambda pair: pair[1]["starting_price_inr"])
        for idx, pkg in fallback_pool[:2]:
            candidate = dict(pkg)
            candidate["match_score"] = max(25, min(60, round(rag_signals_all[idx]["rrf_score"] * 50) + 25))
            candidate["fit_reason"] = (
                f"Lowest starting option for your platform at ₹{pkg['starting_price_inr']:,} "
                f"(above ₹{max_budget_inr:,} target)"
                if max_budget_inr is not None
                else f"Lowest starting option at ₹{pkg['starting_price_inr']:,}"
            )
            candidate["rag_signals"] = rag_signals_all[idx]
            selected.append(candidate)

    return {
        "matches": selected,
        "total_evaluated": len(SERVICES_DATA),
        "ranking_weights": RANKING_WEIGHTS,
        "retrieval_engine": _HYBRID_RETRIEVER.engine_name,
        "budget_stretch": budget_stretch,
    }


def get_package_by_id(package_id: str) -> Optional[dict]:
    """Return a copy of a service package by exact package_id, or None if not found."""
    pkg = _PACKAGES_BY_ID.get(package_id.strip().lower())
    return dict(pkg) if pkg is not None else None


def list_all_packages(vertical: Optional[str] = None) -> list[dict]:
    """Return all service packages, optionally filtered by vertical."""
    if not vertical or not vertical.strip():
        return [dict(pkg) for pkg in SERVICES_DATA]
    target_vertical = vertical.strip().lower()
    return [
        dict(pkg)
        for pkg in SERVICES_DATA
        if pkg.get("vertical", "").lower() == target_vertical
    ]


if __name__ == "__main__":
    next_q = get_next_question({})
    assert next_q is not None and next_q["slot"] == "platform"
    assert (
        get_next_question(
            {"platform": "website", "business_type": "d2c", "budget_and_timeline": "Under ₹50k"}
        )
        is None
    )

    t_search0 = time.perf_counter()
    result = retrieve_and_rank_packages(
        query="d2c e-commerce website and mobile app with razorpay upi",
        platform="web_and_app",
        business_type="d2c",
        max_budget_inr=250000,
        top_k=3,
    )
    search_ms = (time.perf_counter() - t_search0) * 1000.0
    returned_ids = [m["package_id"] for m in result["matches"]]
    assert "combo_web_plus_app" in returned_ids
    assert "app_edtech_mobile" not in returned_ids

    print(
        f"Engine: {result['retrieval_engine']} | "
        f"Embedding load: {_HYBRID_RETRIEVER.embed_load_ms:.2f} ms | "
        f"Hybrid search: {search_ms:.2f} ms"
    )
    print(f"Loaded {result['total_evaluated']} packages | Top 3 matches:")
    for rank, match in enumerate(result["matches"], start=1):
        sig = match["rag_signals"]
        print(
            f"  {rank}. {match['package_id']} | score={match['match_score']} | "
            f"cos={sig['vector_cosine']} bm25={sig['bm25_score']} rrf={sig['rrf_score']} | "
            f"₹{match['starting_price_inr']:,}"
        )

    faq_hits = search_agency_faq("do I own the source code and what are Play Store fees", top_k=3)
    assert len(faq_hits) >= 2
    faq_ids = [f["faq_id"] for f in faq_hits]
    assert "source_code_ip_ownership" in faq_ids
    assert "app_store_developer_fees" in faq_ids
    print(f"Loaded {len(AGENCY_FAQS)} FAQs | FAQ hits: {faq_ids}")

    low_budget_res = retrieve_and_rank_packages(
        query="business website",
        platform="website",
        max_budget_inr=5000,
        top_k=3,
    )
    assert low_budget_res["budget_stretch"] is True
    assert len(low_budget_res["matches"]) == 2
    print(
        "Low-budget fallback (₹5,000): "
        f"budget_stretch={low_budget_res['budget_stretch']} | "
        f"matches={[m['package_id'] for m in low_budget_res['matches']]}"
    )
