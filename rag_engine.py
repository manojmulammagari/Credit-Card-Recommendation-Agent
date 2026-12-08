"""Zero-dependency BM25 + multi-criteria retrieval and discovery engine for MaroPaisa services."""

import json
import math
import re
import time
from pathlib import Path
from typing import Optional

DATA_PATH: Path = Path(__file__).resolve().parent / "services_data.json"

RANKING_WEIGHTS: dict[str, float] = {
    "platform_fit": 0.30,
    "domain_and_feature_fit": 0.30,
    "budget_fit": 0.25,
    "timeline_and_value": 0.15,
}

QUESTIONNAIRE_FLOW: list[dict] = [
    {
        "slot": "platform",
        "stage": 1,
        "question": "What are you looking to build first—a website, a mobile app (Android/iOS), or both?",
        "why_we_ask": "Determines frontend/mobile architecture and store deployment scope.",
        "quick_chips": [
            "Business Website",
            "Android + iOS App",
            "E-Commerce Store",
            "Website + Mobile App",
        ],
    },
    {
        "slot": "business_type",
        "stage": 2,
        "question": "What type of business or use case is this for?",
        "why_we_ask": "Matches domain-specific workflows like D2C checkout, bookings, SaaS, or B2B.",
        "quick_chips": [
            "D2C / E-Commerce",
            "Service / Clinic Booking",
            "Startup / SaaS MVP",
            "Corporate / B2B Brand",
        ],
    },
    {
        "slot": "core_features",
        "stage": 3,
        "question": "Which key features do you need on day one (e.g., Razorpay UPI payments, WhatsApp alerts, admin panel, GPS tracking)?",
        "why_we_ask": "Identifies required third-party integrations and backend complexity.",
        "quick_chips": [
            "Payments + Admin Panel",
            "Booking + WhatsApp Alerts",
            "Catalog + Lead Form",
            "Custom User Dashboard",
        ],
    },
    {
        "slot": "budget_inr",
        "stage": 4,
        "question": "What approximate budget range in ₹ have you set aside for this launch?",
        "why_we_ask": "Filters packages within realistic 2026 Indian development rates without hidden surprises.",
        "quick_chips": [
            "Under ₹40,000",
            "₹40,000 – ₹1,20,000",
            "₹1,20,000 – ₹3,00,000",
            "₹3,00,000+",
        ],
    },
    {
        "slot": "timeline_weeks",
        "stage": 5,
        "question": "When are you aiming to go live?",
        "why_we_ask": "Balances MVP speed (1–3 weeks) against full custom builds (6–16 weeks).",
        "quick_chips": [
            "Urgent (1–2 Weeks)",
            "Standard (3–6 Weeks)",
            "Full Build (8–12+ Weeks)",
            "Flexible",
        ],
    },
]

_PLATFORM_SYNONYMS: dict[str, set[str]] = {
    "web": {"website"},
    "website": {"website"},
    "business website": {"website"},
    "site": {"website"},
    "app": {"android", "ios", "cross_platform"},
    "mobile": {"android", "ios", "cross_platform"},
    "mobile app": {"android", "ios", "cross_platform"},
    "cross_platform": {"android", "ios", "cross_platform"},
    "cross-platform": {"android", "ios", "cross_platform"},
    "flutter": {"android", "ios", "cross_platform"},
    "react native": {"android", "ios", "cross_platform"},
    "android + ios": {"android", "ios", "cross_platform"},
    "android": {"android", "cross_platform"},
    "ios": {"ios", "cross_platform"},
    "pwa": {"pwa", "website"},
    "both": {"web_and_app", "cross_platform"},
    "combo": {"web_and_app", "cross_platform"},
    "web_and_app": {"web_and_app", "cross_platform"},
    "website + mobile app": {"web_and_app", "cross_platform"},
}

_STRETCH_BUDGET_FACTOR: float = 1.25
_MAX_BUDGET_FACTOR: float = 1.75
_SCORE_SCALE: int = 100


def _load_services_data(path: Path = DATA_PATH) -> list[dict]:
    """Load the service package catalog from JSON."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens for BM25 indexing and querying."""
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


class LightweightBM25:
    """Pure-Python Okapi BM25 scorer over the service package catalog."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        """Precompute document frequencies, term counts, and IDF values."""
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = [_tokenize(doc) for doc in documents]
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
        query_tokens = _tokenize(query)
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


SERVICES_DATA: list[dict] = _load_services_data()
_PACKAGES_BY_ID: dict[str, dict] = {pkg["package_id"]: pkg for pkg in SERVICES_DATA}
_BM25_INDEX: LightweightBM25 = LightweightBM25(
    [_package_to_text(pkg) for pkg in SERVICES_DATA]
)


def _has_slot_value(collected_slots: dict, slot_name: str) -> bool:
    """Check whether a discovery slot has a non-empty value."""
    value = collected_slots.get(slot_name)
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    return True


def get_next_question(collected_slots: dict) -> dict | None:
    """Return the next unanswered discovery question, or None when ready to recommend."""
    slots = collected_slots or {}

    has_core_bundle = (
        _has_slot_value(slots, "platform")
        and _has_slot_value(slots, "budget_inr")
        and (_has_slot_value(slots, "business_type") or _has_slot_value(slots, "core_features"))
    )
    if has_core_bundle:
        timeline_requested = bool(slots.get("ask_timeline"))
        if timeline_requested and not _has_slot_value(slots, "timeline_weeks"):
            return next(
                (q for q in QUESTIONNAIRE_FLOW if q["slot"] == "timeline_weeks"),
                None,
            )
        return None

    for question in QUESTIONNAIRE_FLOW:
        if not _has_slot_value(slots, question["slot"]):
            return question
    return None


def _resolve_platform_targets(platform: Optional[str]) -> Optional[set[str]]:
    """Map user platform input to canonical platform_tags."""
    if not platform or not platform.strip():
        return None
    normalized = platform.strip().lower()
    if normalized in _PLATFORM_SYNONYMS:
        return _PLATFORM_SYNONYMS[normalized]
    tokens = set(_tokenize(normalized))
    if {"web", "website"} & tokens and {"app", "mobile", "android", "ios"} & tokens:
        return {"web_and_app", "cross_platform"}
    if "pwa" in tokens:
        return {"pwa", "website"}
    if "android" in tokens and "ios" in tokens:
        return {"android", "ios", "cross_platform"}
    if "android" in tokens:
        return {"android", "cross_platform"}
    if "ios" in tokens:
        return {"ios", "cross_platform"}
    if {"app", "mobile"} & tokens:
        return {"android", "ios", "cross_platform"}
    if {"web", "website"} & tokens:
        return {"website"}
    return {normalized}


def _score_platform(pkg_tags: set[str], target_tags: Optional[set[str]]) -> tuple[float, bool]:
    """Compute platform fit (0.0-1.0) and whether the package is an exact/related match."""
    if target_tags is None:
        return 0.75, True
    if target_tags & pkg_tags:
        return 1.0, True
    if "web_and_app" in pkg_tags or "pwa" in pkg_tags:
        return 0.4, True
    if "website" in target_tags and "cross_platform" in pkg_tags:
        return 0.4, False
    return 0.0, False


def _score_budget(starting_price: int, max_budget_inr: Optional[int]) -> tuple[float, bool, str]:
    """Compute budget fit (0.0-1.0), eligibility flag, and short budget note."""
    if max_budget_inr is None or max_budget_inr <= 0:
        return 0.75, True, f"starts at ₹{starting_price:,}"
    if starting_price <= max_budget_inr:
        return 1.0, True, f"within ₹{max_budget_inr:,} budget (₹{starting_price:,})"
    if starting_price <= _STRETCH_BUDGET_FACTOR * max_budget_inr:
        return 0.65, True, f"slight stretch over ₹{max_budget_inr:,} (₹{starting_price:,})"
    if starting_price <= _MAX_BUDGET_FACTOR * max_budget_inr:
        return 0.25, True, f"higher tier at ₹{starting_price:,}"
    return 0.05, False, f"above budget at ₹{starting_price:,}"


def retrieve_and_rank_packages(
    query: str = "",
    platform: Optional[str] = None,
    business_type: Optional[str] = None,
    max_budget_inr: Optional[int] = None,
    max_weeks: Optional[int] = None,
    top_k: int = 3,
) -> dict:
    """Retrieve and rank service packages using hybrid BM25 + weighted business rules."""
    bounded_k = max(1, min(top_k, len(SERVICES_DATA)))
    target_platforms = _resolve_platform_targets(platform)
    normalized_biz = business_type.strip().lower() if business_type and business_type.strip() else None

    bm25_raw = _BM25_INDEX.score_all(query)
    max_bm25 = max(bm25_raw) if bm25_raw else 0.0

    strict_candidates: list[dict] = []
    fallback_candidates: list[dict] = []

    for idx, pkg in enumerate(SERVICES_DATA):
        pkg_platforms = {tag.lower() for tag in pkg.get("platform_tags", [])}
        platform_score, platform_ok = _score_platform(pkg_platforms, target_platforms)

        pkg_biz = {b.lower() for b in pkg.get("business_types", [])}
        if normalized_biz is None:
            biz_score = 0.5
        elif normalized_biz in pkg_biz:
            biz_score = 1.0
        else:
            biz_score = 0.2

        if query.strip():
            bm25_norm = (bm25_raw[idx] / max_bm25) if max_bm25 > 0.0 else 0.0
            domain_score = 0.55 * biz_score + 0.45 * bm25_norm
        else:
            domain_score = biz_score

        budget_score, budget_ok, budget_note = _score_budget(
            pkg["starting_price_inr"],
            max_budget_inr,
        )

        timeline_ok = max_weeks is None or pkg["min_weeks"] <= max_weeks
        timeline_score = 1.0 if timeline_ok else 0.4
        value_norm = pkg["value_score"] / 10.0
        timeline_value_score = 0.5 * timeline_score + 0.5 * value_norm

        combined = (
            RANKING_WEIGHTS["platform_fit"] * platform_score
            + RANKING_WEIGHTS["domain_and_feature_fit"] * domain_score
            + RANKING_WEIGHTS["budget_fit"] * budget_score
            + RANKING_WEIGHTS["timeline_and_value"] * timeline_value_score
        )
        match_score = max(0, min(_SCORE_SCALE, round(combined * _SCORE_SCALE)))

        reasons: list[str] = []
        if target_platforms is not None and platform_score == 1.0:
            reasons.append("exact platform match")
        if normalized_biz is not None and normalized_biz in pkg_biz:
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

        if platform_ok and budget_ok:
            strict_candidates.append(candidate)
        else:
            fallback_candidates.append(candidate)

    sort_key = lambda item: (
        item["match_score"],
        item["value_score"],
        -item["starting_price_inr"],
    )
    strict_candidates.sort(key=sort_key, reverse=True)
    fallback_candidates.sort(key=sort_key, reverse=True)

    selected = strict_candidates[:bounded_k]
    if len(selected) < bounded_k:
        selected.extend(fallback_candidates[: bounded_k - len(selected)])

    return {
        "matches": selected,
        "total_evaluated": len(SERVICES_DATA),
        "applied_filters": {
            "platform": platform,
            "business_type": business_type,
            "max_budget_inr": max_budget_inr,
            "max_weeks": max_weeks,
        },
        "ranking_weights": RANKING_WEIGHTS,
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
    t0 = time.perf_counter()
    next_q = get_next_question({})
    assert next_q is not None and next_q["slot"] == "platform"
    assert get_next_question({"platform": "website", "business_type": "d2c", "budget_inr": 50000}) is None

    result = retrieve_and_rank_packages(
        query="d2c shopping mobile app razorpay upi",
        platform="cross_platform",
        business_type="d2c",
        max_budget_inr=250000,
        top_k=3,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Loaded {result['total_evaluated']} packages | Discovery + retrieval latency: {elapsed_ms:.3f} ms")
    print(f"First question slot: {next_q['slot']} -> {next_q['question']}")
    print("Top 3 matches:")
    for rank, match in enumerate(result["matches"], start=1):
        print(
            f"  {rank}. {match['package_id']} | score={match['match_score']} | "
            f"₹{match['starting_price_inr']:,} | {match['fit_reason']}"
        )
