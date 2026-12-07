"""RAG and deterministic filtering tools for the Indian Credit Card Concierge Agent."""

import json
import os
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import tool

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

DATA_PATH: Path = Path(__file__).resolve().parent / "cards_data.json"
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
MAX_FILTER_RESULTS: int = 5
DEFAULT_SEARCH_TOP_K: int = 5


def _load_cards_data(path: Path = DATA_PATH) -> list[dict]:
    """Load the structured credit card catalog from JSON."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _format_card_document(card: dict) -> str:
    """Serialize all schema fields of a credit card into a rich searchable text document."""
    categories = ", ".join(card["primary_categories"])
    exclusions = ", ".join(card["exclusions"])
    cap_display = (
        f"INR {card['monthly_cashback_cap_inr']}"
        if card["monthly_cashback_cap_inr"] is not None
        else "Uncapped"
    )
    return (
        f"card_id: {card['card_id']} | "
        f"name: {card['name']} | "
        f"bank: {card['bank']} | "
        f"network: {card['network']} | "
        f"rupay_upi: {card['rupay_upi']} | "
        f"joining_fee_inr: {card['joining_fee_inr']} | "
        f"annual_fee_inr: {card['annual_fee_inr']} | "
        f"fee_waiver_spend_inr: {card['fee_waiver_spend_inr']} | "
        f"min_monthly_income_inr: {card['min_monthly_income_inr']} | "
        f"reward_type: {card['reward_type']} | "
        f"primary_categories: {categories} | "
        f"headline_benefit: {card['headline_benefit']} | "
        f"reward_details: {card['reward_details']} | "
        f"monthly_cashback_cap_inr: {cap_display} | "
        f"exclusions: {exclusions} | "
        f"emi_cashback_eligible: {card['emi_cashback_eligible']} | "
        f"user_value_score: {card['user_value_score']} | "
        f"apply_url: {card['apply_url']}"
    )


def _build_vector_store(cards: list[dict]) -> FAISS:
    """Build and cache the in-memory FAISS vector index over all credit card records."""
    documents = [
        Document(
            page_content=_format_card_document(card),
            metadata={"card_id": card["card_id"]},
        )
        for card in cards
    ]
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )
    return FAISS.from_documents(documents, embeddings)


CARDS_DATA: list[dict] = _load_cards_data()
_CARDS_BY_ID: dict[str, dict] = {card["card_id"]: card for card in CARDS_DATA}
_VECTOR_STORE: FAISS = _build_vector_store(CARDS_DATA)


@tool
def filter_cards_by_criteria(
    max_annual_fee_inr: Optional[int] = None,
    require_rupay_upi: Optional[bool] = None,
    preferred_category: Optional[str] = None,
    user_monthly_income_inr: Optional[int] = None,
    preferred_reward_type: Optional[str] = None,
    require_emi_cashback: Optional[bool] = None,
) -> str:
    """Deterministically filter Indian credit cards by strict customer questionnaire criteria.

    Args:
        max_annual_fee_inr: Maximum acceptable annual renewal fee in INR (e.g., 0 for lifetime free).
        require_rupay_upi: Set to True if the customer requires RuPay UPI credit card support.
        preferred_category: Lowercase spend category tag (e.g., 'upi', 'amazon', 'flipkart',
            'myntra', 'swiggy', 'zomato', 'dining', 'movies', 'utilities', 'travel', 'fuel',
            'online_shopping', 'offline').
        user_monthly_income_inr: Customer monthly income in INR; keeps cards whose
            min_monthly_income_inr is less than or equal to this value.
        preferred_reward_type: Desired reward format ('Cashback', 'NeuCoins', 'Reward Points',
            or 'Instant Discount').
        require_emi_cashback: Set to True if the customer specifically requires EMI reward eligibility.

    Returns:
        JSON string containing match_count, up to top 5 matched cards sorted by user_value_score
        descending, and a fallback guidance message if no cards match.
    """
    normalized_category = preferred_category.strip().lower() if preferred_category else None
    normalized_reward = preferred_reward_type.strip().lower() if preferred_reward_type else None

    matched: list[dict] = []
    for card in CARDS_DATA:
        if max_annual_fee_inr is not None and card["annual_fee_inr"] > max_annual_fee_inr:
            continue
        if require_rupay_upi is True and card["rupay_upi"] is not True:
            continue
        if (
            user_monthly_income_inr is not None
            and card["min_monthly_income_inr"] > user_monthly_income_inr
        ):
            continue
        if normalized_category is not None:
            card_categories = {cat.lower() for cat in card["primary_categories"]}
            if normalized_category not in card_categories:
                continue
        if normalized_reward is not None and card["reward_type"].lower() != normalized_reward:
            continue
        if require_emi_cashback is True and card["emi_cashback_eligible"] is not True:
            continue

        matched.append(
            {
                "card_id": card["card_id"],
                "name": card["name"],
                "bank": card["bank"],
                "network": card["network"],
                "rupay_upi": card["rupay_upi"],
                "joining_fee_inr": card["joining_fee_inr"],
                "annual_fee_inr": card["annual_fee_inr"],
                "fee_waiver_spend_inr": card["fee_waiver_spend_inr"],
                "min_monthly_income_inr": card["min_monthly_income_inr"],
                "reward_type": card["reward_type"],
                "primary_categories": card["primary_categories"],
                "headline_benefit": card["headline_benefit"],
                "monthly_cashback_cap_inr": card["monthly_cashback_cap_inr"],
                "emi_cashback_eligible": card["emi_cashback_eligible"],
                "user_value_score": card["user_value_score"],
                "apply_url": card["apply_url"],
            }
        )

    matched.sort(key=lambda item: item["user_value_score"], reverse=True)

    if not matched:
        return json.dumps(
            {
                "match_count": 0,
                "cards": [],
                "message": (
                    "No cards matched all strict filter criteria. "
                    "Use `search_card_knowledge` to run a semantic search for the closest "
                    "matching cards and explain the trade-offs clearly."
                ),
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "match_count": len(matched),
            "cards": matched[:MAX_FILTER_RESULTS],
        },
        ensure_ascii=False,
    )


@tool
def search_card_knowledge(query: str, top_k: int = DEFAULT_SEARCH_TOP_K) -> str:
    """Run semantic RAG similarity search across all credit card details, perks, caps, and exclusions.

    Use this tool to verify reward breakdowns, fee waiver spend thresholds, monthly cashback caps,
    exclusions, or to find the closest alternative cards when strict filters return zero matches.

    Args:
        query: Natural-language search query describing spending habits, perks, exclusions, or card names.
        top_k: Number of top matching cards to return (defaults to 5).

    Returns:
        JSON string containing the top matching cards with full reward_details, caps, fee waivers,
        exclusions, user_value_score, apply_url, and similarity_score.
    """
    bounded_k = max(1, min(top_k, len(CARDS_DATA)))
    results = _VECTOR_STORE.similarity_search_with_score(query, k=bounded_k)

    matches: list[dict] = []
    for doc, score in results:
        card_id = doc.metadata.get("card_id", "")
        card = _CARDS_BY_ID.get(card_id)
        if card is None:
            continue
        matches.append(
            {
                "card_id": card["card_id"],
                "name": card["name"],
                "bank": card["bank"],
                "network": card["network"],
                "rupay_upi": card["rupay_upi"],
                "joining_fee_inr": card["joining_fee_inr"],
                "annual_fee_inr": card["annual_fee_inr"],
                "fee_waiver_spend_inr": card["fee_waiver_spend_inr"],
                "min_monthly_income_inr": card["min_monthly_income_inr"],
                "reward_type": card["reward_type"],
                "primary_categories": card["primary_categories"],
                "headline_benefit": card["headline_benefit"],
                "reward_details": card["reward_details"],
                "monthly_cashback_cap_inr": card["monthly_cashback_cap_inr"],
                "exclusions": card["exclusions"],
                "emi_cashback_eligible": card["emi_cashback_eligible"],
                "user_value_score": card["user_value_score"],
                "apply_url": card["apply_url"],
                "similarity_score": round(float(score), 4),
            }
        )

    return json.dumps({"result_count": len(matches), "cards": matches}, ensure_ascii=False)


@tool
def get_card_details_and_link(card_ids: List[str]) -> str:
    """Fetch complete verified card specifications and official application URLs for exact card IDs.

    Args:
        card_ids: List of exact snake_case card_id strings (e.g., ['sbi_cashback', 'icici_amazon_pay']).

    Returns:
        JSON string with complete verified card objects for matched IDs, plus any unrecognized IDs
        and the list of valid card_ids when any lookup fails.
    """
    found_cards: list[dict] = []
    not_found: list[str] = []
    seen_ids: set[str] = set()

    for raw_id in card_ids:
        normalized_id = raw_id.strip().lower()
        if normalized_id in seen_ids:
            continue
        seen_ids.add(normalized_id)

        card = _CARDS_BY_ID.get(normalized_id)
        if card is not None:
            found_cards.append(card)
        else:
            not_found.append(raw_id)

    payload: dict = {
        "found_count": len(found_cards),
        "cards": found_cards,
    }
    if not_found:
        payload["not_found"] = not_found
        payload["valid_card_ids"] = [card["card_id"] for card in CARDS_DATA]

    return json.dumps(payload, ensure_ascii=False)


if __name__ == "__main__":
    print(f"Loaded {len(CARDS_DATA)} cards and initialized FAISS index.")

    filter_res = json.loads(
        filter_cards_by_criteria.invoke(
            {
                "max_annual_fee_inr": 500,
                "require_rupay_upi": True,
                "user_monthly_income_inr": 30000,
            }
        )
    )
    assert filter_res["match_count"] > 0, "Expected RuPay UPI matches under Rs 500 fee"
    print(f"[OK] filter_cards_by_criteria -> {filter_res['match_count']} matches")

    zero_res = json.loads(
        filter_cards_by_criteria.invoke(
            {
                "max_annual_fee_inr": 0,
                "require_emi_cashback": True,
            }
        )
    )
    assert zero_res["match_count"] == 0 and "message" in zero_res
    print("[OK] filter_cards_by_criteria zero-match fallback message verified")

    search_res = json.loads(
        search_card_knowledge.invoke(
            {"query": "5% cashback on online shopping Amazon Flipkart Swiggy", "top_k": 3}
        )
    )
    assert search_res["result_count"] == 3
    print(
        "[OK] search_card_knowledge -> top hit:",
        search_res["cards"][0]["card_id"],
    )

    details_res = json.loads(
        get_card_details_and_link.invoke(
            {"card_ids": ["sbi_cashback", "yes_bank_kiwi_rupay", "unknown_card"]}
        )
    )
    assert details_res["found_count"] == 2
    assert details_res["not_found"] == ["unknown_card"]
    assert len(details_res["valid_card_ids"]) == len(CARDS_DATA)
    print(f"[OK] get_card_details_and_link -> found {details_res['found_count']}, handled invalid ID")
