import json
from pathlib import Path
from typing import Optional
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

DATA_PATH = Path(__file__).parent / "cards_data.json"


def load_cards() -> list[dict]:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_vectorstore(cards: list[dict]) -> FAISS:
    docs = []
    for card in cards:
        text = (
            f"Name: {card['name']} | Issuer: {card['issuer']} | Network: {card['network']} | "
            f"RuPay UPI: {card['rupay_upi']} | Joining Fee: Rs {card['joining_fee_inr']} | "
            f"Annual Fee: Rs {card['annual_fee_inr']} | Fee Waiver Spend: Rs {card['fee_waiver_spend_inr']} | "
            f"Categories: {', '.join(card['primary_categories'])} | "
            f"Benefits: {card['cashback_summary']} | "
            f"Monthly Cashback Cap: {card['monthly_cashback_cap_inr']} | "
            f"EMI Cashback Eligible: {card['emi_cashback_eligible']} | "
            f"Exclusions: {', '.join(card['key_exclusions'])}"
        )
        docs.append(Document(page_content=text, metadata={"id": card["id"], "name": card["name"]}))

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(docs, embeddings)


CARDS = load_cards()
VECTORSTORE = build_vectorstore(CARDS)


@tool
def filter_cards_by_questionnaire(
    max_fee_inr: Optional[int] = None,
    require_rupay_upi: Optional[bool] = None,
    preferred_category: Optional[str] = None,
    require_emi_cashback: Optional[bool] = None,
) -> str:
    """Filter credit cards using hard customer questionnaire rules like max fee, RuPay UPI support, shopping/spend category, and EMI cashback eligibility."""
    matched = []
    for card in CARDS:
        if max_fee_inr is not None and card["joining_fee_inr"] > max_fee_inr:
            continue
        if require_rupay_upi is True and not card["rupay_upi"]:
            continue
        if require_emi_cashback is True and not card["emi_cashback_eligible"]:
            continue
        if preferred_category:
            cat = preferred_category.strip().lower()
            categories = [c.lower() for c in card["primary_categories"]]
            summary = card["cashback_summary"].lower()
            if cat not in categories and cat not in summary:
                continue
        matched.append(
            {
                "id": card["id"],
                "name": card["name"],
                "issuer": card["issuer"],
                "joining_fee_inr": card["joining_fee_inr"],
                "annual_fee_inr": card["annual_fee_inr"],
                "rupay_upi": card["rupay_upi"],
                "cashback_summary": card["cashback_summary"],
                "apply_url": card["apply_url"],
            }
        )

    if not matched:
        return json.dumps({"matched_count": 0, "cards": []})
    return json.dumps({"matched_count": len(matched), "cards": matched}, ensure_ascii=False)


@tool
def search_card_repository(query: str, top_k: int = 4) -> str:
    """Semantic RAG search across all credit card details, exclusions, cashback caps, lounge perks, and merchant offers."""
    results = VECTORSTORE.similarity_search(query, k=top_k)
    payload = [{"id": doc.metadata["id"], "details": doc.page_content} for doc in results]
    return json.dumps(payload, ensure_ascii=False)


@tool
def get_card_apply_link(card_id: str) -> str:
    """Fetch the official redirect/apply link and fee summary for a specific credit card ID."""
    for card in CARDS:
        if card["id"] == card_id.strip().lower():
            return json.dumps(
                {
                    "id": card["id"],
                    "name": card["name"],
                    "joining_fee_inr": card["joining_fee_inr"],
                    "annual_fee_inr": card["annual_fee_inr"],
                    "apply_url": card["apply_url"],
                },
                ensure_ascii=False,
            )
    return json.dumps({"error": f"Card ID '{card_id}' not found."})