import logging
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from rag_tools import (
    filter_cards_by_questionnaire,
    get_card_apply_link,
    search_card_repository,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

load_dotenv()

SYSTEM_PROMPT = """You are a Credit Card Recommendation Agent for an Indian financial product platform.
Follow these rules strictly:
1. Always call `filter_cards_by_questionnaire` first when user preferences (fee limit, RuPay UPI, shopping category, EMI) are provided.
2. If `filter_cards_by_questionnaire` returns 0 cards, relax the category filter or call `search_card_repository` to find the closest matching cards and explain the trade-off clearly.
3. Always call `search_card_repository` to verify cashback caps, fee waiver spend thresholds against the user's monthly spend, exclusions, and perks.
4. Call `get_card_apply_link` for every recommended card so the user gets the exact redirect URL.
5. Never invent fees, cashback percentages, caps, or URLs not returned by the tools.
6. Format the response using clean plain-text bullet points (no Markdown tables or HTML tags): state the Top 1-2 matching cards, why each fits the user's spend and answers, key exclusions/caps, and the official Apply/Redirect URL."""


def build_credit_card_agent():
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("Missing GROQ_API_KEY in .env")

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
    )

    tools = [
        filter_cards_by_questionnaire,
        search_card_repository,
        get_card_apply_link,
    ]

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )


def run_cli():
    agent = build_credit_card_agent()

    print("=== Credit Card Recommendation Questionnaire ===")
    monthly_spend = input("Average monthly spend in INR (e.g., 15000, or press Enter): ").strip().replace(",", "")
    credit_limit = input("Expected credit limit / income tier (e.g., 50000, or press Enter): ").strip().replace(",", "")
    fee_input = input("Max joining fee in INR (0 for free, 500, or press Enter for any): ").strip().replace(",", "")
    rupay_input = input("Need RuPay UPI support? (yes/no/any): ").strip().lower()
    category_input = input("Primary spend category (amazon, flipkart, myntra, utilities, swiggy, movies, or Enter): ").strip()
    emi_input = input("Need cashback on EMI conversions? (yes/no): ").strip().lower()
    custom_query = input("Any specific question or spend details?: ").strip()

    profile_parts = []
    if monthly_spend.isdigit():
        profile_parts.append(f"average monthly spend INR {monthly_spend}")
    if credit_limit.isdigit():
        profile_parts.append(f"expected credit limit INR {credit_limit}")
    if fee_input.isdigit():
        profile_parts.append(f"max joining fee INR {fee_input}")
    if rupay_input == "yes":
        profile_parts.append("requires RuPay UPI")
    if category_input:
        profile_parts.append(f"preferred category: {category_input}")
    if emi_input == "yes":
        profile_parts.append("requires EMI cashback")

    profile_summary = ", ".join(profile_parts) if profile_parts else "no strict filters"
    user_message = (
        f"Customer Questionnaire Profile: {profile_summary}. "
        f"Customer Query: {custom_query or 'Recommend the best matching credit card with cashback details and apply link.'}"
    )

    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]})
    print("\n=== Agent Recommendation ===\n")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    run_cli()