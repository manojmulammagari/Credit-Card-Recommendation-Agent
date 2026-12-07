"""CardAdvisor — Editorial fintech Streamlit interface for Credit Card Concierge."""

import base64
import html
import json
import os
import re
import urllib.error
import urllib.request
from typing import Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
import streamlit as st

load_dotenv()

st.set_page_config(
    page_title="CardAdvisor • Smart Card Concierge",
    page_icon="💳",
    layout="centered",
    initial_sidebar_state="collapsed",
)

API_TIMEOUT_SECONDS: int = 15

WELCOME_MESSAGE: str = (
    "Hi! Tell me a few quick details so I can match you with the right credit card:\n\n"
    "1. **Your Age** `[e.g., 24]` *(to check bank eligibility)*\n"
    "2. **Monthly Spend & Top Categories** `[e.g., ₹20,000 — UPI, Swiggy, Amazon]`\n"
    "3. **Reward Goal & Annual Fee Limit** `[e.g., Cashback / Points, ₹0 Free or under ₹500]`\n"
    "4. **Need RuPay for UPI?** `[Yes / No]`\n\n"
    "Reply naturally below or tap a quick profile:"
)

QUICK_PROFILES: tuple[str, ...] = (
    "[Age 23 • ₹15k spend • RuPay UPI • Free]",
    "[Age 28 • ₹40k spend • 5% Online Cashback]",
    "[Age 32 • ₹75k spend • Travel & Lounge]",
)

GREETING_WORDS: frozenset[str] = frozenset({"hi", "hii", "hello", "hey", "helo"})


def _svg_data_uri(svg_markup: str) -> str:
    """Encode inline SVG markup into a browser-safe base64 data URI."""
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


ASSISTANT_AVATAR: str = _svg_data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36">'
    '<rect x="0.5" y="0.5" width="35" height="35" rx="8" fill="#1F2937" stroke="#30363D"/>'
    '<text x="18" y="22.5" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif" '
    'font-size="13.5" font-weight="700" letter-spacing="0.5" fill="#F0F6FC">CA</text>'
    '</svg>'
)

USER_AVATAR: str = _svg_data_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36">'
    '<circle cx="18" cy="18" r="17.5" fill="#21262D" stroke="#30363D"/>'
    '<circle cx="18" cy="13.5" r="4.5" fill="#8B949E"/>'
    '<path d="M10 27.5c0-4.2 3.6-7 8-7s8 2.8 8 7" fill="#8B949E"/>'
    '</svg>'
)

FINTECH_CSS: str = """<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg-page: #0D1117;
  --bg-surface: #161B22;
  --border-hairline: #30363D;
  --text-primary: #F0F6FC;
  --text-secondary: #8B949E;
  --accent-emerald: #10B981;
}

html, body, .stApp {
  background-color: var(--bg-page) !important;
  color: var(--text-primary) !important;
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

#MainMenu, footer, header[data-testid="stHeader"] {
  visibility: hidden !important;
  height: 0 !important;
}

.block-container {
  max-width: 740px !important;
  padding-top: 1.25rem !important;
  padding-bottom: 2.5rem !important;
}

/* Compact Top Bar */
.topbar-left {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding-top: 0.25rem;
}

.wordmark {
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text-primary);
}

.online-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  font-weight: 500;
  color: var(--accent-emerald);
  background: rgba(16, 185, 129, 0.1);
  border: 1px solid rgba(16, 185, 129, 0.3);
  padding: 0.14rem 0.5rem;
  border-radius: 999px;
}

.topbar-divider {
  border: none;
  border-top: 1px solid var(--border-hairline);
  margin: 0.75rem 0 1.1rem 0;
}

/* Message Surfaces & Strict Box Containment */
[data-testid="stChatMessage"],
[data-testid="stChatMessageContent"] {
  max-width: 100% !important;
  overflow-x: hidden !important;
  overflow-wrap: anywhere !important;
  word-break: break-word !important;
}

div[data-testid="stChatMessage"] {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 12px !important;
  padding: 0.85rem 1rem !important;
  margin-bottom: 0.75rem !important;
  box-sizing: border-box !important;
}

[data-testid="stChatMessageContent"] table {
  display: block;
  max-width: 100%;
  overflow-x: auto;
  font-size: 0.85rem;
}

div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li {
  color: var(--text-primary) !important;
  font-size: 0.94rem !important;
  line-height: 1.55 !important;
}

div[data-testid="stChatMessage"] code {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.8rem !important;
  color: #A5D6FF !important;
  background-color: #0D1117 !important;
  border: 1px solid var(--border-hairline) !important;
  padding: 0.12rem 0.4rem !important;
  border-radius: 6px !important;
}

/* Buttons: New Chat ghost + quick profile bracket pills */
.stButton > button {
  background-color: var(--bg-surface) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 8px !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.74rem !important;
  font-weight: 500 !important;
  padding: 0.42rem 0.65rem !important;
  transition: border-color 0.15s ease, background-color 0.15s ease !important;
}

.stButton > button:hover {
  border-color: var(--accent-emerald) !important;
  background-color: #1F2937 !important;
}

/* Bounded Card Strip Rows */
.card-strip {
  display: flex;
  flex-direction: column;
  max-width: 100%;
  margin-top: 0.5rem;
}

.rec-card-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  background: #0D1117;
  border: 1px solid #30363D;
  border-radius: 10px;
  padding: 10px 14px;
  margin-top: 8px;
  max-width: 100%;
  box-sizing: border-box;
}

.rec-card-body {
  min-width: 0;
  flex: 1 1 auto;
}

.rec-card-top {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.45rem;
}

.rec-card-name {
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--text-primary);
  line-height: 1.3;
}

.fee-badge {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  font-weight: 500;
  color: var(--text-primary);
  background-color: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  padding: 0.12rem 0.45rem;
  border-radius: 6px;
  white-space: nowrap;
}

.rec-card-meta {
  font-size: 0.76rem;
  color: var(--text-secondary);
  margin-top: 0.15rem;
}

.rec-card-benefit {
  font-size: 0.8rem;
  color: var(--text-secondary);
  line-height: 1.4;
  margin: 0.28rem 0 0 0;
}

.apply-btn {
  flex-shrink: 0;
  background: #10B981;
  color: #052E16 !important;
  font-weight: 600;
  font-size: 0.8rem;
  padding: 6px 12px;
  border-radius: 6px;
  text-decoration: none !important;
  white-space: nowrap;
}

.apply-btn:hover {
  background: #34D399;
}

div[data-testid="stChatInput"] textarea {
  background-color: var(--bg-surface) !important;
  color: var(--text-primary) !important;
}
</style>"""


@st.cache_resource(show_spinner="Initializing card advisor...")
def load_agent_runner():
    """Load and cache the concierge runner once at startup so FAISS stays warm."""
    from agent import run_concierge_turn

    return run_concierge_turn


def get_agent_reply(user_message: str, chat_history: list[dict]) -> dict:
    """Return instant greeting on salutation, or route query via API_URL / cached local runner."""
    clean_msg = user_message.strip()
    if clean_msg.lower().rstrip("!.?,") in GREETING_WORDS:
        return {
            "reply": WELCOME_MESSAGE,
            "recommended_cards": [],
            "updated_history": [
                *chat_history,
                {"role": "user", "content": clean_msg},
                {"role": "assistant", "content": WELCOME_MESSAGE},
            ],
        }

    try:
        api_url = os.getenv("API_URL", "").strip().rstrip("/")
        if api_url:
            payload = json.dumps(
                {
                    "message": clean_msg,
                    "chat_history": chat_history,
                }
            ).encode("utf-8")
            request = urllib.request.Request(
                url=f"{api_url}/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=API_TIMEOUT_SECONDS) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    if isinstance(data, dict):
                        return data
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                OSError,
                json.JSONDecodeError,
            ):
                pass

        runner = load_agent_runner()
        return runner(user_message=clean_msg, chat_history=chat_history)
    except Exception as exc:
        return {
            "reply": f"Unable to process that request right now ({exc}). Please try again.",
            "recommended_cards": [],
            "updated_history": chat_history,
        }


def clean_reply_text(text: str, has_cards: bool = False) -> str:
    """Strip Markdown URLs, bare URLs, and orphaned Action/Apply bullets from reply text."""
    def _replace_md_link(match: re.Match) -> str:
        label = match.group(1).strip()
        if has_cards or label.lower().startswith("apply"):
            return ""
        return label

    cleaned = re.sub(r"\[([^\]]+)\]\(https?://[^\)]+\)", _replace_md_link, text)
    cleaned = re.sub(r"https?://[^\s\)\]\>\|]+", "", cleaned)
    cleaned = re.sub(
        r"(?im)^[ \t]*(?:[-*•]\s*)?\*{0,2}(?:action|apply(?:\s*now)?|apply\s*link|link)\*{0,2}\s*:\*{0,2}[ \t]*$",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _safe_url(raw_url: object) -> str:
    """Allow only HTTP(S) apply URLs and escape for HTML attributes."""
    url_str = str(raw_url or "").strip()
    if url_str.startswith(("https://", "http://")):
        return html.escape(url_str, quote=True)
    return "#"


def _render_card_strip(cards: list[dict]) -> None:
    """Render compact bounded .rec-card-item rows with Apply buttons."""
    if not cards:
        return

    rows: list[str] = []
    for card in cards:
        name = html.escape(str(card.get("name", "Credit Card")))
        bank = html.escape(str(card.get("bank", "Bank")))
        network = html.escape(str(card.get("network", "Card")))
        benefit = html.escape(str(card.get("headline_benefit", "")))
        apply_url = _safe_url(card.get("apply_url"))

        raw_fee = card.get("annual_fee_inr")
        if raw_fee == 0:
            fee_label = "₹0 Free"
        elif isinstance(raw_fee, int):
            fee_label = f"₹{raw_fee:,}/yr"
        else:
            fee_label = "Fee N/A"
        fee_escaped = html.escape(fee_label)

        rows.append(
            f'<div class="rec-card-item">'
            f'<div class="rec-card-body">'
            f'<div class="rec-card-top">'
            f'<span class="rec-card-name">{name}</span>'
            f'<span class="fee-badge">{fee_escaped}</span>'
            f'</div>'
            f'<div class="rec-card-meta">{bank} • {network}</div>'
            f'<p class="rec-card-benefit">{benefit}</p>'
            f'</div>'
            f'<a class="apply-btn" href="{apply_url}" target="_blank" rel="noopener noreferrer">Apply ↗</a>'
            f'</div>'
        )

    st.markdown(f'<div class="card-strip">{"".join(rows)}</div>', unsafe_allow_html=True)


def _queue_quick_profile(profile_text: str) -> None:
    """Store clicked quick-profile text for immediate submission."""
    st.session_state.pending_prompt = profile_text


def _init_session_state() -> None:
    """Initialize opening welcome message and conversation history."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": WELCOME_MESSAGE,
                "recommended_cards": [],
            }
        ]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def main() -> None:
    """Render the CardAdvisor chat interface."""
    st.markdown(FINTECH_CSS, unsafe_allow_html=True)
    _init_session_state()
    if not os.getenv("API_URL", "").strip():
        load_agent_runner()

    left_col, right_col = st.columns([5, 1.3])
    with left_col:
        st.markdown(
            '<div class="topbar-left">'
            '<span class="wordmark">CardAdvisor</span>'
            '<span class="online-pill">● Online</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    with right_col:
        if st.button("New Chat", use_container_width=True):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": WELCOME_MESSAGE,
                    "recommended_cards": [],
                }
            ]
            st.session_state.chat_history = []
            st.session_state.pop("pending_prompt", None)
            st.rerun()

    st.markdown('<hr class="topbar-divider">', unsafe_allow_html=True)

    for msg in st.session_state.messages:
        avatar = ASSISTANT_AVATAR if msg["role"] == "assistant" else USER_AVATAR
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant":
                cards = msg.get("recommended_cards") or []
                st.markdown(clean_reply_text(msg["content"], has_cards=bool(cards)))
                _render_card_strip(cards)
            else:
                st.markdown(msg["content"])

    pending_prompt: Optional[str] = st.session_state.pop("pending_prompt", None)

    if len(st.session_state.messages) == 1 and not pending_prompt:
        pill_cols = st.columns(3)
        for idx, profile_label in enumerate(QUICK_PROFILES):
            pill_cols[idx].button(
                profile_label,
                key=f"quick_profile_{idx}",
                use_container_width=True,
                on_click=_queue_quick_profile,
                args=(profile_label,),
            )

    typed_prompt = st.chat_input("Reply with your age, spend, or ask any card question...")
    active_prompt = typed_prompt or pending_prompt

    if active_prompt and active_prompt.strip():
        clean_prompt = active_prompt.strip()
        st.session_state.messages.append(
            {
                "role": "user",
                "content": clean_prompt,
                "recommended_cards": [],
            }
        )
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(clean_prompt)

        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            with st.spinner("Checking best cards..."):
                result = get_agent_reply(clean_prompt, st.session_state.chat_history)
            raw_reply = str(result.get("reply", "")).strip()
            recommended_cards = result.get("recommended_cards") or []
            reply_text = clean_reply_text(raw_reply, has_cards=bool(recommended_cards))
            if not reply_text:
                reply_text = "I couldn't generate a response—please try again."
            st.markdown(reply_text)
            _render_card_strip(recommended_cards)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": reply_text,
                "recommended_cards": recommended_cards,
            }
        )
        updated_history = result.get("updated_history")
        if isinstance(updated_history, list):
            st.session_state.chat_history = updated_history
        else:
            st.session_state.chat_history = [
                *st.session_state.chat_history,
                {"role": "user", "content": clean_prompt},
                {"role": "assistant", "content": reply_text},
            ]


if __name__ == "__main__":
    main()
