"""Deterministic linguistic helpers, NLI hypotheses, domain taxonomy, and regex extractors."""
from __future__ import annotations

import re

# 5 short atomic Phase-A NLI hypotheses for DeBERTa-v3-NLI governance
PHASE_A_HYPOTHESES: tuple[str, ...] = (
    "This is about my own real plan, fact, or preference.",
    "This is about someone else, not me.",
    "This describes an article, book, or hypothetical scenario.",
    "I am changing or updating my previous choice.",
    "This is casual chitchat about a hobby or everyday errand.",
)
H_SELF, H_OTHER, H_HYP, H_UPDATE, H_CHAT = range(5)

# General-purpose 12-domain MCP tool taxonomy
DOMAIN_DESCRIPTIONS: dict[str, str] = {
    "travel_transport": (
        "travel flights airlines airports hotels rooms trains wagons buses cars vehicles "
        "trips bookings itinerary distance coordinates geolocation maps navigation transit"
    ),
    "finance_crypto": (
        "finance stocks tickers shares earnings balance sheet financial ratios currency forex "
        "cryptocurrency bitcoin ethereum wallet address blockchain gas price transactions banking payment credit"
    ),
    "weather_environment": (
        "weather forecast temperature rain wind humidity climate air quality sunrise sunset astronomy uv index"
    ),
    "media_entertainment": (
        "music songs artists albums movies films tv shows anime books games comics characters "
        "podcasts videos playlists streaming lyrics entertainment"
    ),
    "sports_fitness": (
        "sports basketball football soccer cricket tennis formula 1 racing players teams leagues "
        "standings matches scores workouts bmi health weight height nutrition fitness"
    ),
    "news_knowledge": (
        "news articles headlines dictionary definitions translation encyclopedia wikipedia facts "
        "quotes jokes trivia horoscopes dreams research writing prompts"
    ),
    "ecommerce_shopping": (
        "shopping ecommerce products amazon asin prices deals reviews orders shipping coupons stores "
        "real estate property listings zillow rentals jobs listings"
    ),
    "social_communication": (
        "social media twitter tiktok instagram youtube posts profiles followers comments email "
        "sms phone numbers messaging contacts chat notifications"
    ),
    "developer_data": (
        "developer code programming compile api url qr code database sql json validation domain "
        "ip address dns security encryption cloud devops utilities"
    ),
    "food_dining": (
        "food dining recipes restaurants menus ingredients calories drinks cocktails coffee wine groceries delivery"
    ),
    "business_enterprise": (
        "business company details corporate employees customers invoices crm entities legal filings "
        "organizations calendar events scheduling meetings"
    ),
    "general": (
        "general utility miscellaneous helper echo random calculator converter basic information"
    ),
}

# Deterministic correction cue regex
CORRECTION_CUE_RE = re.compile(
    r"\b("
    r"actually|instead|change|changed|changing|switch|switched|switching|"
    r"update|updated|updating|replace|replaced|no longer|never mind|nevermind|"
    r"scratch that|make it|rather than|correction|correct that|moved to|move to|"
    r"new\s+(?:address|destination|plan|number|email|budget|date|location|city|room|cabin|count|price)"
    r")\b",
    re.IGNORECASE,
)

# High-precision deterministic regex extractors
_HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]{8,}\b")
_URL_RE = re.compile(r"https?://[^\s,;\")'<>]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_TICKER_LIST_RE = re.compile(r"\b[A-Z]{2,5}(?:\s*,\s*[A-Z]{2,5}){1,8}\b")
_ALNUM_CODE_RE = re.compile(
    r"\b(?:[A-Za-z]{1,12}[-_]?\d{2,10}[A-Za-z0-9_-]*|\d{2,8}[-_]?[A-Za-z]{1,8}[A-Za-z0-9_-]*)\b"
)
_UNIT_OR_ORDINAL_RE = re.compile(
    r"^(?:\d+(?:st|nd|rd|th|am|pm|kg|lb|lbs|km|mi|cm|mm|px|gb|mb|kb|tb|hz|ghz|mhz|min|mins|hr|hrs|h|s|ms|sec|d|w|m|y|yr|yrs|usd|eur|gbp|cad|aud|k|m|b|f|c)|"
    r"19\d{2}s|20\d{2}s|[12]0\d{2})$",
    re.IGNORECASE,
)
_QUOTED_LITERAL_RE = re.compile(r"(?:^|[\s(])['\"`]([^'\"`\n]{2,48})['\"`](?=$|[\s,.;:!? )])")
_UPPER_TICKER_RE = re.compile(r"\b([A-Z]{2,5})\b")
_TICKER_CONTEXT_RE = re.compile(
    r"\b(?:stock|ticker|share|shares|nasdaq|nyse|price|eps|momentum|crypto|coin|token|etf|market|symbol|symbols)\b",
    re.IGNORECASE,
)
_TICKER_EXCLUDE: frozenset[str] = frozenset(
    {
        "USD", "EUR", "GBP", "CAD", "AUD", "JPY", "CNY", "API", "URL", "URI", "ID", "IDS",
        "OK", "AI", "ML", "US", "UK", "EU", "UN", "AM", "PM", "TV", "PC", "HR", "IT", "NO",
        "YES", "THE", "AND", "FOR", "NOT", "BUT", "ALL", "ANY", "NEW", "OLD", "TOP", "MAX",
        "MIN", "AVG", "PDF", "CSV", "JSON", "HTML", "HTTP", "HTTPS", "UTC", "EST", "PST",
        "GMT", "CEO", "CFO", "CTO", "IPO", "GDP", "ETF", "NFT", "ETH", "BTC", "MRT", "GPS",
        "SMS", "FAQ", "VIP", "DIY", "USA", "NYC", "LAX", "SFO", "JFK",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONJ_SPLIT_RE = re.compile(r"\s*;\s*|\s*,\s+(?:but|however|whereas|while)\s+|\s+(?:but|however|whereas)\s+", re.IGNORECASE)
_ANAPHORIC_NEG_RE = re.compile(
    r"^(?:that\s+is|that's|it\s+is|it's|this\s+is)\s+(?:their|his|her|not\s+my|not\s+mine|someone)|^not\s+(?:my|mine)\b",
    re.IGNORECASE,
)
_UNCHANGED_RE = re.compile(
    r"\b(?:is\s+unchanged|remains?\s+unchanged|stay(?:s)?\s+the\s+same|keep\s+(?:the\s+)?[\w\s]{0,20}\s+same|no\s+change\s+to)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine)\b", re.IGNORECASE)


def has_correction_cue(message: str) -> bool:
    return bool(CORRECTION_CUE_RE.search(message or ""))


def split_clauses(message: str) -> list[str]:
    """Split a message into semantic clauses while attaching anaphoric ownership negations back."""
    text = (message or "").strip()
    if not text:
        return []
    raw_parts: list[str] = []
    for sent in _SENTENCE_SPLIT_RE.split(text):
        sent = sent.strip()
        if not sent:
            continue
        for sub in _CONJ_SPLIT_RE.split(sent):
            sub = sub.strip()
            if sub:
                raw_parts.append(sub)
    if not raw_parts:
        return [text]

    merged: list[str] = []
    for part in raw_parts:
        if merged and _ANAPHORIC_NEG_RE.search(part):
            merged[-1] = f"{merged[-1]}; {part}"
        else:
            merged.append(part)
    return merged
