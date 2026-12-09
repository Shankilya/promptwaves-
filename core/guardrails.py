"""Guardrails: banned-phrase filtering, advice reframing, and mandatory disclosures."""

from __future__ import annotations

import re

from config import BANNED_PHRASES, DISCLAIMER_BANNER
from models import Forecast

PHRASE_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bguaranteed\s+returns?\b", re.IGNORECASE), "potential historical returns"),
    (re.compile(r"\bassured\s+returns?\b", re.IGNORECASE), "estimated historical returns"),
    (re.compile(r"\bguaranteed\b", re.IGNORECASE), "historically observed"),
    (re.compile(r"\bsure[- ]shot\b", re.IGNORECASE), "higher-conviction"),
    (re.compile(r"\brisk[- ]free\b", re.IGNORECASE), "lower-volatility"),
    (re.compile(r"\bdefinitely\s+will\b", re.IGNORECASE), "may potentially"),
    (re.compile(r"\bmust\s+buy\b", re.IGNORECASE), "worth researching further"),
    (re.compile(r"\bbuy\s+now\b", re.IGNORECASE), "evaluate carefully"),
    (re.compile(r"\bmultibagger\b", re.IGNORECASE), "high-growth candidate"),
    (re.compile(r"\bcannot\s+lose\b", re.IGNORECASE), "carries market risk"),
    (re.compile(r"\b100%\s*safe\b", re.IGNORECASE), "subject to market risk"),
    (
        re.compile(r"\btarget\s+price\s*(?:of|:)?\s*₹?\s*[\d,]+(?:\.\d+)?\b", re.IGNORECASE),
        "relative 4-week probability outlook",
    ),
)

ADVICE_QUERY_RE = re.compile(
    r"\b(?:should\s+i\s+(?:buy|sell|invest|short)|can\s+i\s+buy|is\s+it\s+good\s+to\s+buy|tell\s+me\s+what\s+to\s+buy)\b",
    re.IGNORECASE,
)


def sanitize_text(text: str) -> tuple[str, list[str]]:
    """Replace banned advisory/promotional phrases with educational research wording."""
    if not text:
        return "", []
    cleaned = text
    rewritten: list[str] = []

    for pattern, replacement in PHRASE_REWRITES:
        if pattern.search(cleaned):
            rewritten.append(pattern.pattern)
            cleaned = pattern.sub(replacement, cleaned)

    # Catch any remaining configured banned phrase verbatim
    for phrase in BANNED_PHRASES:
        pat = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
        if pat.search(cleaned):
            rewritten.append(phrase)
            cleaned = pat.sub("non-guaranteed", cleaned)

    return cleaned, rewritten


def apply_guardrails_to_forecast(forecast: Forecast) -> Forecast:
    """Sanitize thesis, confidence note, and change-mind bullets in a Forecast."""
    thesis_clean, _ = sanitize_text(forecast.thesis)
    note_clean, _ = sanitize_text(forecast.confidence_note)
    mind_clean = [sanitize_text(item)[0] for item in forecast.what_would_change_my_mind]
    return forecast.model_copy(
        update={
            "thesis": thesis_clean,
            "confidence_note": note_clean,
            "what_would_change_my_mind": mind_clean,
        }
    )


def reframe_advice_query(question: str, ticker: str, forecast: Forecast | None = None) -> str:
    """Reframe a personal buy/sell advice question into educational research guidance."""
    if not ADVICE_QUERY_RE.search(question or ""):
        return ""

    prob_line = (
        f"Current research model assigns a {round(forecast.final_p * 100)}% probability of "
        f"outperforming NIFTY 50 over the next 4 weeks ({forecast.direction})."
        if forecast
        else "Run the analysis to view the calibrated 4-week probability vs NIFTY 50."
    )
    return (
        f"**Educational Reframing (Not Personal Advice):** Signal Desk cannot tell you whether to buy or sell "
        f"`{ticker}`. Instead, here is what the verified research shows: {prob_line} "
        f"Before making any decision on your own, consider your time horizon, risk tolerance, sector concentration, "
        f"and the cited risks in the Bear case and 'What could go wrong' section.\n\n"
        f"_{DISCLAIMER_BANNER}_"
    )
