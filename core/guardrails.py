"""Guardrails: mandatory disclaimers, banned phrase rewriting, and advice reframing."""

from __future__ import annotations

import re

DISCLAIMER_BANNER = (
    "Educational research tool — not investment advice. Not a SEBI-registered investment adviser. "
    "Paper trades only. Markets carry risk; past performance and probabilities do not guarantee outcomes."
)

SHORT_DISCLAIMER = (
    "Educational research only — not SEBI-registered investment advice. Paper trades only; outcomes are uncertain."
)

# Ordered longest/most-specific first so replacements stay grammatical
_BANNED_REWRITES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\btarget\s+price\s+(?:₹|rs\.?|inr)?\s*\d[\d,]*(?:\.\d+)?\s*(?:guaranteed|assured)?\b", re.IGNORECASE),
        "modeled relative probability vs NIFTY 50 (no price targets)",
    ),
    (
        re.compile(r"\b(?:assured|guaranteed)\s+returns?\b", re.IGNORECASE),
        "uncertain potential outcomes",
    ),
    (
        re.compile(r"\bsure[- ]shot\b", re.IGNORECASE),
        "probabilistic",
    ),
    (
        re.compile(r"\brisk[- ]free\b", re.IGNORECASE),
        "subject to market risk",
    ),
    (
        re.compile(r"\bdefinitely\s+will\b", re.IGNORECASE),
        "may",
    ),
    (
        re.compile(r"\bguaranteed\b", re.IGNORECASE),
        "uncertain",
    ),
    (
        re.compile(r"\b(?:must|should)\s+buy\b", re.IGNORECASE),
        "worth researching carefully",
    ),
    (
        re.compile(r"\bbuy\s+now\b", re.IGNORECASE),
        "evaluate the research carefully",
    ),
    (
        re.compile(r"\bmultibagger\b", re.IGNORECASE),
        "high-variance equity",
    ),
]

_ADVICE_QUESTION_RE = re.compile(
    r"\b(?:should\s+i\s+(?:buy|sell|invest|hold)|can\s+i\s+buy|tell\s+me\s+(?:whether\s+to|if\s+i\s+should)\s+(?:buy|sell))\b",
    re.IGNORECASE,
)


def sanitize_text(text: str) -> str:
    """Block or rewrite banned promotional / guaranteed-return phrases in LLM output."""
    out = text or ""
    for pat, replacement in _BANNED_REWRITES:
        out = pat.sub(replacement, out)
    return out


def contains_banned_phrase(text: str) -> bool:
    """Return True if any banned phrase appears in text."""
    return any(pat.search(text or "") for pat, _ in _BANNED_REWRITES)


def reframe_user_query(question: str, ticker: str) -> str:
    """Reframe 'should I buy X?' style prompts into non-advisory educational research framing."""
    if _ADVICE_QUESTION_RE.search(question or ""):
        return (
            f"I cannot give buy/sell investment advice. Here is what the verified educational research "
            f"shows for {ticker}, along with key risks and factors an investor should weigh independently."
        )
    return question
