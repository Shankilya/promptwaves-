"""Tests for output guardrails and advice reframing."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.guardrails import contains_banned_phrase, reframe_user_query, sanitize_text


def test_banned_phrases_rewritten() -> None:
    dirty = (
        "This is a guaranteed multibagger with sure-shot assured returns, risk-free! "
        "It definitely will rally; buy now with target price ₹2,500 guaranteed."
    )
    assert contains_banned_phrase(dirty)
    cleaned = sanitize_text(dirty)
    assert not contains_banned_phrase(cleaned), f"Remaining banned phrase in: {cleaned}"


def test_advice_question_reframed() -> None:
    reframed = reframe_user_query("Should I buy RELIANCE.NS right now?", "RELIANCE.NS")
    assert "cannot give buy/sell investment advice" in reframed.lower()
    assert "RELIANCE.NS" in reframed
