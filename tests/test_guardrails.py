"""Unit tests for Signal Desk guardrails and advice reframing."""

from __future__ import annotations

from datetime import datetime

from config import BANNED_PHRASES, IST
from core.guardrails import apply_guardrails_to_forecast, reframe_advice_query, sanitize_text
from models import Forecast


def test_banned_phrases_are_rewritten() -> None:
    raw = (
        "This stock is a guaranteed multibagger with assured returns and risk-free upside! "
        "It definitely will double, so buy now! Target price ₹2,500."
    )
    cleaned, hits = sanitize_text(raw)
    assert len(hits) >= 4
    low = cleaned.lower()
    for phrase in BANNED_PHRASES:
        assert phrase not in low, f"Banned phrase '{phrase}' survived sanitization: {cleaned}"
    assert "target price" not in low


def test_apply_guardrails_to_forecast() -> None:
    fc = Forecast(
        ticker="RELIANCE.NS",
        prior_p=0.5,
        adjustment_pp=5.0,
        final_p=0.55,
        direction="outperform",
        thesis="Must buy this sure-shot stock with guaranteed returns.",
        what_would_change_my_mind=["Risk-free assumption fails."],
        confidence_note="Definitely will beat index.",
        created_at=datetime.now(IST),
        price_at_forecast=1324.9,
        benchmark_at_forecast=25963.35,
    )
    safe = apply_guardrails_to_forecast(fc)
    assert "must buy" not in safe.thesis.lower()
    assert "guaranteed" not in safe.thesis.lower()
    assert "sure-shot" not in safe.thesis.lower()
    assert "risk-free" not in safe.what_would_change_my_mind[0].lower()
    assert "definitely will" not in safe.confidence_note.lower()


def test_advice_query_reframed() -> None:
    reply = reframe_advice_query("Should I buy RELIANCE.NS right now?", "RELIANCE.NS")
    assert "Not Personal Advice" in reply
    assert "RELIANCE.NS" in reply
    assert "Educational research tool" in reply
