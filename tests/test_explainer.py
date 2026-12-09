"""Tests for plain-language English, Hindi, and Marathi explanations."""

from __future__ import annotations

from datetime import datetime

from agents.explainer import generate_explanation, translate_explanation
from config import IST
from models import Claim, Forecast, MarketMetrics


def test_hindi_and_marathi_preserve_citation_chips_and_numbers(monkeypatch) -> None:
    monkeypatch.setattr("agents.explainer.has_any_llm_key", lambda: False)
    fc = Forecast(
        ticker="RELIANCE.NS",
        prior_p=0.50,
        adjustment_pp=-4.5,
        final_p=0.455,
        direction="neutral",
        thesis="Balanced signals.",
        key_reasons=[
            Claim(
                text="4-week return is +0.04% vs NIFTY 50 +3.67%.",
                passage_id="D1:P2",
                quote="4-week return: +0.04%",
                stance="bear",
                verified=True,
            )
        ],
        created_at=datetime.now(IST),
        price_at_forecast=1324.9,
        benchmark_at_forecast=25963.35,
    )
    metrics = MarketMetrics(
        ticker="RELIANCE.NS",
        as_of_ist="09 Dec 2026 21:00 IST",
        last_price=1324.9,
        benchmark_price=25963.35,
        ret_4w_pct=0.04,
        benchmark_ret_4w_pct=3.67,
        rel_ret_4w_pct=-3.63,
        ret_3m_pct=3.59,
        benchmark_ret_3m_pct=10.81,
        rel_ret_3m_pct=-7.22,
        vol_20d_ann_pct=16.3,
        vol_60d_ann_pct=31.29,
        vol_daily_pct=1.971,
        beta_6m=1.14,
        max_drawdown_6m_pct=-13.25,
        dist_from_6m_high_pct=-5.11,
    )

    en_txt, _ = generate_explanation(fc, metrics)
    assert "[D1:P2]" in en_txt
    assert "46%" in en_txt

    hi_txt, _ = translate_explanation(en_txt, "hi", forecast=fc, metrics=metrics)
    assert "[D1:P2]" in hi_txt
    assert "46%" in hi_txt

    mr_txt, _ = translate_explanation(en_txt, "mr", forecast=fc, metrics=metrics)
    assert "[D1:P2]" in mr_txt
    assert "46%" in mr_txt
