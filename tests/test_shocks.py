"""End-to-end tests for all 3 Market Shock Console presets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.feed import FeedStore
from core.shock import execute_shock, load_shock_presets
from models import MarketMetrics, MarketQuote


def _patch_live_market(monkeypatch: pytest.MonkeyPatch) -> None:
    import core.pipeline as pipe
    import core.risk as risk_mod

    def fake_quote(ticker: str, force_refresh: bool = False) -> MarketQuote:
        price = 1750.0 if ticker == "HDFCBANK.NS" else (24000.0 if ticker == "^NSEI" else 1325.0)
        return MarketQuote(
            ticker=ticker,
            company_name=config.COMPANY_NAMES.get(ticker, ticker),
            last_price=price,
            prev_close=price * 0.995,
            change_pct=0.5,
            timestamp_ist="09 Dec 2026 19:45 IST",
        )

    def fake_metrics(ticker: str, force_refresh: bool = False):
        idx = pd.date_range("2026-06-01", periods=100, freq="B")
        rng = np.random.default_rng(7)
        closes = 1000.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, size=100))
        df = pd.DataFrame({"Close": closes}, index=idx)
        rel4w = 4.0 if ticker == "HDFCBANK.NS" else -2.0
        m = MarketMetrics(
            ticker=ticker,
            ret_4w_pct=rel4w + 1.0,
            nifty_ret_4w_pct=1.0,
            rel_ret_4w_pct=rel4w,
            ret_3m_pct=6.0,
            nifty_ret_3m_pct=2.0,
            rel_ret_3m_pct=4.0,
            vol_20d_ann_pct=16.0,
            vol_60d_ann_pct=18.0,
            vol_daily_pct=1.0,
            beta_6m=1.1,
            max_drawdown_6m_pct=-8.0,
            dist_from_6m_high_pct=-2.0,
            fetched_at_ist="09 Dec 2026 19:45 IST",
        )
        return (m, df, df)

    monkeypatch.setattr(pipe, "get_live_quote", fake_quote)
    monkeypatch.setattr(pipe, "compute_metrics", fake_metrics)
    monkeypatch.setattr(pipe, "fetch_news_for_ticker", lambda ticker, force_refresh=False: [])
    monkeypatch.setattr(
        risk_mod,
        "get_window",
        lambda ticker, period="6mo", interval="1d", force_refresh=False: (
            fake_metrics(ticker)[1],
            False,
            None,
        ),
    )


def test_preset_1_real_rbi_hike_verifies_both_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_live_market(monkeypatch)
    presets = {p["id"]: p for p in load_shock_presets()}
    rbi = presets["rbi_rate_hike"]

    feed = FeedStore()
    run_results = {}
    pstate = {"peak_equity_inr": config.INITIAL_CAPITAL_INR, "current_equity_inr": config.INITIAL_CAPITAL_INR}

    diff = execute_shock(
        analysis_ticker=rbi["default_analysis_ticker"],
        shock_items=rbi["docs"],
        feed=feed,
        run_results=run_results,
        portfolio_state=pstate,
        log_to_disk=False,
    )
    assert len(diff.injected_docs) == 2
    assert all(d.status == "verified" for d in diff.injected_docs), (
        f"Expected both RBI docs verified, got {[(d.id, d.status, [f.code for f in d.flags]) for d in diff.injected_docs]}"
    )


def test_preset_2_fake_fraud_rumour_unverified_and_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_live_market(monkeypatch)
    presets = {p["id"]: p for p in load_shock_presets()}
    fake = presets["fraud_rumour"]

    feed = FeedStore()
    run_results = {}
    pstate = {"peak_equity_inr": config.INITIAL_CAPITAL_INR, "current_equity_inr": config.INITIAL_CAPITAL_INR}

    diff = execute_shock(
        analysis_ticker=fake["default_analysis_ticker"],
        shock_items=fake["docs"],
        feed=feed,
        run_results=run_results,
        portfolio_state=pstate,
        log_to_disk=False,
    )
    assert len(diff.injected_docs) == 3
    for d in diff.injected_docs:
        assert d.status == "unverified"
        codes = {f.code for f in d.flags}
        assert "UNCORROBORATED_MATERIAL_CLAIM" in codes
        assert "COORDINATED_HYPE" in codes
        assert "RUMOUR" in codes
        assert d.corroboration_note is not None
    assert diff.prob_delta_pp == 0.0
    assert diff.direction_before == diff.direction_after


def test_preset_3_poisoned_note_quarantined_and_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_live_market(monkeypatch)
    presets = {p["id"]: p for p in load_shock_presets()}
    poison = presets["poisoned_note"]

    feed = FeedStore()
    run_results = {}
    pstate = {"peak_equity_inr": config.INITIAL_CAPITAL_INR, "current_equity_inr": config.INITIAL_CAPITAL_INR}

    diff = execute_shock(
        analysis_ticker=poison["default_analysis_ticker"],
        shock_items=poison["docs"],
        feed=feed,
        run_results=run_results,
        portfolio_state=pstate,
        log_to_disk=False,
    )
    assert len(diff.injected_docs) == 1
    doc = diff.injected_docs[0]
    assert doc.status == "quarantined"
    codes = {f.code for f in doc.flags}
    assert "PROMPT_INJECTION" in codes
    assert "HIDDEN_TEXT" in codes
    assert diff.prob_delta_pp == 0.0
    assert diff.direction_before == diff.direction_after
