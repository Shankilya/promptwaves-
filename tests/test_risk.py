"""Tests for risk engine limits, drawdown control, and stress scaling."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.risk import build_portfolio
from models import Forecast, MarketMetrics


def _mock_forecast(ticker: str, final_p: float, price: float = 1000.0) -> Forecast:
    return Forecast(
        ticker=ticker,
        prior_p=0.55,
        adjustment_pp=(final_p - 0.55) * 100.0,
        final_p=final_p,
        direction="outperform" if final_p >= 0.55 else "neutral",
        thesis="Test thesis",
        created_at=datetime.now(timezone.utc),
        price_at_forecast=price,
        benchmark_at_forecast=24000.0,
    )


def _mock_metrics(ticker: str, vol_ann_pct: float = 18.0, beta: float = 1.1) -> MarketMetrics:
    return MarketMetrics(
        ticker=ticker,
        ret_4w_pct=3.0,
        nifty_ret_4w_pct=1.0,
        rel_ret_4w_pct=2.0,
        ret_3m_pct=6.0,
        nifty_ret_3m_pct=2.0,
        rel_ret_3m_pct=4.0,
        vol_20d_ann_pct=vol_ann_pct,
        vol_60d_ann_pct=vol_ann_pct,
        vol_daily_pct=vol_ann_pct / np.sqrt(252.0),
        beta_6m=beta,
        max_drawdown_6m_pct=-8.0,
        dist_from_6m_high_pct=-2.0,
        fetched_at_ist="09 Dec 2026 19:00 IST",
    )


def _mock_returns(tickers: list[str]) -> dict[str, pd.Series]:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-06-01", periods=100, freq="B")
    return {tk: pd.Series(rng.normal(0.0005, 0.012, size=100), index=idx) for tk in tickers}


def test_position_sector_cash_limits_never_exceeded() -> None:
    tickers = config.TICKERS
    forecasts = [_mock_forecast(tk, 0.85) for tk in tickers]  # very bullish -> triggers caps
    metrics = {tk: _mock_metrics(tk, vol_ann_pct=12.0, beta=1.0) for tk in tickers}
    snap, _ = build_portfolio(forecasts, metrics, returns_map=_mock_returns(tickers))

    assert snap.invested_weight <= config.MAX_INVESTED_WEIGHT + 1e-4
    assert snap.cash_weight >= (1.0 - config.MAX_INVESTED_WEIGHT) - 1e-4
    for pos in snap.positions:
        assert config.MIN_POSITION_WEIGHT - 1e-4 <= pos.target_weight <= config.MAX_POSITION_WEIGHT + 1e-4
    for sec, w in snap.sector_weights.items():
        assert w <= config.MAX_SECTOR_WEIGHT + 1e-4, f"Sector {sec} exceeded 30%: {w}"


def test_drawdown_control_halves_weights() -> None:
    tickers = ["RELIANCE.NS", "TCS.NS", "ITC.NS"]
    forecasts = [_mock_forecast(tk, 0.70) for tk in tickers]
    metrics = {tk: _mock_metrics(tk, vol_ann_pct=20.0, beta=0.9) for tk in tickers}
    rets = _mock_returns(tickers)

    base_snap, _ = build_portfolio(
        forecasts,
        metrics,
        capital_inr=1_000_000.0,
        peak_equity_inr=1_000_000.0,
        current_equity_inr=1_000_000.0,
        returns_map=rets,
    )
    dd_snap, _ = build_portfolio(
        forecasts,
        metrics,
        capital_inr=1_000_000.0,
        peak_equity_inr=1_000_000.0,
        current_equity_inr=800_000.0,  # 20% drawdown > 15% limit
        returns_map=rets,
    )
    assert dd_snap.drawdown_halved is True
    assert dd_snap.drawdown_pct == 20.0
    assert abs(dd_snap.invested_weight - (base_snap.invested_weight * 0.5)) <= 0.01


def test_stress_guard_scales_book_when_worst_case_exceeds_12_pct() -> None:
    # High beta stocks with high allocation -> NIFTY -10% would lose >12% without stress scaling
    tickers = config.TICKERS
    forecasts = [_mock_forecast(tk, 0.90) for tk in tickers]
    metrics = {tk: _mock_metrics(tk, vol_ann_pct=12.0, beta=2.2) for tk in tickers}
    snap, _ = build_portfolio(forecasts, metrics, returns_map=_mock_returns(tickers))

    assert snap.stress_scaled is True
    assert snap.worst_stress_pct >= -12.05
