"""Unit tests for the risk engine, portfolio limits, drawdown control, and stress tests."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from config import (
    IST,
    MAX_INVESTED_WEIGHT,
    MAX_POSITION_WEIGHT,
    MAX_SECTOR_WEIGHT,
    MIN_POSITION_WEIGHT,
    UNIVERSE,
)
from core.risk import build_portfolio
from models import Forecast, MarketMetrics


def _make_forecast(ticker: str, final_p: float) -> Forecast:
    return Forecast(
        ticker=ticker,
        prior_p=0.50,
        adjustment_pp=(final_p - 0.50) * 100.0,
        final_p=final_p,
        direction="outperform" if final_p >= 0.55 else ("underperform" if final_p <= 0.45 else "neutral"),
        thesis="Test thesis",
        created_at=datetime.now(IST),
        price_at_forecast=1000.0,
        benchmark_at_forecast=25000.0,
    )


def _make_metrics(ticker: str, vol_ann: float = 15.0, beta: float = 1.0) -> MarketMetrics:
    return MarketMetrics(
        ticker=ticker,
        as_of_ist="09 Dec 2026 20:00 IST",
        last_price=1000.0,
        benchmark_price=25000.0,
        ret_4w_pct=2.0,
        benchmark_ret_4w_pct=1.0,
        rel_ret_4w_pct=1.0,
        ret_3m_pct=5.0,
        benchmark_ret_3m_pct=3.0,
        rel_ret_3m_pct=2.0,
        vol_20d_ann_pct=vol_ann,
        vol_60d_ann_pct=vol_ann,
        vol_daily_pct=vol_ann / (252 ** 0.5),
        beta_6m=beta,
        max_drawdown_6m_pct=-5.0,
        dist_from_6m_high_pct=-2.0,
    )


def _mock_returns_df(tickers: list[str], days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {t: rng.normal(0.0005, 0.012, size=days) for t in tickers}
    return pd.DataFrame(data)


def test_limits_never_exceeded_across_universe() -> None:
    # Set aggressive probabilities across all 8 stocks so position, sector, and invested caps all engage
    forecasts = {t: _make_forecast(t, 0.72) for t in UNIVERSE}
    metrics = {t: _make_metrics(t, vol_ann=12.0, beta=1.0) for t in UNIVERSE}
    df = _mock_returns_df(list(UNIVERSE.keys()))

    port = build_portfolio(forecasts, metrics, returns_df=df)

    assert port.invested_weight <= MAX_INVESTED_WEIGHT + 1e-4
    assert port.cash_weight >= (1.0 - MAX_INVESTED_WEIGHT) - 1e-4
    for pos in port.positions:
        assert pos.weight <= MAX_POSITION_WEIGHT + 1e-4
        assert pos.weight >= MIN_POSITION_WEIGHT - 1e-4
    for sec, sw in port.sector_weights.items():
        assert sw <= MAX_SECTOR_WEIGHT + 1e-4
    assert len(port.limits_log) > 0
    assert len(port.stress_tests) == 4
    assert all(entry.label == "PAPER — NO REAL ORDERS" for entry in port.ledger)


def test_below_outperform_threshold_gets_zero_weight() -> None:
    forecasts = {
        "RELIANCE.NS": _make_forecast("RELIANCE.NS", 0.54),
        "TCS.NS": _make_forecast("TCS.NS", 0.42),
        "INFY.NS": _make_forecast("INFY.NS", 0.62),
    }
    metrics = {t: _make_metrics(t, vol_ann=18.0) for t in forecasts}
    df = _mock_returns_df(list(forecasts.keys()))

    port = build_portfolio(forecasts, metrics, returns_df=df)
    held = {p.ticker for p in port.positions}
    assert "RELIANCE.NS" not in held
    assert "TCS.NS" not in held
    assert "INFY.NS" in held


def test_drawdown_control_halves_weights() -> None:
    forecasts = {"RELIANCE.NS": _make_forecast("RELIANCE.NS", 0.65)}
    metrics = {"RELIANCE.NS": _make_metrics("RELIANCE.NS", vol_ann=15.0, beta=1.0)}
    df = _mock_returns_df(["RELIANCE.NS"])

    normal = build_portfolio(forecasts, metrics, drawdown_from_peak=0.05, returns_df=df)
    halved = build_portfolio(forecasts, metrics, drawdown_from_peak=0.18, returns_df=df)

    assert normal.drawdown_halved is False
    assert halved.drawdown_halved is True
    assert abs(halved.positions[0].weight - normal.positions[0].weight * 0.5) < 1e-4


def test_stress_test_max_loss_scales_book_down() -> None:
    # High beta across 8 stocks so NIFTY -10% alone would lose > 12% unless scaled down
    forecasts = {t: _make_forecast(t, 0.70) for t in UNIVERSE}
    metrics = {t: _make_metrics(t, vol_ann=12.0, beta=2.2) for t in UNIVERSE}
    df = _mock_returns_df(list(UNIVERSE.keys()))

    port = build_portfolio(forecasts, metrics, returns_df=df)
    assert port.stress_scaled_down is True
    assert port.worst_stress_pct >= -12.05
