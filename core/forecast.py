"""Deterministic momentum prior, judge probability combination, and Brier forecast log."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Literal

import config
from models import Claim, Forecast, MarketMetrics

Direction = Literal["outperform", "underperform", "neutral"]


def compute_momentum_prior(metrics: MarketMetrics) -> float:
    """Compute code-only momentum prior probability of beating NIFTY 50 over 4 weeks.

    z4  = rel_ret_4w / (vol_daily * sqrt(20))
    z12 = rel_ret_3m / (vol_daily * sqrt(60))
    prior = clamp(0.5 + 0.06*tanh(z4) + 0.04*tanh(z12), 0.38, 0.62)
    """
    vol_daily = max(metrics.vol_daily_pct, 0.25)  # floor at 0.25% daily to avoid div/0
    z4 = metrics.rel_ret_4w_pct / (vol_daily * math.sqrt(20.0))
    z12 = metrics.rel_ret_3m_pct / (vol_daily * math.sqrt(60.0))
    raw = 0.50 + 0.06 * math.tanh(z4) + 0.04 * math.tanh(z12)
    clamped = max(config.PRIOR_CLAMP_MIN, min(config.PRIOR_CLAMP_MAX, raw))
    return round(clamped, 4)


def classify_direction(final_p: float) -> Direction:
    if final_p >= config.OUTPERFORM_THRESHOLD:
        return "outperform"
    if final_p <= config.UNDERPERFORM_THRESHOLD:
        return "underperform"
    return "neutral"


def combine_forecast(
    *,
    ticker: str,
    prior_p: float,
    adjustment_pp: float,
    thesis: str,
    verified_reasons: list[Claim],
    what_would_change_my_mind: list[str],
    confidence_note: str,
    price_at_forecast: float,
    benchmark_at_forecast: float,
) -> Forecast:
    """Combine prior and bounded judge adjustment. Forces adjustment=0 if no verified reasons."""
    bounded_adj = max(config.JUDGE_ADJ_MIN_PP, min(config.JUDGE_ADJ_MAX_PP, float(adjustment_pp)))
    if not verified_reasons:
        bounded_adj = 0.0

    final_p = max(
        config.FINAL_P_CLAMP_MIN,
        min(config.FINAL_P_CLAMP_MAX, prior_p + (bounded_adj / 100.0)),
    )
    final_p = round(final_p, 4)
    direction = classify_direction(final_p)

    return Forecast(
        ticker=ticker,
        horizon_days=config.HORIZON_TRADING_DAYS,
        benchmark=config.BENCHMARK_TICKER,
        prior_p=round(prior_p, 4),
        adjustment_pp=round(bounded_adj, 2),
        final_p=final_p,
        direction=direction,
        thesis=thesis.strip(),
        key_reasons=verified_reasons,
        what_would_change_my_mind=what_would_change_my_mind[:3],
        confidence_note=confidence_note.strip(),
        created_at=datetime.now(timezone.utc),
        price_at_forecast=round(price_at_forecast, 2),
        benchmark_at_forecast=round(benchmark_at_forecast, 2),
    )


def log_forecast(forecast: Forecast) -> None:
    """Append forecast snapshot to forecasts.jsonl."""
    config.FORECAST_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = forecast.model_dump(mode="json")
    record["resolve_after_utc"] = (
        forecast.created_at + timedelta(days=28)
    ).isoformat()
    with config.FORECAST_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_forecast_log() -> list[dict]:
    if not config.FORECAST_LOG_PATH.exists():
        return []
    rows: list[dict] = []
    with config.FORECAST_LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def resolve_and_score() -> dict:
    """Compute Brier score for forecasts whose 4-week horizon has passed."""
    rows = load_forecast_log()
    if not rows:
        return {
            "total": 0,
            "resolved": 0,
            "brier_score": None,
            "next_resolve_date": None,
            "rows": [],
        }

    now = datetime.now(timezone.utc)
    briers: list[float] = []
    resolve_dates: list[datetime] = []

    for r in rows:
        res_str = r.get("resolve_after_utc")
        if res_str:
            try:
                res_dt = datetime.fromisoformat(res_str)
                if res_dt.tzinfo is None:
                    res_dt = res_dt.replace(tzinfo=timezone.utc)
                resolve_dates.append(res_dt)
            except Exception:
                pass

    # For any forecast whose horizon has actually passed, resolve against live yfinance
    resolved_count = 0
    for r in rows:
        res_str = r.get("resolve_after_utc")
        if not res_str:
            continue
        try:
            res_dt = datetime.fromisoformat(res_str)
            if res_dt.tzinfo is None:
                res_dt = res_dt.replace(tzinfo=timezone.utc)
        except Exception:
            continue
        if now >= res_dt and r.get("outcome") is None:
            # Horizon has passed; try fetching actual current price vs benchmark
            try:
                from data.market import get_live_quote

                sq = get_live_quote(r["ticker"])
                nq = get_live_quote(config.BENCHMARK_TICKER)
                stock_ret = (sq.last_price / r["price_at_forecast"]) - 1.0
                bench_ret = (nq.last_price / r["benchmark_at_forecast"]) - 1.0
                actual = 1.0 if stock_ret > bench_ret else 0.0
                r["outcome"] = actual
                briers.append((float(r["final_p"]) - actual) ** 2)
                resolved_count += 1
            except Exception:
                pass
        elif r.get("outcome") is not None:
            briers.append((float(r["final_p"]) - float(r["outcome"])) ** 2)
            resolved_count += 1

    next_date = min(resolve_dates).strftime("%d %b %Y") if resolve_dates else None
    brier = round(sum(briers) / len(briers), 4) if briers else None
    return {
        "total": len(rows),
        "resolved": resolved_count,
        "brier_score": brier,
        "next_resolve_date": next_date,
        "rows": rows,
    }
