"""Deterministic momentum prior, Judge probability combination, forecast logging, and Brier scoring."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from typing import Any

from config import (
    BENCHMARK_TICKER,
    FINAL_P_MAX,
    FINAL_P_MIN,
    FORECASTS_LOG_PATH,
    FORECAST_HORIZON_DAYS,
    IST,
    JUDGE_MAX_ADJ_PP,
    OUTPERFORM_THRESHOLD,
    PRIOR_MAX,
    PRIOR_MIN,
    UNDERPERFORM_THRESHOLD,
)
from models import Claim, Forecast, MarketMetrics


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def compute_momentum_prior(metrics: MarketMetrics) -> float:
    """Compute code-only momentum prior in [0.38, 0.62] from volatility-scaled relative returns."""
    vol_daily = max(metrics.vol_daily_pct / 100.0, 0.003)
    rel_4w = metrics.rel_ret_4w_pct / 100.0
    rel_3m = metrics.rel_ret_3m_pct / 100.0

    z4 = rel_4w / (vol_daily * math.sqrt(20.0))
    z12 = rel_3m / (vol_daily * math.sqrt(60.0))

    raw = 0.5 + 0.06 * math.tanh(z4) + 0.04 * math.tanh(z12)
    return round(clamp(raw, PRIOR_MIN, PRIOR_MAX), 4)


def direction_from_probability(final_p: float) -> str:
    if final_p >= OUTPERFORM_THRESHOLD:
        return "outperform"
    if final_p <= UNDERPERFORM_THRESHOLD:
        return "underperform"
    return "neutral"


def combine_forecast(
    *,
    ticker: str,
    metrics: MarketMetrics,
    prior_p: float,
    raw_adjustment_pp: float,
    thesis: str,
    verified_reasons: list[Claim],
    what_would_change_my_mind: list[str],
    confidence_note: str = "",
) -> Forecast:
    """Combine deterministic momentum prior with bounded Judge adjustment."""
    bounded_adj = clamp(float(raw_adjustment_pp), -JUDGE_MAX_ADJ_PP, JUDGE_MAX_ADJ_PP)
    # Spec 6.7: without cited reasons, adjustment is forced to 0.
    if not verified_reasons:
        bounded_adj = 0.0

    final_p = round(clamp(prior_p + bounded_adj / 100.0, FINAL_P_MIN, FINAL_P_MAX), 4)
    direction = direction_from_probability(final_p)

    return Forecast(
        ticker=ticker,
        horizon_days=FORECAST_HORIZON_DAYS,
        benchmark=BENCHMARK_TICKER,
        prior_p=round(prior_p, 4),
        adjustment_pp=round(bounded_adj, 2),
        final_p=final_p,
        direction=direction,  # type: ignore[arg-type]
        thesis=thesis.strip(),
        key_reasons=verified_reasons,
        what_would_change_my_mind=what_would_change_my_mind[:3],
        confidence_note=confidence_note.strip(),
        created_at=datetime.now(IST),
        price_at_forecast=metrics.last_price,
        benchmark_at_forecast=metrics.benchmark_price,
    )


def log_forecast(forecast: Forecast) -> None:
    """Append forecast record to forecasts.jsonl."""
    try:
        FORECASTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        line = forecast.model_dump_json()
        with FORECASTS_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def load_forecast_log() -> list[dict[str, Any]]:
    """Read all logged forecasts from forecasts.jsonl."""
    if not FORECASTS_LOG_PATH.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        for line in FORECASTS_LOG_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return []
    return records


def resolve_and_score() -> dict[str, Any]:
    """Compute Brier score for forecasts whose 4-week horizon has elapsed."""
    records = load_forecast_log()
    if not records:
        return {
            "total_logged": 0,
            "resolved_count": 0,
            "brier_score": None,
            "next_resolution_date": None,
            "status_text": "No forecasts logged yet.",
            "resolved_items": [],
        }

    now = datetime.now(IST)
    resolved_items: list[dict[str, Any]] = []
    earliest_due: datetime | None = None

    for rec in records:
        try:
            created = datetime.fromisoformat(rec["created_at"])
            if created.tzinfo is None:
                created = created.replace(tzinfo=IST)
            # 20 trading days ~ 28 calendar days
            due = created + timedelta(days=28)
            if earliest_due is None or due < earliest_due:
                earliest_due = due
            if now >= due:
                from data.market import get_live_quote

                q_stock = get_live_quote(rec["ticker"])
                q_bench = get_live_quote(rec.get("benchmark", BENCHMARK_TICKER))
                p0 = float(rec["price_at_forecast"])
                b0 = float(rec["benchmark_at_forecast"])
                if p0 > 0 and b0 > 0 and q_stock.price > 0 and q_bench.price > 0:
                    s_ret = (q_stock.price / p0) - 1.0
                    b_ret = (q_bench.price / b0) - 1.0
                    outcome = 1.0 if s_ret > b_ret else 0.0
                    final_p = float(rec["final_p"])
                    brier = (final_p - outcome) ** 2
                    resolved_items.append(
                        {
                            "ticker": rec["ticker"],
                            "created_at": rec["created_at"],
                            "final_p": final_p,
                            "excess_return_pct": round((s_ret - b_ret) * 100.0, 2),
                            "outcome": int(outcome),
                            "brier": round(brier, 4),
                        }
                    )
        except Exception:
            continue

    if not resolved_items:
        due_str = earliest_due.strftime("%d %b %Y") if earliest_due else "N/A"
        return {
            "total_logged": len(records),
            "resolved_count": 0,
            "brier_score": None,
            "next_resolution_date": due_str,
            "status_text": f"0 resolved yet — earliest forecast will be scored on {due_str}.",
            "resolved_items": [],
        }

    mean_brier = round(
        sum(item["brier"] for item in resolved_items) / len(resolved_items), 4
    )
    return {
        "total_logged": len(records),
        "resolved_count": len(resolved_items),
        "brier_score": mean_brier,
        "next_resolution_date": earliest_due.strftime("%d %b %Y") if earliest_due else None,
        "status_text": f"{len(resolved_items)} resolved — Mean Brier Score: {mean_brier:.4f}",
        "resolved_items": resolved_items,
    }
