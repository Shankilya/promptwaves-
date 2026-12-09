"""Forecast maths (code, not LLM): momentum prior, bounded combination, forecast log, Brier score."""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import config
from models import Forecast, Metrics

LOG_PATH = Path("forecasts.jsonl")


def momentum_prior(m: Metrics) -> tuple[float, dict[str, float]]:
    """P(stock beats NIFTY 50 over ~20 trading days) from volatility-scaled relative momentum.

    z4  = rel_ret_4w / (vol_daily * sqrt(20));  z12 = rel_ret_3m / (vol_daily * sqrt(60))
    prior = 0.5 + 0.06*tanh(z4) + 0.04*tanh(z12), clamped to [0.38, 0.62].
    Deliberately weak: it is a starting point, not a signal we claim is strong.
    """
    vd = max(m.vol_daily, 1e-4)
    z4 = m.rel_ret_4w / (vd * math.sqrt(20))
    z12 = m.rel_ret_3m / (vd * math.sqrt(60))
    p = 0.5 + 0.06 * math.tanh(z4) + 0.04 * math.tanh(z12)
    lo, hi = config.PRIOR_CLAMP
    return min(hi, max(lo, p)), {"z4": z4, "z12": z12}


def combine(prior: float, adjustment_pp: float, n_cited_reasons: int) -> tuple[float, float, str]:
    """Bounded judge adjustment. No verified cited reasons -> adjustment forced to 0."""
    try:
        adj = float(adjustment_pp or 0)
    except (TypeError, ValueError):
        adj = 0.0
    if not math.isfinite(adj):
        adj = 0.0
    adj = max(-config.ADJ_LIMIT_PP, min(config.ADJ_LIMIT_PP, adj))
    if n_cited_reasons == 0:
        adj = 0.0
    lo, hi = config.FINAL_CLAMP
    final = min(hi, max(lo, prior + adj / 100))
    direction = ("outperform" if final >= config.OUTPERFORM_AT
                 else "underperform" if final <= config.UNDERPERFORM_AT else "neutral")
    return final, adj, direction


# ---------------------------------------------------------------- log + scoring
def resolve_date(f: Forecast) -> datetime:
    # 20 trading days ~= 28 calendar days
    return f.created_at + timedelta(days=round(f.horizon_days * 7 / 5))


def log_forecast(f: Forecast, path: Path | None = None) -> None:
    path = path or LOG_PATH
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f.model_dump_json() + "\n")
    except OSError:
        pass  # read-only filesystem on some hosts: logging is best-effort


def load_log(path: Path | None = None) -> list[Forecast]:
    path = path or LOG_PATH
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(Forecast.model_validate_json(line))
        except Exception:  # noqa: BLE001
            continue
    return out


def resolve_and_score(price_on: Callable[[str, datetime], float | None], now: datetime | None = None,
                      path: Path | None = None) -> dict:
    """Brier score over forecasts whose horizon has passed.

    outcome = 1 if stock return > benchmark return between forecast and resolve date.
    price_on(ticker, date) returns the close on/just after the date (None if unavailable).
    """
    now = now or datetime.now(config.IST)
    fs = load_log(path)
    resolved, pending = [], []
    for f in fs:
        rd = resolve_date(f)
        if rd > now or f.price_at_forecast is None or f.benchmark_at_forecast is None:
            pending.append({"ticker": f.ticker, "p": f.final_p, "resolves_on": rd.date().isoformat()})
            continue
        p1, b1 = price_on(f.ticker, rd), price_on(f.benchmark, rd)
        if p1 is None or b1 is None:
            pending.append({"ticker": f.ticker, "p": f.final_p, "resolves_on": rd.date().isoformat()})
            continue
        outcome = 1.0 if (p1 / f.price_at_forecast) > (b1 / f.benchmark_at_forecast) else 0.0
        resolved.append({"ticker": f.ticker, "p": f.final_p, "outcome": outcome,
                         "brier": (f.final_p - outcome) ** 2})
    brier = sum(r["brier"] for r in resolved) / len(resolved) if resolved else None
    next_date = min((p["resolves_on"] for p in pending), default=None)
    return {"total": len(fs), "resolved": resolved, "pending": pending, "brier": brier,
            "next_resolution": next_date}
