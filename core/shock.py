"""Market Shock Console execution and Before -> After diff computation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from config import INITIAL_PAPER_CAPITAL_INR, IST, SHOCKS_PRESETS_PATH
from core.feed import FeedStore, infer_default_tier
from core.pipeline import run_analysis
from core.risk import build_portfolio
from models import Document, PortfolioState, RunResult


@dataclass
class WeightDiff:
    ticker: str
    before_w: float
    after_w: float
    delta_w: float


@dataclass
class ShockDiff:
    ticker: str
    label: str
    before_result: RunResult
    after_result: RunResult
    injected_docs: list[Document] = field(default_factory=list)
    before_p: float = 0.0
    after_p: float = 0.0
    delta_pp: float = 0.0
    before_dir: str = "neutral"
    after_dir: str = "neutral"
    before_portfolio: PortfolioState | None = None
    after_portfolio: PortfolioState | None = None
    weight_changes: list[WeightDiff] = field(default_factory=list)


def load_shock_presets() -> list[dict[str, Any]]:
    if not SHOCKS_PRESETS_PATH.exists():
        return []
    data = json.loads(SHOCKS_PRESETS_PATH.read_text(encoding="utf-8"))
    return list(data.get("presets") or [])


def execute_shock(
    *,
    ticker: str,
    shock_docs: list[dict[str, Any]],
    feed: FeedStore,
    run_results: dict[str, RunResult],
    label: str = "Custom shock",
    prev_portfolio: PortfolioState | None = None,
    drawdown_from_peak: float = 0.0,
    use_llm: bool = True,
    log_to_file: bool = True,
) -> tuple[ShockDiff, PortfolioState]:
    """Ensure baseline RunResult exists, inject shock doc(s), re-run analysis, and diff."""
    if ticker not in run_results:
        baseline = run_analysis(
            ticker,
            feed=feed,
            refresh_feed=True,
            log_to_file=False,
            use_llm=use_llm,
        )
        run_results[ticker] = baseline
    else:
        baseline = run_results[ticker]

    before_forecasts = {
        t: r.forecast for t, r in run_results.items() if r.forecast is not None
    }
    before_metrics = {t: r.metrics for t, r in run_results.items()}
    before_port = prev_portfolio or build_portfolio(
        before_forecasts,
        before_metrics,
        capital_inr=INITIAL_PAPER_CAPITAL_INR,
        drawdown_from_peak=drawdown_from_peak,
        reason_prefix="Pre-shock baseline",
    )

    now = datetime.now(IST)
    injected: list[Document] = []
    for item in shock_docs:
        stype = item.get("source_type", "user_submitted")
        doc = feed.add_document(
            title=str(item.get("title") or "Untitled Shock"),
            text=str(item.get("text") or ""),
            source_name=str(item.get("source_name") or "Judge Console"),
            source_type=stype,
            ticker=item.get("ticker", ticker),
            url=item.get("url") or None,
            published_at=now,
            fetched_at=now,
            trust_tier=infer_default_tier(stype),
            status="unverified",
        )
        injected.append(doc)

    after = run_analysis(
        ticker,
        feed=feed,
        refresh_feed=False,
        log_to_file=log_to_file,
        use_llm=use_llm,
    )
    run_results[ticker] = after

    injected_updated = [feed.get_document(d.id) or d for d in injected]

    after_forecasts = {
        t: r.forecast for t, r in run_results.items() if r.forecast is not None
    }
    after_metrics = {t: r.metrics for t, r in run_results.items()}
    before_w_map = {p.ticker: p.weight for p in before_port.positions}
    after_port = build_portfolio(
        after_forecasts,
        after_metrics,
        capital_inr=INITIAL_PAPER_CAPITAL_INR,
        drawdown_from_peak=drawdown_from_peak,
        prev_weights=before_w_map,
        reason_prefix=f"Shock: {label}",
    )
    after_w_map = {p.ticker: p.weight for p in after_port.positions}

    all_tickers = sorted(set(before_w_map.keys()) | set(after_w_map.keys()) | {ticker})
    w_changes = [
        WeightDiff(
            ticker=t,
            before_w=before_w_map.get(t, 0.0),
            after_w=after_w_map.get(t, 0.0),
            delta_w=round(after_w_map.get(t, 0.0) - before_w_map.get(t, 0.0), 4),
        )
        for t in all_tickers
    ]

    bp = baseline.forecast.final_p if baseline.forecast else 0.5
    ap = after.forecast.final_p if after.forecast else 0.5
    diff = ShockDiff(
        ticker=ticker,
        label=label,
        before_result=baseline,
        after_result=after,
        injected_docs=injected_updated,
        before_p=bp,
        after_p=ap,
        delta_pp=round((ap - bp) * 100.0, 2),
        before_dir=baseline.forecast.direction if baseline.forecast else "neutral",
        after_dir=after.forecast.direction if after.forecast else "neutral",
        before_portfolio=before_port,
        after_portfolio=after_port,
        weight_changes=w_changes,
    )
    return diff, after_port
