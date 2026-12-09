"""Shock Console orchestration: preset loading, document injection, re-run, and Before->After diff."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import config
from core.feed import FeedStore
from core.pipeline import run_analysis
from core.risk import build_portfolio
from data.news import classify_source
from models import Document, PortfolioSnapshot, RunResult, SourceType


@dataclass
class ShockDiff:
    ticker: str
    prob_before_pct: float
    prob_after_pct: float
    prob_delta_pp: float
    direction_before: str
    direction_after: str
    injected_docs: list[Document] = field(default_factory=list)
    judge_thesis: str = ""
    judge_reasons: list[str] = field(default_factory=list)
    weight_changes: list[dict[str, Any]] = field(default_factory=list)
    after_result: RunResult | None = None
    after_portfolio: PortfolioSnapshot | None = None


def load_shock_presets() -> list[dict[str, Any]]:
    if not config.PRESETS_PATH.exists():
        return []
    with config.PRESETS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def execute_shock(
    *,
    analysis_ticker: str,
    shock_items: list[dict[str, Any]],
    feed: FeedStore,
    run_results: dict[str, RunResult],
    portfolio_state: dict[str, Any],
    language: str = "en",
    log_to_disk: bool = True,
) -> ShockDiff:
    """Inject shock document(s), re-run analysis, rebuild portfolio, and compute Before->After diff."""
    # 1. Ensure baseline RunResult exists for analysis_ticker
    if analysis_ticker not in run_results or not feed.list_documents(ticker=analysis_ticker):
        baseline = run_analysis(
            analysis_ticker,
            feed=feed,
            refresh_live=True,
            language=language,  # type: ignore[arg-type]
            log_to_disk=False,
        )
        run_results[analysis_ticker] = baseline

    before_res = run_results[analysis_ticker]
    assert before_res.forecast is not None

    # Build baseline portfolio snapshot if not yet built
    def _build_snap(res_map: dict[str, RunResult]) -> PortfolioSnapshot:
        fcs = [r.forecast for r in res_map.values() if r.forecast is not None]
        metrics_map = {tk: r.metrics for tk, r in res_map.items()}
        snap, _ = build_portfolio(
            fcs,
            metrics_map,
            capital_inr=config.INITIAL_CAPITAL_INR,
            peak_equity_inr=portfolio_state.get("peak_equity_inr", config.INITIAL_CAPITAL_INR),
            current_equity_inr=portfolio_state.get("current_equity_inr", config.INITIAL_CAPITAL_INR),
        )
        return snap

    before_snap: PortfolioSnapshot = portfolio_state.get("snapshot") or _build_snap(run_results)
    before_weights = {p.ticker: p.target_weight for p in before_snap.positions}

    # 2. Inject shock documents into feed with unique S{n} IDs
    now = datetime.now(timezone.utc)
    existing_s = sum(1 for d in feed.list_documents() if d.id.startswith("S"))
    injected_docs: list[Document] = []
    for idx, item in enumerate(shock_items, start=1):
        sid = f"S{existing_s + idx}"
        raw_stype: SourceType = item.get("source_type", "user_submitted")
        url = item.get("url") or None
        sname = item.get("source_name") or "Judge Submission"
        _, tier, domain = classify_source(url, sname, raw_stype)
        if raw_stype in ("user_submitted", "social"):
            tier = 3

        doc = feed.add_document(
            doc_id=sid,
            title=item.get("title", "Untitled Shock Item"),
            text=item.get("text", ""),
            source_name=sname,
            source_type=raw_stype,
            ticker=item.get("ticker"),
            url=url,
            published_at=now,
            fetched_at=now,
            trust_tier=tier,
            status="unverified",
            domain=domain,
        )
        injected_docs.append(doc)

    # 3. Re-run analysis on the updated feed (without wiping injected docs)
    after_res = run_analysis(
        analysis_ticker,
        feed=feed,
        refresh_live=False,
        language=language,  # type: ignore[arg-type]
        log_to_disk=log_to_disk,
    )
    run_results[analysis_ticker] = after_res
    assert after_res.forecast is not None

    # 4. Rebuild portfolio & compute diffs
    after_snap, new_entries = build_portfolio(
        [r.forecast for r in run_results.values() if r.forecast is not None],
        {tk: r.metrics for tk, r in run_results.items()},
        capital_inr=config.INITIAL_CAPITAL_INR,
        peak_equity_inr=portfolio_state.get("peak_equity_inr", config.INITIAL_CAPITAL_INR),
        current_equity_inr=portfolio_state.get("current_equity_inr", config.INITIAL_CAPITAL_INR),
        prev_weights=before_weights,
    )
    portfolio_state["snapshot"] = after_snap
    portfolio_state["prev_weights"] = {p.ticker: p.target_weight for p in after_snap.positions}
    if new_entries:
        portfolio_state["ledger"] = new_entries + portfolio_state.get("ledger", [])

    after_weights = {p.ticker: p.target_weight for p in after_snap.positions}
    all_tks = sorted(set(before_weights.keys()) | set(after_weights.keys()) | {analysis_ticker})
    weight_changes = [
        {
            "Ticker": tk,
            "Before (%)": round(before_weights.get(tk, 0.0) * 100.0, 2),
            "After (%)": round(after_weights.get(tk, 0.0) * 100.0, 2),
            "Delta (pp)": round((after_weights.get(tk, 0.0) - before_weights.get(tk, 0.0)) * 100.0, 2),
        }
        for tk in all_tks
    ]

    # Refresh injected_docs references so statuses/flags reflect Gatekeeper pass
    refreshed_injected = [feed.get_document(d.id) or d for d in injected_docs]

    prob_before = round(before_res.forecast.final_p * 100.0, 2)
    prob_after = round(after_res.forecast.final_p * 100.0, 2)

    return ShockDiff(
        ticker=analysis_ticker,
        prob_before_pct=prob_before,
        prob_after_pct=prob_after,
        prob_delta_pp=round(prob_after - prob_before, 2),
        direction_before=before_res.forecast.direction,
        direction_after=after_res.forecast.direction,
        injected_docs=refreshed_injected,
        judge_thesis=after_res.forecast.thesis,
        judge_reasons=[f"[{r.passage_id}] {r.text}" for r in after_res.forecast.key_reasons],
        weight_changes=weight_changes,
        after_result=after_res,
        after_portfolio=after_snap,
    )
