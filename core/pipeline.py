"""End-to-end orchestration pipeline returning RunResult with trace and cost metrics."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Literal

import config
from agents.debate import run_debate
from agents.explainer import generate_explanation
from agents.extractor import extract_claims
from agents.judge import run_judge
from core.citations import verify_claims
from core.feed import FeedStore
from core.forecast import combine_forecast, compute_momentum_prior, log_forecast
from core.gatekeeper import run_gatekeeper
from core.guardrails import sanitize_text
from data.market import build_metric_document, compute_metrics, get_live_quote
from data.news import fetch_news_for_ticker
from llm.client import has_any_llm_key
from models import Argument, Claim, RunResult, TraceStep


def run_analysis(
    ticker: str,
    *,
    feed: FeedStore | None = None,
    refresh_live: bool = True,
    language: Literal["en", "hi", "mr"] = "en",
    log_to_disk: bool = True,
    skip_explain: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> RunResult:
    """Execute full research desk pipeline for a ticker and return RunResult."""
    trace: list[TraceStep] = []

    def _notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    # 1. Fetch live market data & news in parallel
    _notify("1/8 Fetching live market data & RSS news...")
    t0 = time.perf_counter()
    active_feed = feed if feed is not None else FeedStore()
    need_feed_fetch = refresh_live or not active_feed.list_documents(ticker=ticker)

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_quote = pool.submit(get_live_quote, ticker, force_refresh=refresh_live)
        f_bench = pool.submit(get_live_quote, config.BENCHMARK_TICKER, force_refresh=False)
        f_metrics = pool.submit(compute_metrics, ticker, force_refresh=refresh_live)
        f_news = pool.submit(fetch_news_for_ticker, ticker, force_refresh=refresh_live) if need_feed_fetch else None

        quote = f_quote.result()
        bench_quote = f_bench.result()
        metrics, _, _ = f_metrics.result()
        news_docs = f_news.result() if f_news is not None else []

    if need_feed_fetch:
        active_feed.clear()
        metric_doc = build_metric_document(quote, metrics, doc_id="D1")
        active_feed.add_existing_document(metric_doc, lines_as_passages=True)
        for nd in news_docs:
            active_feed.add_existing_document(nd)

    trace.append(
        TraceStep(
            step="fetch",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            status="ok",
            detail=f"Loaded {len(active_feed.list_documents(ticker=ticker))} docs for {ticker}",
        )
    )

    # 2. Gatekeeper (4 stages)
    _notify("2/8 Running 4-stage Gatekeeper...")
    t0 = time.perf_counter()
    llm_up = has_any_llm_key()
    all_relevant_docs = active_feed.list_documents(ticker=ticker, include_macro=True)
    run_gatekeeper(all_relevant_docs, use_llm=llm_up)
    verified_docs = [d for d in all_relevant_docs if d.status == "verified"]
    quarantined_docs = [d for d in all_relevant_docs if d.status == "quarantined"]
    counts = active_feed.count_by_status(ticker=ticker)
    trace.append(
        TraceStep(
            step="gatekeeper",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            model=config.GROQ_FAST_MODEL if llm_up else None,
            status="ok" if llm_up else "fallback",
            detail=f"verified={counts['verified']}, unverified={counts['unverified']}, quarantined={counts['quarantined']}",
        )
    )

    all_dropped: list[Claim] = []
    total_claims_checked = 0
    verified_claims_checked = 0

    def _verify_and_track(claims_list: list[Claim]) -> list[Claim]:
        nonlocal total_claims_checked, verified_claims_checked
        ver, drp = verify_claims(claims_list, active_feed, quarantined_docs=quarantined_docs)
        total_claims_checked += len(claims_list)
        verified_claims_checked += len(ver)
        all_dropped.extend(drp)
        return ver

    # 3. Evidence extractor
    _notify("3/8 Extracting atomic cited claims...")
    t0 = time.perf_counter()
    ext = extract_claims(verified_docs, ticker)
    verified_pool = _verify_and_track(ext.claims)
    trace.append(
        TraceStep(
            step="extract",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            model=ext.model,
            tokens_in=ext.tokens_in,
            tokens_out=ext.tokens_out,
            cost_usd=ext.cost_usd,
            cost_inr=ext.cost_inr,
            status=ext.status,  # type: ignore[arg-type]
            detail=f"verified {len(verified_pool)}/{len(ext.claims)} claims",
        )
    )

    # 4. Debate (Bull / Bear / Quant Round 1 + Round 2 rebuttals)
    _notify("4/8 Running Bull / Bear / Quant debate & rebuttals...")
    t0 = time.perf_counter()
    deb = run_debate(ticker, verified_docs, verified_pool)
    verified_arguments: list[Argument] = []
    for arg in deb.arguments:
        v_pts = _verify_and_track(arg.points)
        v_reb = _verify_and_track(arg.rebuttal)
        verified_arguments.append(Argument(agent=arg.agent, points=v_pts, rebuttal=v_reb))
    trace.append(
        TraceStep(
            step="debate",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            model=deb.model,
            tokens_in=deb.tokens_in,
            tokens_out=deb.tokens_out,
            cost_usd=deb.cost_usd,
            cost_inr=deb.cost_inr,
            status=deb.status,  # type: ignore[arg-type]
            detail="3 agents x 2 rounds",
        )
    )

    # 5. Deterministic momentum prior
    _notify("5/8 Computing deterministic momentum prior...")
    t0 = time.perf_counter()
    prior_p = compute_momentum_prior(metrics)
    trace.append(
        TraceStep(
            step="prior",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            status="ok",
            detail=f"prior_p={prior_p * 100:.2f}%",
        )
    )

    # 6. Judge + Forecast combination
    _notify("6/8 Judge calibrating final forecast...")
    t0 = time.perf_counter()
    j_raw = run_judge(
        ticker=ticker,
        prior_p=prior_p,
        arguments=verified_arguments,
        verified_docs=verified_docs,
        verified_claims=verified_pool,
    )
    verified_reasons = _verify_and_track(j_raw.key_reasons)
    forecast = combine_forecast(
        ticker=ticker,
        prior_p=prior_p,
        adjustment_pp=j_raw.adjustment_pp,
        thesis=j_raw.thesis,
        verified_reasons=verified_reasons,
        what_would_change_my_mind=j_raw.what_would_change_my_mind,
        confidence_note=j_raw.confidence_note,
        price_at_forecast=quote.last_price,
        benchmark_at_forecast=bench_quote.last_price,
    )
    if log_to_disk:
        log_forecast(forecast)
    trace.append(
        TraceStep(
            step="judge",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            model=j_raw.model,
            tokens_in=j_raw.tokens_in,
            tokens_out=j_raw.tokens_out,
            cost_usd=j_raw.cost_usd,
            cost_inr=j_raw.cost_inr,
            status=j_raw.status,  # type: ignore[arg-type]
            detail=f"adj={forecast.adjustment_pp:+.1f}pp -> final={forecast.final_p * 100:.1f}% ({forecast.direction})",
        )
    )

    # 7. Plain-language explanation (optionally deferred in batch portfolio runs)
    _notify("7/8 Generating plain-language investor summary...")
    t0 = time.perf_counter()
    if skip_explain:
        from agents.explainer import ExplainResult, _deterministic_english_summary
        from core.guardrails import SHORT_DISCLAIMER

        s_en, _b = _deterministic_english_summary(forecast)
        full_s = f"{s_en}\n\n**What could go wrong:**\n- {_b[0]}\n- {_b[1]}\n\n_{SHORT_DISCLAIMER}_"
        exp = ExplainResult(summary_en=full_s, summary_localized=full_s, what_could_go_wrong=_b, status="skipped")
    else:
        exp = generate_explanation(forecast, language=language)
    trace.append(
        TraceStep(
            step="explain",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            model=exp.model,
            tokens_in=exp.tokens_in,
            tokens_out=exp.tokens_out,
            cost_usd=exp.cost_usd,
            cost_inr=exp.cost_inr,
            status=exp.status,  # type: ignore[arg-type]
            detail=f"language={language}",
        )
    )

    # 8. Final guardrails sweep
    _notify("8/8 Applying output guardrails...")
    t0 = time.perf_counter()
    forecast.thesis = sanitize_text(forecast.thesis)
    exp_en = sanitize_text(exp.summary_en)
    exp_loc = sanitize_text(exp.summary_localized)
    trace.append(
        TraceStep(
            step="guardrails",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            status="ok",
            detail="Disclaimer enforced; output sanitized",
        )
    )

    integrity = (
        round(verified_claims_checked / total_claims_checked, 4)
        if total_claims_checked > 0
        else 1.0
    )

    llm_notice: str | None = None
    if not llm_up or any(s.status == "fallback" for s in trace if s.step in ("extract", "debate", "judge")):
        llm_notice = (
            "LLM unavailable or API key not configured — deterministic metrics, 4-stage Gatekeeper, "
            "citation verification, and code-computed momentum prior are active; agent text is in offline fallback mode."
        )

    total_in = sum(s.tokens_in for s in trace)
    total_out = sum(s.tokens_out for s in trace)
    total_usd = round(sum(s.cost_usd for s in trace), 6)
    total_inr = round(sum(s.cost_inr for s in trace), 4)

    return RunResult(
        ticker=ticker,
        quote=quote,
        metrics=metrics,
        documents=all_relevant_docs,
        claims_pool=verified_pool,
        arguments=verified_arguments,
        forecast=forecast,
        dropped_claims=all_dropped,
        citation_integrity=integrity,
        verified_claim_count=verified_claims_checked,
        total_claim_count=total_claims_checked,
        explanation_en=exp_en,
        explanation_localized=exp_loc,
        language=language,
        llm_available=llm_notice is None,
        llm_notice=llm_notice,
        trace=trace,
        total_tokens_in=total_in,
        total_tokens_out=total_out,
        total_cost_usd=total_usd,
        total_cost_inr=total_inr,
    )
