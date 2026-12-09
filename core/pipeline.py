"""Full research pipeline orchestration with step-by-step trace and cost telemetry."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from agents.debate import run_debate
from agents.explainer import generate_explanation
from agents.extractor import AgentTelemetry, extract_claims
from agents.judge import run_judge
from core.citations import compute_citation_integrity, verify_claims
from core.feed import FeedStore, get_feed_store
from core.forecast import compute_momentum_prior, log_forecast
from core.gatekeeper import run_gatekeeper
from core.guardrails import apply_guardrails_to_forecast
from data.market import build_metric_document, compute_metrics, get_live_quote
from data.news import fetch_company_news, fetch_macro_news
from llm.client import has_any_llm_key
from models import Argument, Claim, RunResult, TraceStep


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


def _trace_from_telemetry(
    step: str,
    duration_ms: float,
    tel: AgentTelemetry,
    detail: str = "",
) -> TraceStep:
    return TraceStep(
        step=step,
        duration_ms=duration_ms,
        model=tel.model,
        tokens_in=tel.tokens_in,
        tokens_out=tel.tokens_out,
        cost_usd=tel.cost_usd,
        cost_inr=tel.cost_inr,
        status="ok" if (tel.llm_used or not tel.notice) else "fallback",
        detail=detail or (tel.notice or ""),
    )


def run_analysis(
    ticker: str,
    *,
    feed: FeedStore | None = None,
    refresh_feed: bool = True,
    log_to_file: bool = True,
    use_llm: bool = True,
) -> RunResult:
    """Execute the full end-to-end Signal Desk pipeline for a ticker."""
    store = feed or get_feed_store()
    trace: list[TraceStep] = []

    # 1 & 2. Fetch live market data + news (or reuse current feed for Shock Console re-runs)
    t0 = time.perf_counter()
    if refresh_feed:
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_quote = pool.submit(get_live_quote, ticker)
            f_metrics = pool.submit(compute_metrics, ticker)
            f_cnews = pool.submit(fetch_company_news, ticker)
            f_mnews = pool.submit(fetch_macro_news)

            quote = f_quote.result()
            metrics = f_metrics.result()
            cnews = f_cnews.result()
            mnews = f_mnews.result()

        store.clear_ticker(ticker, include_macro=True)
        metric_doc = build_metric_document(metrics, store)
        for item in cnews:
            store.add_document(
                title=item["title"],
                text=item["text"],
                source_name=item["source_name"],
                source_type=item["source_type"],
                ticker=ticker,
                url=item["url"],
                published_at=item["published_at"],
                trust_tier=item["trust_tier"],
                status="unverified",
            )
        for item in mnews:
            store.add_document(
                title=item["title"],
                text=item["text"],
                source_name=item["source_name"],
                source_type=item["source_type"],
                ticker=None,
                url=item["url"],
                published_at=item["published_at"],
                trust_tier=item["trust_tier"],
                status="unverified",
            )
        trace.append(
            TraceStep(
                step="fetch_live_data",
                duration_ms=_ms_since(t0),
                status="ok",
                detail=f"Quote ₹{quote.price:,.2f} + {len(cnews)} company & {len(mnews)} macro docs",
            )
        )
    else:
        quote = get_live_quote(ticker)
        metrics = compute_metrics(ticker)
        existing_md = [
            d
            for d in store.list_documents(ticker=ticker, include_macro=False)
            if d.source_type == "market_data"
        ]
        metric_doc = existing_md[0] if existing_md else build_metric_document(metrics, store)
        trace.append(
            TraceStep(
                step="reuse_feed",
                duration_ms=_ms_since(t0),
                status="ok",
                detail="Reused active feed (Shock Console mode)",
            )
        )

    # 3. 4-stage Gatekeeper
    t_gk = time.perf_counter()
    docs = store.list_documents(ticker=ticker, include_macro=True)
    _, gk_tel = run_gatekeeper(docs, use_llm=use_llm)
    quarantined_docs = [d for d in docs if d.status == "quarantined"]
    verified_docs = [d for d in docs if d.status == "verified"]
    trace.append(
        TraceStep(
            step="gatekeeper",
            duration_ms=_ms_since(t_gk),
            model=str(gk_tel["model"]) if gk_tel.get("model") else None,
            tokens_in=int(gk_tel.get("tokens_in") or 0),
            tokens_out=int(gk_tel.get("tokens_out") or 0),
            cost_usd=float(gk_tel.get("cost_usd") or 0.0),
            cost_inr=float(gk_tel.get("cost_inr") or 0.0),
            status="ok",
            detail=(
                f"verified={len(verified_docs)}, "
                f"unverified={sum(1 for d in docs if d.status == 'unverified')}, "
                f"quarantined={len(quarantined_docs)}"
            ),
        )
    )

    # 4. Evidence extractor + verify extracted pool
    t_ext = time.perf_counter()
    raw_pool, ext_tel = extract_claims(ticker, docs)
    verified_pool, dropped_pool = verify_claims(
        raw_pool, store, quarantined_docs=quarantined_docs
    )
    trace.append(
        _trace_from_telemetry(
            "extract_claims",
            _ms_since(t_ext),
            ext_tel,
            detail=f"{len(verified_pool)}/{len(raw_pool)} claims verified",
        )
    )

    # 5. Debate (Round 1 parallel + Round 2 rebuttal parallel)
    t_deb = time.perf_counter()
    raw_args, r1_tel, r2_tel = run_debate(ticker, docs, verified_pool)
    trace.append(
        _trace_from_telemetry(
            "debate_round_1",
            round(_ms_since(t_deb) * 0.6, 2),
            r1_tel,
            detail="Bull / Bear / Quant",
        )
    )
    trace.append(
        _trace_from_telemetry(
            "debate_round_2",
            round(_ms_since(t_deb) * 0.4, 2),
            r2_tel,
            detail="Rebuttals",
        )
    )

    # Verify all debate claims deterministically
    t_ver = time.perf_counter()
    verified_args: list[Argument] = []
    dropped_claims: list[Claim] = list(dropped_pool)
    total_claims = len(raw_pool)
    verified_claims_count = len(verified_pool)

    for arg in raw_args:
        req_md = arg.agent == "Quant"
        v_pts, d_pts = verify_claims(
            arg.points,
            store,
            quarantined_docs=quarantined_docs,
            require_market_data=req_md,
        )
        v_reb, d_reb = verify_claims(
            arg.rebuttal,
            store,
            quarantined_docs=quarantined_docs,
            require_market_data=req_md,
        )
        verified_args.append(Argument(agent=arg.agent, points=v_pts, rebuttal=v_reb))
        dropped_claims.extend(d_pts)
        dropped_claims.extend(d_reb)
        total_claims += len(arg.points) + len(arg.rebuttal)
        verified_claims_count += len(v_pts) + len(v_reb)
    ver_ms = _ms_since(t_ver)

    # 6. Momentum prior (code-only)
    t_pri = time.perf_counter()
    prior_p = compute_momentum_prior(metrics)
    trace.append(
        TraceStep(
            step="momentum_prior",
            duration_ms=_ms_since(t_pri),
            status="ok",
            detail=f"prior_p={prior_p:.4f}",
        )
    )

    # 7. Judge synthesis + verify judge reasons
    t_jdg = time.perf_counter()
    judge_out = run_judge(
        ticker=ticker,
        metrics=metrics,
        prior_p=prior_p,
        arguments=verified_args,
        claims_pool=verified_pool,
        docs=docs,
        feed=store,
        quarantined_docs=quarantined_docs,
    )
    dropped_claims.extend(judge_out.dropped_reasons)
    total_claims += len(judge_out.forecast.key_reasons) + len(judge_out.dropped_reasons)
    verified_claims_count += len(judge_out.forecast.key_reasons)
    trace.append(
        _trace_from_telemetry(
            "judge",
            _ms_since(t_jdg),
            judge_out.telemetry,
            detail=f"adj={judge_out.forecast.adjustment_pp:+.1f}pp -> final={judge_out.forecast.final_p*100:.1f}%",
        )
    )

    integrity = compute_citation_integrity(verified_claims_count, total_claims)
    trace.append(
        TraceStep(
            step="verify_citations",
            duration_ms=ver_ms,
            status="ok",
            detail=f"{verified_claims_count}/{total_claims} verified ({integrity*100:.1f}%)",
        )
    )

    # 8. Guardrails on Forecast
    safe_forecast = apply_guardrails_to_forecast(judge_out.forecast)

    # 9. Explainer + Guardrails
    t_exp = time.perf_counter()
    explanation, exp_tel = generate_explanation(safe_forecast, metrics)
    trace.append(
        _trace_from_telemetry(
            "explainer",
            _ms_since(t_exp),
            exp_tel,
            detail="Plain-language summary (EN)",
        )
    )

    # 10. Log forecast
    if log_to_file:
        log_forecast(safe_forecast)

    llm_ok = (
        has_any_llm_key()
        and use_llm
        and any(t.model is not None for t in trace if t.step in ("judge", "debate_round_1", "extract_claims"))
    )
    llm_notice = None
    if not llm_ok:
        llm_notice = (
            "LLM unavailable (no API key configured or provider unreachable) — "
            "showing deterministic metrics, Gatekeeper, momentum prior, and verified fallback synthesis."
        )

    return RunResult(
        ticker=ticker,
        quote=quote,
        metrics=metrics,
        metric_doc_id=metric_doc.id,
        documents=docs,
        claims_pool=verified_pool,
        arguments=verified_args,
        forecast=safe_forecast,
        dropped_claims=dropped_claims,
        citation_integrity=integrity,
        verified_claim_count=verified_claims_count,
        total_claim_count=total_claims,
        explanation=explanation,
        explanation_lang="en",
        llm_available=llm_ok,
        llm_notice=llm_notice,
        trace=trace,
    )
