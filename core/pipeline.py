"""Orchestrates one analysis run and records a trace.

fetch -> feed -> gatekeeper -> extract -> debate -> prior -> judge -> verify -> explain -> guardrails
Every step is wrapped: an LLM failure degrades to deterministic output, never a crash.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime
from typing import Callable, Iterator

import config
from agents import debate as debate_mod
from agents import explainer, extractor
from agents import judge as judge_mod
from agents.classifier import LLMClassifier
from agents.common import AgentContext, build_context
from core import citations, forecast, guardrails
from core.feed import FeedStore
from core.gatekeeper import screen_all, summary
from data import market, news
from llm.client import CallMeta, LLMClient, get_client
from models import Argument, Claim, Forecast, Metrics, RunResult, TraceStep

Progress = Callable[[str], None]


class Tracer:
    def __init__(self) -> None:
        self.steps: list[TraceStep] = []

    @contextmanager
    def step(self, name: str, calls: list[CallMeta] | None = None) -> Iterator[TraceStep]:
        t0 = time.time()
        n0 = len(calls) if calls is not None else 0
        ts = TraceStep(step=name)
        try:
            yield ts
        except Exception as e:  # noqa: BLE001
            ts.status, ts.note = "error", f"{type(e).__name__}: {str(e)[:120]}"
        ts.ms = int((time.time() - t0) * 1000)
        if calls is not None:
            new = calls[n0:]
            ts.llm_calls = len(new)
            ts.cached_calls = sum(c.cached for c in new)
            ts.tokens_in = sum(c.tokens_in for c in new)
            ts.tokens_out = sum(c.tokens_out for c in new)
            ts.cost_usd = sum(c.cost_usd for c in new)
            ts.cost_inr = ts.cost_usd * config.USD_INR
            models = sorted({c.model for c in new if c.model})
            ts.model = ", ".join(models)
            ts.provider = ", ".join(sorted({c.provider for c in new if c.ok}))
            if new and not any(c.ok for c in new) and ts.status == "ok":
                ts.status, ts.note = "fallback", (new[-1].error or "LLM unavailable")
        self.steps.append(ts)


def ensure_live(fs: FeedStore, ticker: str) -> None:
    """Make sure the feed holds live metrics + news for ticker and macro news."""
    have = {(d.ticker, d.source_type == "market_data") for d in fs.docs.values()}
    if (ticker, True) not in have:
        fs.add(market.metrics_to_document(market.compute_metrics(ticker)))
    if not any(d.ticker == ticker and d.source_type != "market_data" for d in fs.docs.values()):
        fs.add_many(news.get_company_news(ticker))
    if not any(d.ticker is None for d in fs.docs.values()):
        fs.add_many(news.get_macro_news())


def _allowed_numbers(ctx: AgentContext, prior: float, final: float, adj: float) -> set[float]:
    allowed: set[float] = set()
    for _, p in ctx.passages:
        allowed |= citations.numbers(p.text)
    for v in (prior, final):
        allowed |= {round(v * 100, 4), float(round(v * 100)), round(v * 100, 1), round(100 - v * 100, 1),
                    float(round(100 - v * 100))}
    allowed |= {abs(round(adj, 1)), float(abs(round(adj))), 100.0, 50.0, 4.0, 20.0, 15.0}
    return allowed


def run_analysis(ticker: str, fs: FeedStore, llm: LLMClient | None = None,
                 progress: Progress | None = None, log: bool = True,
                 classifier: LLMClassifier | None = None, new_doc_ids: list[str] | None = None,
                 metrics_override: Metrics | None = None) -> RunResult:
    """new_doc_ids: documents just added (Shock Console) the judge must explain.
    metrics_override: reuse the before-run market snapshot so a shock diff isolates the shock."""
    llm = llm or get_client()
    say = progress or (lambda s: None)
    tr = Tracer()
    t_start = time.time()
    notices: list[str] = []
    calls: list[CallMeta] = []
    metrics = None
    quote = None
    bench_q = None
    gsum: dict[str, int] = {}
    prior, detail = 0.5, {"z4": 0.0, "z12": 0.0}
    reasons: list[Claim] = []
    changed: list[Claim] = []
    final, adj, direction = 0.5, 0.0, "neutral"
    conf = ""

    say("Fetching live price, metrics and news")
    with tr.step("fetch") as s:
        try:
            quote = market.get_live_quote(ticker)
        except Exception as e:  # noqa: BLE001
            notices.append(f"Live quote unavailable: {e}")
        metrics = (Metrics.model_validate(metrics_override.model_dump()) if metrics_override is not None
                   else market.compute_metrics(ticker))
        try:
            bench_q = market.get_live_quote(config.BENCHMARK)
        except Exception:  # noqa: BLE001
            pass
        ensure_live(fs, ticker)
        if metrics.stale:
            notices.append(f"⚠ market data as of {market.fmt_ist(metrics.fetched_at)} (live fetch failed)")
        s.note = f"{len(fs.docs)} docs in feed"
    if metrics is None:
        raise RuntimeError(f"Market data for {ticker} is unavailable right now (no live data and no snapshot).")

    say("Gatekeeper screening every document")
    docs = list(fs.docs.values())
    if classifier is None and llm.available:
        classifier = LLMClassifier(llm)
    with tr.step("gatekeeper", calls) as s:
        docs = list(fs.docs.values())
        n_before = len(classifier.calls) if classifier else 0
        screen_all(docs, classifier=classifier)
        if classifier:
            calls.extend(classifier.calls[n_before:])
        gsum = summary(docs)
        s.note = f"{gsum['verified']} verified · {gsum['unverified']} unverified · {gsum['quarantined']} quarantined"

    ctx: AgentContext = build_context(ticker, docs)
    ctx.calls = calls
    # Claims may only cite this stock's own documents or market-wide ones (plus every quarantined doc for the
    # echo check): a verified passage about another stock is not evidence for this one.
    scoped = [d for d in docs if d.ticker in (ticker, None) or d.status == "quarantined"]
    verify = lambda cl: citations.verify_claims(cl, scoped)  # noqa: E731
    all_dropped: list[dict] = []
    total = kept_n = 0

    def keep(agent: str, cl: list[Claim]) -> list[Claim]:
        nonlocal total, kept_n
        k, d = verify(cl)
        total += len(cl)
        kept_n += len(k)
        all_dropped.extend({"agent": agent, "claim": c.model_dump()} for c in d)
        return k

    if not llm.available:
        notices.append("LLM unavailable (no API key configured): showing deterministic metrics, gatekeeper and "
                       "momentum prior only.")

    say("Extracting cited claims")
    pool: list[Claim] = []
    with tr.step("extract", calls) as s:
        if llm.available:
            try:
                pool = keep("extractor", extractor.extract(ctx, llm))
            except Exception as e:  # noqa: BLE001 - fall through to deterministic claims
                s.note = f"extractor error: {type(e).__name__}"
        if not pool:
            pool = keep("extractor (deterministic)", extractor.metric_claims(ctx, metrics))
            if llm.available:
                s.status = "fallback"
        s.note = f"{len(pool)} verified claims"

    say("Bull, Bear and Quant debate (2 rounds)")
    args: dict[str, Argument] = {}
    with tr.step("debate", calls) as s:
        if llm.available:
            try:
                args = debate_mod.run_debate(ctx, pool, llm, keep)
                for name, a in args.items():
                    a.rebuttal = keep(f"{name} rebuttal", a.rebuttal)
            except Exception:  # noqa: BLE001 - fall through to the deterministic quant view
                args = {}
        # An agent whose LLM call failed (rate limits) still gets a column: the already-verified pool claims for
        # its side, labelled as such. Nothing new is generated, so nothing new needs checking.
        for role in ("bull", "bear"):
            a = args.get(role)
            side = [c for c in pool if c.stance == role][:3]
            if a is not None and not a.points and side:
                a.points, a.fallback = side, True
        if not args or not any(a.points for a in args.values()):
            args = {"quant": Argument(agent="quant", points=[c for c in pool if c.passage_id.split(":")[0] in
                                                             {d.id for d, _ in ctx.metric_passages}])}
            s.status = "fallback" if llm.available else "skipped"
        s.note = " · ".join(f"{k}: {len(a.points)}+{len(a.rebuttal)}" for k, a in args.items())

    say("Computing momentum prior")
    with tr.step("prior") as s:
        prior, detail = forecast.momentum_prior(metrics)
        s.note = f"prior {prior:.3f} (z4 {detail['z4']:+.2f}, z12 {detail['z12']:+.2f})"

    say("Judge weighing the debate")
    jo = judge_mod.JudgeOutput()
    with tr.step("judge", calls) as s:
        if llm.available:
            in_ctx = {p.id for _, p in ctx.passages}
            new_pids = [p.id for d in docs if d.id in set(new_doc_ids or []) and d.status == "verified"
                        for p in d.passages if p.id in in_ctx]
            jo = judge_mod.judge(ctx, prior, args, pool, llm, new_passage_ids=new_pids)
        if not jo.ok:
            s.status = "fallback" if llm.available else "skipped"

    say("Verifying every citation")
    with tr.step("verify") as s:
        reasons = keep("judge", jo.key_reasons)
        changed = keep("judge: what changed", jo.what_changed)
        final, adj, direction = forecast.combine(prior, jo.adjustment_pp, len(reasons))
        if jo.ok and jo.adjustment_pp and not reasons:
            notices.append("Judge adjustment set to 0: none of its reasons survived citation checks.")
        # LLM free text may only use numbers that exist in the evidence or in the code-computed forecast.
        allowed = _allowed_numbers(ctx, prior, final, adj)
        jo.thesis, n1 = citations.strip_unsupported(jo.thesis, allowed)
        jo.confidence_note, n2 = citations.strip_unsupported(jo.confidence_note, allowed)
        wwcm = [x for x in jo.what_would_change_my_mind if not citations.unsupported_numbers(x, allowed)]
        n3 = len(jo.what_would_change_my_mind) - len(wwcm)
        jo.what_would_change_my_mind = wwcm
        if n1 + n2 + n3:
            notices.append(f"Removed {n1 + n2 + n3} judge sentence(s) with numbers not found in the evidence.")
        s.note = f"{kept_n}/{total} claims verified"

    thesis = jo.thesis or ("Momentum prior only: no LLM judgement available." if not llm.available
                           else "The judge did not return a usable thesis; showing the momentum prior.")
    f = Forecast(
        ticker=ticker, horizon_days=config.HORIZON_DAYS, benchmark=config.BENCHMARK, prior_p=prior,
        adjustment_pp=adj, final_p=final, direction=direction, thesis=thesis, key_reasons=reasons,
        what_would_change_my_mind=jo.what_would_change_my_mind,
        created_at=datetime.now(config.IST), price_at_forecast=quote.price if quote else None,
        benchmark_at_forecast=bench_q.price if bench_q else None,
    )

    say("Writing the plain-language explanation")
    summary_text, wrong = explainer.fallback_summary(f, reasons), explainer.fallback_risks()
    with tr.step("explain", calls) as s:
        if llm.available:
            summary_text, wrong = explainer.explain(ctx, f, reasons, llm)
            if explainer.has_unsupported_numbers(summary_text, wrong, f, reasons):
                summary_text, wrong = explainer.fallback_summary(f, reasons), explainer.fallback_risks()
                s.status, s.note = "fallback", "LLM summary used numbers not in the forecast/evidence"
        else:
            s.status = "skipped"

    say("Applying guardrails")
    rewrites: list[str] = []
    with tr.step("guardrails") as s:
        def g(t: str) -> str:
            out, hits = guardrails.clean(t)
            rewrites.extend(hits)
            return out
        f.thesis = g(f.thesis)
        f.what_would_change_my_mind = [g(x) for x in f.what_would_change_my_mind]
        for c in pool + f.key_reasons + [c for a in args.values() for c in a.points + a.rebuttal]:
            c.text = g(c.text)
        summary_text = g(summary_text)
        wrong = [g(x) for x in wrong]
        conf = g(jo.confidence_note)
        for c in changed:
            c.text = g(c.text)
        s.note = f"{len(rewrites)} phrase(s) rewritten"

    if log:
        forecast.log_forecast(f)

    return RunResult(
        ticker=ticker, forecast=f, prior_detail=detail, claims=pool, arguments=args, dropped=all_dropped,
        total_claims=total, kept_claims=kept_n, citation_integrity=citations.integrity(kept_n, total),
        summary=summary_text, what_could_go_wrong=wrong, confidence_note=conf, guardrail_rewrites=rewrites,
        gate_summary=gsum, llm_available=llm.available, notices=notices, trace=tr.steps,
        total_ms=int((time.time() - t_start) * 1000), created_at=datetime.now(config.IST),
        metrics=metrics, new_doc_ids=list(new_doc_ids or []), what_changed=changed,
    )
