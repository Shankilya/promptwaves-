"""Senior Judge agent: synthesizes Bull/Bear/Quant debate into a bounded probability adjustment."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from agents.extractor import AgentTelemetry, _claims_from_raw_list, format_verified_evidence
from agents.prompts import JUDGE_SYSTEM_PROMPT
from config import JUDGE_MAX_ADJ_PP, RATE_SENSITIVE_SECTORS, UNIVERSE
from core.citations import verify_claims
from core.feed import FeedStore
from core.forecast import combine_forecast, direction_from_probability
from llm.client import call_llm, has_any_llm_key
from models import Argument, Claim, Document, Forecast, MarketMetrics


@dataclass
class JudgeOutput:
    forecast: Forecast
    dropped_reasons: list[Claim]
    telemetry: AgentTelemetry


def _format_debate(arguments: list[Argument]) -> str:
    sections: list[str] = []
    for arg in arguments:
        pts = "\n".join(
            f"  - [{c.passage_id}] {c.text} (quote: \"{c.quote}\")"
            for c in arg.points
        )
        rebs = "\n".join(
            f"  - [Rebuttal {c.passage_id}] {c.text} (quote: \"{c.quote}\")"
            for c in arg.rebuttal
        )
        sections.append(f"### {arg.agent}\nPoints:\n{pts or '  (none)'}\nRebuttals:\n{rebs or '  (none)'}")
    return "\n\n".join(sections)


def _deterministic_judge_fallback(
    ticker: str,
    metrics: MarketMetrics,
    prior_p: float,
    arguments: list[Argument],
    docs: list[Document],
    feed: FeedStore,
    quarantined_docs: list[Document],
) -> JudgeOutput:
    sector = UNIVERSE.get(ticker, "Unknown")
    is_rate_sensitive = sector in RATE_SENSITIVE_SECTORS

    # Gather verified claims already produced by Bull, Bear, Quant
    candidate_reasons: list[Claim] = []
    for arg in arguments:
        for c in arg.points:
            if len(candidate_reasons) < 4:
                candidate_reasons.append(c)

    adj_pp = 0.0
    mind_items = [
        f"A sustained shift in {ticker}'s 4-week excess return vs NIFTY 50 (currently {metrics.rel_ret_4w_pct:+.2f}%).",
        "New verified regulatory filings or two-source corroborated earnings/macro surprises.",
    ]

    # Macro rate sensitivity adjustment if verified regulator/macro news mentions repo rate hike/cut
    macro_verified = [
        d for d in docs if d.status == "verified" and d.ticker is None and d.source_type != "market_data"
    ]
    for mdoc in macro_verified:
        low = f"{mdoc.title} {mdoc.text}".lower()
        if re.search(
            r"(?:raises?|hikes?|hiked|raised)\s+(?:the\s+)?(?:policy\s+)?repo\s+rate|repo\s+rate\s+(?:hike|increase|raised)",
            low,
        ):
            if is_rate_sensitive and mdoc.passages:
                adj_pp -= 4.5
                p0 = mdoc.passages[0]
                candidate_reasons.insert(
                    0,
                    Claim(
                        text=f"Verified RBI rate-hike news creates funding-cost headwinds for {sector}: {p0.text}",
                        passage_id=p0.id,
                        quote=" ".join(p0.text.split()[:25]),
                        stance="bear",
                    ),
                )
            elif mdoc.passages:
                adj_pp -= 1.5
            break
        if re.search(
            r"(?:cuts?|reduced|lowered|slashes?)\s+(?:the\s+)?(?:policy\s+)?repo\s+rate|repo\s+rate\s+(?:cut|reduction|lowered)",
            low,
        ):
            if is_rate_sensitive and mdoc.passages:
                adj_pp += 4.5
                p0 = mdoc.passages[0]
                candidate_reasons.insert(
                    0,
                    Claim(
                        text=f"Verified RBI rate-cut news supports credit margins in {sector}: {p0.text}",
                        passage_id=p0.id,
                        quote=" ".join(p0.text.split()[:25]),
                        stance="bull",
                    ),
                )
            break

    verified_reasons, dropped = verify_claims(
        candidate_reasons[:4], feed, quarantined_docs=quarantined_docs
    )
    thesis = (
        f"Deterministic research synthesis for {ticker} ({sector}): momentum prior is "
        f"{prior_p*100:.1f}% based on 4-week ({metrics.rel_ret_4w_pct:+.2f}%) and 3-month "
        f"({metrics.rel_ret_3m_pct:+.2f}%) excess returns vs NIFTY 50, with {adj_pp:+.1f} pp macro/evidence adjustment."
    )
    forecast = combine_forecast(
        ticker=ticker,
        metrics=metrics,
        prior_p=prior_p,
        raw_adjustment_pp=adj_pp,
        thesis=thesis,
        verified_reasons=verified_reasons,
        what_would_change_my_mind=mind_items,
        confidence_note="Deterministic fallback synthesis (LLM unavailable); grounded strictly in verified passages.",
    )
    return JudgeOutput(
        forecast=forecast,
        dropped_reasons=dropped,
        telemetry=AgentTelemetry(llm_used=False, notice="LLM unavailable — deterministic Judge synthesis used."),
    )


def run_judge(
    *,
    ticker: str,
    metrics: MarketMetrics,
    prior_p: float,
    arguments: list[Argument],
    claims_pool: list[Claim],
    docs: list[Document],
    feed: FeedStore,
    quarantined_docs: list[Document],
) -> JudgeOutput:
    """Run Judge agent to commit to bounded adjustment and verified key reasons."""
    if not has_any_llm_key():
        return _deterministic_judge_fallback(
            ticker, metrics, prior_p, arguments, docs, feed, quarantined_docs
        )

    sector = UNIVERSE.get(ticker, "Unknown")
    rate_note = (
        f"Yes ({sector} is in RATE_SENSITIVE_SECTORS)"
        if sector in RATE_SENSITIVE_SECTORS
        else f"No ({sector})"
    )
    verified_docs = [d for d in docs if d.status == "verified"]
    evidence = format_verified_evidence(verified_docs)
    debate_text = _format_debate(arguments)
    pool_json = json.dumps(
        [{"text": c.text, "passage_id": c.passage_id, "quote": c.quote, "stance": c.stance} for c in claims_pool],
        indent=2,
        ensure_ascii=False,
    )

    user_prompt = (
        f"Target stock: {ticker} (Sector: {sector} | Rate-sensitive: {rate_note})\n"
        f"Code-computed momentum prior probability to beat NIFTY 50 over 4 weeks: {prior_p:.4f} ({prior_p*100:.2f}%)\n"
        f"Allowed adjustment_pp range: [-{JUDGE_MAX_ADJ_PP}, +{JUDGE_MAX_ADJ_PP}]\n\n"
        f"Debate Transcript (verified points):\n{debate_text}\n\n"
        f"Verified Claim Pool:\n{pool_json}\n\n"
        f"{evidence}"
    )

    try:
        resp = call_llm(
            JUDGE_SYSTEM_PROMPT,
            user_prompt,
            tier="strong",
            json_mode=True,
            temperature=0.15,
            max_tokens=1800,
        )
        data = resp.parsed_json or {}
        raw_adj = float(data.get("adjustment_pp", 0.0))
        thesis = str(data.get("thesis") or "").strip()
        raw_reasons = _claims_from_raw_list(data.get("key_reasons") or [])
        mind = [str(x).strip() for x in (data.get("what_would_change_my_mind") or []) if str(x).strip()]
        conf_note = str(data.get("confidence_note") or "").strip()

        verified_reasons, dropped = verify_claims(
            raw_reasons, feed, quarantined_docs=quarantined_docs
        )
        # If LLM omitted valid cited reasons, try keeping adjustment at 0 per spec 6.7
        forecast = combine_forecast(
            ticker=ticker,
            metrics=metrics,
            prior_p=prior_p,
            raw_adjustment_pp=raw_adj,
            thesis=thesis or f"Balanced evidence around {prior_p*100:.1f}% prior for {ticker}.",
            verified_reasons=verified_reasons,
            what_would_change_my_mind=mind or [
                "Quarterly earnings surprise or verified guidance revision.",
                "Sharp shift in NIFTY 50 macro/interest-rate trajectory.",
            ],
            confidence_note=conf_note,
        )
        return JudgeOutput(
            forecast=forecast,
            dropped_reasons=dropped,
            telemetry=AgentTelemetry(
                model=resp.model,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                cost_usd=resp.cost_usd,
                cost_inr=resp.cost_inr,
                llm_used=True,
            ),
        )
    except Exception:
        return _deterministic_judge_fallback(
            ticker, metrics, prior_p, arguments, docs, feed, quarantined_docs
        )
