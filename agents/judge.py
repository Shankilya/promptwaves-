"""Judge agent: synthesizes debate + momentum prior into a calibrated, cited forecast."""

from __future__ import annotations

from dataclasses import dataclass

import config
from agents.prompts import JUDGE_SYSTEM
from core.guardrails import sanitize_text
from llm.client import call_llm_json, has_any_llm_key
from models import Argument, Claim, Document


@dataclass
class JudgeRawOutput:
    adjustment_pp: float
    thesis: str
    key_reasons: list[Claim]
    what_would_change_my_mind: list[str]
    confidence_note: str
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    status: str = "ok"


def _deterministic_judge_fallback(
    ticker: str,
    prior_p: float,
    verified_claims: list[Claim],
) -> JudgeRawOutput:
    reasons = verified_claims[:3]
    return JudgeRawOutput(
        adjustment_pp=0.0,
        thesis=(
            f"LLM unavailable — showing code-computed momentum prior ({prior_p * 100:.1f}%) for {ticker} "
            "relative to NIFTY 50 over the next 20 trading days, grounded in verified live market metrics."
        ),
        key_reasons=reasons,
        what_would_change_my_mind=[
            "Verified earnings or exchange filing surprise changing relative momentum vs NIFTY 50.",
            "Corroborated RBI policy or sector-specific macro shock.",
        ],
        confidence_note="Deterministic momentum-prior mode (no LLM adjustment applied).",
        status="fallback",
    )


def run_judge(
    *,
    ticker: str,
    prior_p: float,
    arguments: list[Argument],
    verified_docs: list[Document],
    verified_claims: list[Claim],
) -> JudgeRawOutput:
    """Invoke Judge agent to output a bounded adjustment_pp in [-15, +15] with cited reasons."""
    if not has_any_llm_key():
        return _deterministic_judge_fallback(ticker, prior_p, verified_claims)

    sector = config.SECTORS.get(ticker, "Unknown")
    rate_sensitive = sector in config.RATE_SENSITIVE_SECTORS

    arg_lines: list[str] = []
    for arg in arguments:
        arg_lines.append(f"=== {arg.agent} Round 1 ===")
        for c in arg.points:
            arg_lines.append(f"- [{c.passage_id}] {c.text}")
        if arg.rebuttal:
            arg_lines.append(f"=== {arg.agent} Rebuttal ===")
            for c in arg.rebuttal:
                arg_lines.append(f"- [{c.passage_id}] {c.text}")

    passage_lines: list[str] = []
    for d in verified_docs[:12]:
        scope = "MACRO" if d.ticker is None else d.ticker
        passage_lines.append(f"[{d.id}] ({d.source_type}, {d.source_name}, {scope})")
        for p in d.passages:
            passage_lines.append(f"  {p.id}: {p.text}")

    evidence_blob = "\n".join(arg_lines) + "\n\nVERIFIED PASSAGES:\n" + "\n".join(passage_lines)
    user_prompt = (
        f"Ticker: {ticker} | Sector: {sector} | Rate-sensitive sector: {rate_sensitive}\n"
        f"Momentum prior_p (4-week NIFTY 50 outperformance): {prior_p * 100:.2f}%\n"
        f"<verified_evidence>\n{evidence_blob}\n</verified_evidence>"
    )
    res = call_llm_json(
        tier="strong",
        system_prompt=JUDGE_SYSTEM,
        user_prompt=user_prompt,
        evidence=evidence_blob,
        temperature=0.1,
        max_tokens=1400,
    )
    if not res.ok or not res.data:
        return _deterministic_judge_fallback(ticker, prior_p, verified_claims)

    d = res.data
    try:
        adj = float(d.get("adjustment_pp", 0.0))
    except Exception:
        adj = 0.0
    adj = max(config.JUDGE_ADJ_MIN_PP, min(config.JUDGE_ADJ_MAX_PP, adj))

    raw_reasons = d.get("key_reasons") or []
    reasons: list[Claim] = []
    for item in raw_reasons[:5]:
        if not isinstance(item, dict):
            continue
        stance = str(item.get("stance", "neutral")).lower()
        if stance not in ("bull", "bear", "neutral"):
            stance = "neutral"
        reasons.append(
            Claim(
                text=sanitize_text(str(item.get("text", "")).strip()),
                passage_id=str(item.get("passage_id", "")).strip(),
                quote=str(item.get("quote", "")).strip(),
                stance=stance,  # type: ignore[arg-type]
            )
        )

    wwcmm = [
        sanitize_text(str(x).strip())
        for x in (d.get("what_would_change_my_mind") or [])
        if str(x).strip()
    ][:3]
    if not wwcmm:
        wwcmm = [
            "New corroborated exchange filings or quarterly results.",
            "Material shift in RBI policy or relative momentum vs NIFTY 50.",
        ]

    thesis = sanitize_text(str(d.get("thesis", "")).strip())
    conf = sanitize_text(str(d.get("confidence_note", "")).strip())

    return JudgeRawOutput(
        adjustment_pp=adj,
        thesis=thesis,
        key_reasons=reasons,
        what_would_change_my_mind=wwcmm,
        confidence_note=conf,
        model=res.model,
        tokens_in=res.tokens_in,
        tokens_out=res.tokens_out,
        cost_usd=res.cost_usd,
        cost_inr=res.cost_inr,
        status="cached" if res.cached else "ok",
    )
