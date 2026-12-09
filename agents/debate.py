"""Parallel multi-agent debate (Bull, Bear, Quant) with Round 2 rebuttals."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from agents.extractor import AgentTelemetry, _claims_from_raw_list, format_verified_evidence
from agents.prompts import (
    BEAR_SYSTEM_PROMPT,
    BULL_SYSTEM_PROMPT,
    QUANT_SYSTEM_PROMPT,
    REBUTTAL_SYSTEM_PROMPT,
)
from llm.client import LLMUnavailableError, call_llm, has_any_llm_key
from models import Argument, Claim, Document


def _claims_pool_json(claims: list[Claim]) -> str:
    return json.dumps(
        [
            {
                "text": c.text,
                "passage_id": c.passage_id,
                "quote": c.quote,
                "stance": c.stance,
            }
            for c in claims
        ],
        indent=2,
        ensure_ascii=False,
    )


def _fallback_round1(agent_name: str, claims_pool: list[Claim], docs: list[Document]) -> Argument:
    if agent_name == "Quant":
        m_docs = [d for d in docs if d.status == "verified" and d.source_type == "market_data"]
        pts: list[Claim] = []
        for d in m_docs:
            for p in d.passages[:4]:
                pts.append(
                    Claim(
                        text=p.text,
                        passage_id=p.id,
                        quote=" ".join(p.text.split()[:25]),
                        stance="neutral",
                    )
                )
        return Argument(agent="Quant", points=pts[:4])

    target_stance = "bull" if agent_name == "Bull" else "bear"
    matched = [c for c in claims_pool if c.stance == target_stance]
    if not matched:
        matched = [c for c in claims_pool if c.stance == "neutral"]
    return Argument(
        agent=agent_name,
        points=[c.model_copy(update={"stance": target_stance}) for c in matched[:3]],
    )


def _run_round1_agent(
    agent_name: str,
    ticker: str,
    docs: list[Document],
    claims_pool: list[Claim],
) -> tuple[Argument, AgentTelemetry]:
    if not has_any_llm_key():
        return _fallback_round1(agent_name, claims_pool, docs), AgentTelemetry(llm_used=False)

    if agent_name == "Quant":
        evidence = format_verified_evidence(docs, only_market_data=True)
        sys_prompt = QUANT_SYSTEM_PROMPT
        stance = "neutral"
        pool_text = ""
    else:
        evidence = format_verified_evidence(docs, only_market_data=False)
        sys_prompt = BULL_SYSTEM_PROMPT if agent_name == "Bull" else BEAR_SYSTEM_PROMPT
        stance = "bull" if agent_name == "Bull" else "bear"
        pool_text = f"\nExtracted claims pool:\n{_claims_pool_json(claims_pool)}\n"

    user_prompt = (
        f"Target stock: {ticker}\n"
        f"{pool_text}\n"
        f"{evidence}"
    )

    try:
        resp = call_llm(
            sys_prompt,
            user_prompt,
            tier="strong",
            json_mode=True,
            temperature=0.25,
            max_tokens=1500,
        )
        pts = _claims_from_raw_list((resp.parsed_json or {}).get("points") or [], default_stance=stance)[:5]
        if not pts:
            return _fallback_round1(agent_name, claims_pool, docs), AgentTelemetry(llm_used=False)
        return Argument(agent=agent_name, points=pts), AgentTelemetry(
            model=resp.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            cost_usd=resp.cost_usd,
            cost_inr=resp.cost_inr,
            llm_used=True,
        )
    except LLMUnavailableError:
        return _fallback_round1(agent_name, claims_pool, docs), AgentTelemetry(llm_used=False)
    except Exception:
        return _fallback_round1(agent_name, claims_pool, docs), AgentTelemetry(llm_used=False)


def _fallback_rebuttal(agent_name: str, docs: list[Document]) -> list[Claim]:
    verified = [d for d in docs if d.status == "verified"]
    if agent_name == "Quant":
        verified = [d for d in verified if d.source_type == "market_data"]
    rebuttals: list[Claim] = []
    for d in verified:
        for p in d.passages:
            if len(rebuttals) >= 2:
                return rebuttals
            rebuttals.append(
                Claim(
                    text=p.text,
                    passage_id=p.id,
                    quote=" ".join(p.text.split()[:22]),
                    stance="neutral" if agent_name == "Quant" else agent_name.lower(),  # type: ignore[arg-type]
                )
            )
    return rebuttals


def _run_round2_rebuttal(
    arg: Argument,
    opposing_args: list[Argument],
    ticker: str,
    docs: list[Document],
) -> tuple[list[Claim], AgentTelemetry]:
    if not has_any_llm_key():
        return _fallback_rebuttal(arg.agent, docs), AgentTelemetry(llm_used=False)

    only_md = arg.agent == "Quant"
    evidence = format_verified_evidence(docs, only_market_data=only_md)
    opp_summary = "\n".join(
        f"[{o.agent}] " + " | ".join(f"{c.text} [{c.passage_id}]" for c in o.points)
        for o in opposing_args
        if o.points
    )
    user_prompt = (
        f"You are the {arg.agent} analyst for {ticker}.\n"
        f"Opposing arguments to rebut:\n{opp_summary}\n\n"
        f"{evidence}"
    )

    stance = "neutral" if arg.agent == "Quant" else arg.agent.lower()
    try:
        resp = call_llm(
            REBUTTAL_SYSTEM_PROMPT,
            user_prompt,
            tier="strong",
            json_mode=True,
            temperature=0.25,
            max_tokens=1100,
        )
        rebuttals = _claims_from_raw_list(
            (resp.parsed_json or {}).get("rebuttal") or [], default_stance=stance
        )[:2]
        if not rebuttals:
            rebuttals = _fallback_rebuttal(arg.agent, docs)
        return rebuttals, AgentTelemetry(
            model=resp.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            cost_usd=resp.cost_usd,
            cost_inr=resp.cost_inr,
            llm_used=True,
        )
    except Exception:
        return _fallback_rebuttal(arg.agent, docs), AgentTelemetry(llm_used=False)


def _merge_telemetry(items: list[AgentTelemetry]) -> AgentTelemetry:
    models = sorted({t.model for t in items if t.model})
    return AgentTelemetry(
        model=", ".join(models) if models else None,
        tokens_in=sum(t.tokens_in for t in items),
        tokens_out=sum(t.tokens_out for t in items),
        cost_usd=round(sum(t.cost_usd for t in items), 6),
        cost_inr=round(sum(t.cost_inr for t in items), 4),
        llm_used=any(t.llm_used for t in items),
    )


def run_debate(
    ticker: str,
    docs: list[Document],
    claims_pool: list[Claim],
) -> tuple[list[Argument], AgentTelemetry, AgentTelemetry]:
    """Run Round 1 (Bull, Bear, Quant in parallel) then Round 2 rebuttals in parallel."""
    agents = ["Bull", "Bear", "Quant"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        r1_results = list(
            pool.map(lambda a: _run_round1_agent(a, ticker, docs, claims_pool), agents)
        )

    args_r1 = [res[0] for res in r1_results]
    r1_tel = _merge_telemetry([res[1] for res in r1_results])

    with ThreadPoolExecutor(max_workers=3) as pool:
        r2_results = list(
            pool.map(
                lambda idx: _run_round2_rebuttal(
                    args_r1[idx],
                    [a for j, a in enumerate(args_r1) if j != idx],
                    ticker,
                    docs,
                ),
                range(len(args_r1)),
            )
        )

    final_args: list[Argument] = []
    r2_tels: list[AgentTelemetry] = []
    for idx, arg in enumerate(args_r1):
        reb_claims, tel = r2_results[idx]
        final_args.append(arg.model_copy(update={"rebuttal": reb_claims}))
        r2_tels.append(tel)

    return final_args, r1_tel, _merge_telemetry(r2_tels)
