"""Multi-agent debate: Bull, Bear, and Quant (Round 1 parallel + Round 2 rebuttals)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from agents.prompts import BEAR_SYSTEM, BULL_SYSTEM, QUANT_SYSTEM, REBUTTAL_SYSTEM
from core.guardrails import sanitize_text
from llm.client import call_llm_json, has_any_llm_key
from models import Argument, Claim, Document


@dataclass
class DebateResult:
    arguments: list[Argument]
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    status: str = "ok"


def _parse_claims_list(items: object, default_stance: str) -> list[Claim]:
    if not isinstance(items, list):
        return []
    out: list[Claim] = []
    for item in items[:5]:
        if not isinstance(item, dict):
            continue
        stance = str(item.get("stance", default_stance)).lower()
        if stance not in ("bull", "bear", "neutral"):
            stance = default_stance
        out.append(
            Claim(
                text=sanitize_text(str(item.get("text", "")).strip()),
                passage_id=str(item.get("passage_id", "")).strip(),
                quote=str(item.get("quote", "")).strip(),
                stance=stance,  # type: ignore[arg-type]
            )
        )
    return out


def _format_evidence(docs: list[Document], claims: list[Claim]) -> str:
    if claims:
        lines: list[str] = ["VERIFIED CLAIM POOL (use exact passage_id and verbatim quote substring):"]
        for c in claims[:12]:
            lines.append(f"- ({c.stance}) [{c.passage_id}] {c.text} | quote: \"{c.quote}\"")
        return "\n".join(lines)
    lines = ["PASSAGES:"]
    for d in docs[:5]:
        lines.append(f"[{d.id}] {d.source_name}")
        for p in d.passages[:4]:
            lines.append(f"  {p.id}: {p.text}")
    return "\n".join(lines)


def _deterministic_debate(verified_docs: list[Document], verified_claims: list[Claim]) -> list[Argument]:
    metric_claims = [c for c in verified_claims if c.passage_id.startswith("D1:")]
    bull_pts = [c for c in verified_claims if c.stance == "bull"][:4]
    bear_pts = [c for c in verified_claims if c.stance == "bear"][:4]
    neutral_pts = [c for c in verified_claims if c.stance == "neutral"]

    if not bull_pts:
        bull_pts = (neutral_pts or verified_claims)[:3]
    if not bear_pts:
        bear_pts = (metric_claims or verified_claims)[:3]
    quant_pts = metric_claims[:4]

    bull_reb = bear_pts[:2]
    bear_reb = bull_pts[:2]
    quant_reb = metric_claims[-2:] if len(metric_claims) >= 2 else metric_claims[:1]

    return [
        Argument(agent="Bull", points=bull_pts, rebuttal=bull_reb),
        Argument(agent="Bear", points=bear_pts, rebuttal=bear_reb),
        Argument(agent="Quant", points=quant_pts, rebuttal=quant_reb),
    ]


def _run_round1_agent(
    name: str,
    system_prompt: str,
    default_stance: str,
    ticker: str,
    evidence_str: str,
) -> tuple[str, list[Claim], dict]:
    user_prompt = (
        f"Stock: {ticker}\n"
        f"<verified_evidence>\n{evidence_str}\n</verified_evidence>"
    )
    res = call_llm_json(
        tier="fast",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        evidence=evidence_str,
        temperature=0.2,
        max_tokens=280,
    )
    meta = {
        "ok": res.ok,
        "model": res.model,
        "tin": res.tokens_in,
        "tout": res.tokens_out,
        "usd": res.cost_usd,
        "inr": res.cost_inr,
        "cached": res.cached,
    }
    if not res.ok or not res.data:
        return (name, [], meta)
    pts = _parse_claims_list(res.data.get("points"), default_stance)
    return (name, pts, meta)


def _run_round2_consolidated(
    ticker: str,
    bull_txt: str,
    bear_txt: str,
    quant_txt: str,
    evidence_str: str,
) -> tuple[dict[str, list[Claim]], dict]:
    user_prompt = (
        f"Stock: {ticker}\n"
        f"Round 1 Summary:\nBull:\n{bull_txt}\nBear:\n{bear_txt}\nQuant:\n{quant_txt}\n"
        f"<verified_evidence>\n{evidence_str}\n</verified_evidence>"
    )
    res = call_llm_json(
        tier="fast",
        system_prompt=REBUTTAL_SYSTEM,
        user_prompt=user_prompt,
        evidence=f"{bull_txt}\n{bear_txt}\n{evidence_str}",
        temperature=0.2,
        max_tokens=480,
    )
    meta = {
        "ok": res.ok,
        "model": res.model,
        "tin": res.tokens_in,
        "tout": res.tokens_out,
        "usd": res.cost_usd,
        "inr": res.cost_inr,
        "cached": res.cached,
    }
    if not res.ok or not res.data:
        return ({}, meta)
    reb_map = {
        "Bull": _parse_claims_list(res.data.get("bull_rebuttal"), "bull")[:2],
        "Bear": _parse_claims_list(res.data.get("bear_rebuttal"), "bear")[:2],
        "Quant": _parse_claims_list(res.data.get("quant_rebuttal"), "neutral")[:2],
    }
    return (reb_map, meta)


def run_debate(
    ticker: str,
    verified_docs: list[Document],
    verified_claims: list[Claim],
) -> DebateResult:
    """Run Round 1 (Bull/Bear/Quant in parallel) and consolidated Round 2 rebuttals."""
    if not has_any_llm_key():
        return DebateResult(
            arguments=_deterministic_debate(verified_docs, verified_claims),
            status="fallback",
        )

    metric_docs = [d for d in verified_docs if d.source_type == "market_data"]
    metric_claims = [c for c in verified_claims if any(c.passage_id.startswith(f"{md.id}:") for md in metric_docs)]
    full_evidence = _format_evidence(verified_docs, verified_claims)
    quant_evidence = _format_evidence(metric_docs, metric_claims)

    # Round 1 parallel
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_bull = pool.submit(_run_round1_agent, "Bull", BULL_SYSTEM, "bull", ticker, full_evidence)
        f_bear = pool.submit(_run_round1_agent, "Bear", BEAR_SYSTEM, "bear", ticker, full_evidence)
        f_quant = pool.submit(_run_round1_agent, "Quant", QUANT_SYSTEM, "neutral", ticker, quant_evidence)
        r1 = [f_bull.result(), f_bear.result(), f_quant.result()]

    if all(not meta["ok"] for _, _, meta in r1):
        return DebateResult(
            arguments=_deterministic_debate(verified_docs, verified_claims),
            status="fallback",
        )

    pts_map = {name: pts for name, pts, _ in r1}
    bull_txt = "\n".join(f"- [{c.passage_id}] {c.text}" for c in pts_map.get("Bull", [])) or "No bull points."
    bear_txt = "\n".join(f"- [{c.passage_id}] {c.text}" for c in pts_map.get("Bear", [])) or "No bear points."
    quant_txt = "\n".join(f"- [{c.passage_id}] {c.text}" for c in pts_map.get("Quant", [])) or "No quant points."

    # Round 2 consolidated rebuttal (1 call instead of 3 prevents Groq OTPM / Gemini burst stalls)
    reb_map, r2_meta = _run_round2_consolidated(ticker, bull_txt, bear_txt, quant_txt, full_evidence)

    all_metas = [m for _, _, m in r1] + [r2_meta]
    total_in = sum(m["tin"] for m in all_metas)
    total_out = sum(m["tout"] for m in all_metas)
    total_usd = round(sum(m["usd"] for m in all_metas), 6)
    total_inr = round(sum(m["inr"] for m in all_metas), 4)
    models = [m["model"] for m in all_metas if m["model"]]
    all_cached = all(m["cached"] for m in all_metas if m["ok"])

    fallback_args = {a.agent: a for a in _deterministic_debate(verified_docs, verified_claims)}
    arguments = []
    for agent_name in ("Bull", "Bear", "Quant"):
        pts = pts_map.get(agent_name) or fallback_args[agent_name].points
        reb = reb_map.get(agent_name) or fallback_args[agent_name].rebuttal
        arguments.append(Argument(agent=agent_name, points=pts, rebuttal=reb))

    return DebateResult(
        arguments=arguments,
        model=models[0] if models else None,
        tokens_in=total_in,
        tokens_out=total_out,
        cost_usd=total_usd,
        cost_inr=total_inr,
        status="cached" if all_cached else "ok",
    )
