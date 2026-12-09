"""Bull / Bear / Quant debate: round 1 in parallel, then one rebuttal round (also parallel)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from agents import prompts
from agents.common import AgentContext, to_claims
from llm.client import LLMClient
from models import Argument, Claim


DEBATE_PASSAGES = 30  # metric passages come first; the claim pool already carries quotes
# The three parallel calls of each round start on different models (separate per-model rate limits).
ROUND1_TIER = {"bull": "strong", "bear": "alt", "quant": "fast"}
REBUTTAL_TIER = {"bull": "alt", "bear": "strong", "quant": "fast"}


def _round1(role: str, ctx: AgentContext, pool: list[Claim], llm: LLMClient) -> Argument:
    tmpl = {"bull": prompts.BULL, "bear": prompts.BEAR, "quant": prompts.QUANT}[role]
    system = tmpl.format(**ctx.fmt)
    if role == "quant":
        user = prompts.evidence_block(ctx.metric_passages)
    else:
        user = prompts.claims_block(pool) + "\n" + prompts.evidence_block(ctx.passages[:DEBATE_PASSAGES])
    data, meta = llm.complete_json(f"debate:{role}", system, user, tier=ROUND1_TIER[role], max_tokens=1500)
    ctx.calls.append(meta)
    default = {"bull": "bull", "bear": "bear", "quant": "neutral"}[role]
    pts = to_claims((data if isinstance(data, dict) else {}).get("points"), default_stance=default, limit=5)
    if role != "quant":
        for c in pts:
            c.stance = default  # type: ignore[assignment]
    return Argument(agent=role, points=pts)


def _rebut(role: str, opposing: list[Claim], ctx: AgentContext, llm: LLMClient) -> list[Claim]:
    if not opposing:
        return []
    system = prompts.REBUTTAL.format(role=role.upper(), ticker=ctx.ticker)
    evid = ctx.metric_passages if role == "quant" else ctx.passages[:DEBATE_PASSAGES]
    user = prompts.claims_block(opposing, "arguments") + "\n" + prompts.evidence_block(evid)
    data, meta = llm.complete_json(f"rebuttal:{role}", system, user, tier=REBUTTAL_TIER[role], max_tokens=1000)
    ctx.calls.append(meta)
    stance = {"bull": "bull", "bear": "bear", "quant": "neutral"}[role]
    return to_claims((data if isinstance(data, dict) else {}).get("rebuttal"), default_stance=stance, limit=2)


def run_debate(ctx: AgentContext, pool: list[Claim], llm: LLMClient,
               verify: Callable[[str, list[Claim]], list[Claim]]) -> dict[str, Argument]:
    """`verify(agent, claims) -> kept` runs after round 1 so rebuttals only target verified points."""
    roles = ["bull", "bear", "quant"]
    with ThreadPoolExecutor(max_workers=3) as ex:
        args = dict(zip(roles, ex.map(lambda r: _round1(r, ctx, pool, llm), roles)))
    for a in args.values():
        a.points = verify(a.agent, a.points)
    opposing = {"bull": args["bear"].points, "bear": args["bull"].points,
                # quant checks whichever side leaned harder on narrative
                "quant": args["bull"].points + args["bear"].points}
    with ThreadPoolExecutor(max_workers=3) as ex:
        rebs = dict(zip(roles, ex.map(lambda r: _rebut(r, opposing[r], ctx, llm), roles)))
    for r in roles:
        args[r].rebuttal = rebs[r]
    return args
