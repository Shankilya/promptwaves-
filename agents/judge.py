"""Judge: thesis + bounded adjustment to the code-computed prior."""
from __future__ import annotations

from dataclasses import dataclass, field

from agents import prompts
from agents.common import AgentContext, to_claims
from llm.client import LLMClient
from models import Argument, Claim


@dataclass
class JudgeOutput:
    adjustment_pp: float = 0.0
    thesis: str = ""
    key_reasons: list[Claim] = field(default_factory=list)
    what_would_change_my_mind: list[str] = field(default_factory=list)
    confidence_note: str = ""
    ok: bool = False


def judge(ctx: AgentContext, prior: float, args: dict[str, Argument], pool: list[Claim],
          llm: LLMClient) -> JudgeOutput:
    system = prompts.JUDGE.format(prior_pct=f"{prior * 100:.0f}", **ctx.fmt)
    blocks = []
    for name, a in args.items():
        blocks.append(prompts.claims_block(a.points + a.rebuttal, f"arguments_{name}"))
    user = "\n".join(blocks) + "\n" + prompts.claims_block(pool) + "\n" + prompts.evidence_block(ctx.passages)
    data, meta = llm.complete_json("judge", system, user, tier="strong", max_tokens=1500)
    ctx.calls.append(meta)
    if not data:
        return JudgeOutput()
    try:
        adj = float(data.get("adjustment_pp", 0) or 0)
    except (TypeError, ValueError):
        adj = 0.0
    wwcm = [str(x)[:200] for x in (data.get("what_would_change_my_mind") or []) if isinstance(x, (str, int, float))][:3]
    return JudgeOutput(
        adjustment_pp=adj, thesis=str(data.get("thesis", ""))[:700],
        key_reasons=to_claims(data.get("key_reasons"), limit=5),
        what_would_change_my_mind=wwcm, confidence_note=str(data.get("confidence_note", ""))[:300], ok=True,
    )
