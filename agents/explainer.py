"""Plain-language explainer (English; Hindi/Marathi + voice in Phase 6). Deterministic fallback when LLM is down."""
from __future__ import annotations

import json

from agents import prompts
from agents.common import AgentContext
from llm.client import LLMClient
from models import Claim, Forecast


def _facts(f: Forecast, reasons: list[Claim]) -> dict:
    return {
        "stock": f.ticker, "probability_beat_nifty_pct": round(f.final_p * 100),
        "direction": f.direction, "horizon": "next 4 weeks", "benchmark": "NIFTY 50",
        "thesis": f.thesis,
        "reasons": [{"text": c.text, "chip": f"[{c.passage_id}]"} for c in reasons],
        "what_would_change_the_view": f.what_would_change_my_mind,
    }


def explain(ctx: AgentContext, f: Forecast, reasons: list[Claim], llm: LLMClient) -> tuple[str, list[str]]:
    user = "<evidence>\n" + prompts.esc(json.dumps(_facts(f, reasons), ensure_ascii=False)) + "\n</evidence>"
    data, meta = llm.complete_json("explain", prompts.EXPLAINER, user, tier="fast", max_tokens=800)
    ctx.calls.append(meta)
    if isinstance(data, dict) and isinstance(data.get("summary"), str) and data["summary"].strip():
        raw = data.get("what_could_go_wrong")
        wrong = [x for x in raw if isinstance(x, str) and x.strip()][:2] if isinstance(raw, list) else []
        return data["summary"], wrong or fallback_risks()
    return fallback_summary(f, reasons), fallback_risks()


def has_unsupported_numbers(summary: str, wrong: list[str], f: Forecast, reasons: list[Claim]) -> bool:
    """The explainer may only restate numbers it was given (probability, its complement, the reasons)."""
    from core.citations import numbers  # noqa: PLC0415
    n = round(f.final_p * 100)
    allowed = {float(n), float(100 - n), round(f.final_p * 100, 1), 100.0, 50.0, 4.0, 20.0}
    for c in reasons:
        allowed |= numbers(c.text)
    for t in [f.thesis, *f.what_would_change_my_mind]:  # already filtered against the evidence by the pipeline
        allowed |= numbers(t)
    text = summary + " " + " ".join(wrong)
    return bool(numbers(text) - allowed) or float(n) not in numbers(summary)


def fallback_summary(f: Forecast, reasons: list[Claim]) -> str:
    n = round(f.final_p * 100)
    word = {"outperform": "do better than", "underperform": "do worse than", "neutral": "roughly match"}[f.direction]
    s = (f"Our research desk estimates a {n}% chance that {f.ticker} will beat the NIFTY 50 (an index of India's 50 "
         f"largest companies) over the next 4 weeks. Out of 100 similar situations, about {n} would see the stock beat "
         f"the index and about {100 - n} would not, so the desk's view is that it may {word} the index. Think of it "
         f"like a weather forecast: a {n}% chance of rain still means it may stay dry.")
    if reasons:
        s += " Key evidence: " + "; ".join(f"{c.text} [{c.passage_id}]" for c in reasons[:3]) + "."
    return s


def fallback_risks() -> list[str]:
    return ["News that is not yet in the feed (results, rate decisions, global shocks) can change the picture quickly.",
            "Four weeks is short: prices often move for reasons no model can see, so the opposite outcome is common."]
