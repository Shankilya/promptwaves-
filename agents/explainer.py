"""Plain-language explainer (Class 8 level) + Hindi/Marathi translation + gTTS audio."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

from agents.prompts import EXPLAINER_SYSTEM, TRANSLATOR_SYSTEM
from core.guardrails import SHORT_DISCLAIMER, sanitize_text
from llm.client import call_llm_json, has_any_llm_key
from models import Forecast


@dataclass
class ExplainResult:
    summary_en: str
    summary_localized: str
    what_could_go_wrong: list[str]
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    status: str = "ok"


def _deterministic_english_summary(forecast: Forecast) -> tuple[str, list[str]]:
    pct = round(forecast.final_p * 100)
    chips = " ".join(f"[{r.passage_id}]" for r in forecast.key_reasons[:3])
    summary = (
        f"Out of 100 similar situations, about {pct} would see {forecast.ticker} perform better than the "
        f"NIFTY 50 (India's top-50 stock index) over the next 4 weeks. Think of this like a weather forecast "
        f"with a {pct}% chance of sun—useful context, not a promise. Our model starts from recent price "
        f"momentum (how fast the stock moved compared to the market) at {forecast.prior_p * 100:.1f}% and "
        f"applies a {forecast.adjustment_pp:+.1f} percentage-point committee adjustment based on verified "
        f"sources {chips}. {forecast.thesis}"
    ).strip()
    bullets = [
        "Sudden market-wide selloffs or global shocks can move almost all stocks down together.",
        "Verified company filings or RBI announcements after today can quickly change the outlook.",
    ]
    return (sanitize_text(summary), bullets)


def generate_explanation(
    forecast: Forecast,
    language: Literal["en", "hi", "mr"] = "en",
) -> ExplainResult:
    """Generate plain-language explanation and optional Hindi/Marathi translation."""
    total_in = 0
    total_out = 0
    total_usd = 0.0
    total_inr = 0.0
    used_model: str | None = None
    status = "ok"

    if not has_any_llm_key():
        summary_en, bullets = _deterministic_english_summary(forecast)
        status = "fallback"
    else:
        reasons_txt = "\n".join(
            f"- [{r.passage_id}] {r.text}" for r in forecast.key_reasons
        ) or "No extra reasons beyond momentum prior."
        evidence = (
            f"Ticker: {forecast.ticker}\n"
            f"Final probability vs NIFTY 50 (4 weeks): {forecast.final_p * 100:.1f}%\n"
            f"Prior: {forecast.prior_p * 100:.1f}%, Adjustment: {forecast.adjustment_pp:+.1f} pp\n"
            f"Direction: {forecast.direction}\n"
            f"Thesis: {forecast.thesis}\n"
            f"Verified Key Reasons:\n{reasons_txt}"
        )
        res = call_llm_json(
            tier="fast",
            system_prompt=EXPLAINER_SYSTEM,
            user_prompt=f"<verified_evidence>\n{evidence}\n</verified_evidence>",
            evidence=evidence,
            temperature=0.2,
            max_tokens=420,
        )
        if res.ok and res.data and res.data.get("summary"):
            summary_en = sanitize_text(str(res.data.get("summary", "")).strip())
            raw_b = res.data.get("what_could_go_wrong") or []
            bullets = [sanitize_text(str(x).strip()) for x in raw_b if str(x).strip()][:2]
            if len(bullets) < 2:
                _, fallback_b = _deterministic_english_summary(forecast)
                bullets = (bullets + fallback_b)[:2]
            used_model = res.model
            total_in += res.tokens_in
            total_out += res.tokens_out
            total_usd += res.cost_usd
            total_inr += res.cost_inr
            if res.cached:
                status = "cached"
        else:
            summary_en, bullets = _deterministic_english_summary(forecast)
            status = "fallback"

    full_en = (
        f"{summary_en}\n\n"
        f"**What could go wrong:**\n"
        f"- {bullets[0]}\n"
        f"- {bullets[1]}\n\n"
        f"_{SHORT_DISCLAIMER}_"
    )

    if language == "en":
        return ExplainResult(
            summary_en=full_en,
            summary_localized=full_en,
            what_could_go_wrong=bullets,
            model=used_model,
            tokens_in=total_in,
            tokens_out=total_out,
            cost_usd=round(total_usd, 6),
            cost_inr=round(total_inr, 4),
            status=status,
        )

    lang_name = "Hindi (हिन्दी)" if language == "hi" else "Marathi (मराठी)"
    if not has_any_llm_key():
        note = f"⚠ Translation to {lang_name} requires an LLM API key; showing English summary.\n\n{full_en}"
        return ExplainResult(
            summary_en=full_en,
            summary_localized=note,
            what_could_go_wrong=bullets,
            model=used_model,
            tokens_in=total_in,
            tokens_out=total_out,
            cost_usd=round(total_usd, 6),
            cost_inr=round(total_inr, 4),
            status="fallback",
        )

    tr_res = call_llm_json(
        tier="fast",
        system_prompt=TRANSLATOR_SYSTEM,
        user_prompt=(
            f"Target language: {lang_name}\n"
            f"Summary: {summary_en}\n"
            f"Bullet 1: {bullets[0]}\n"
            f"Bullet 2: {bullets[1]}"
        ),
        evidence=f"{lang_name}|{summary_en}|{bullets}",
        temperature=0.1,
        max_tokens=480,
    )
    if tr_res.ok and tr_res.data and tr_res.data.get("summary"):
        tr_sum = sanitize_text(str(tr_res.data["summary"]).strip())
        tr_b = [sanitize_text(str(x).strip()) for x in (tr_res.data.get("what_could_go_wrong") or bullets)][:2]
        if len(tr_b) < 2:
            tr_b = bullets
        full_loc = (
            f"{tr_sum}\n\n"
            f"**क्या गलत हो सकता है / काय चुकू शकते:**\n"
            f"- {tr_b[0]}\n"
            f"- {tr_b[1]}\n\n"
            f"_{SHORT_DISCLAIMER}_"
        )
        total_in += tr_res.tokens_in
        total_out += tr_res.tokens_out
        total_usd += tr_res.cost_usd
        total_inr += tr_res.cost_inr
        return ExplainResult(
            summary_en=full_en,
            summary_localized=full_loc,
            what_could_go_wrong=tr_b,
            model=tr_res.model or used_model,
            tokens_in=total_in,
            tokens_out=total_out,
            cost_usd=round(total_usd, 6),
            cost_inr=round(total_inr, 4),
            status="cached" if tr_res.cached else "ok",
        )

    return ExplainResult(
        summary_en=full_en,
        summary_localized=f"⚠ Translation temporarily unavailable; showing English:\n\n{full_en}",
        what_could_go_wrong=bullets,
        model=used_model,
        tokens_in=total_in,
        tokens_out=total_out,
        cost_usd=round(total_usd, 6),
        cost_inr=round(total_inr, 4),
        status="fallback",
    )


def synthesize_speech(text: str, lang: Literal["en", "hi", "mr"] = "en") -> bytes | None:
    """Generate MP3 audio bytes using gTTS. Returns None cleanly on any failure."""
    try:
        from gtts import gTTS

        clean = text.replace("**", "").replace("_", "").replace("#", "")
        buf = io.BytesIO()
        tts = gTTS(text=clean[:1500], lang=lang)
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None
