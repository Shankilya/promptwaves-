"""Plain-language Class-8 explainer, Hindi/Marathi translation, and optional gTTS audio."""

from __future__ import annotations

from io import BytesIO

from agents.extractor import AgentTelemetry
from agents.prompts import EXPLAINER_SYSTEM_PROMPT, TRANSLATOR_SYSTEM_PROMPT
from config import DISCLAIMER_BANNER, SHORT_NAMES
from core.guardrails import sanitize_text
from llm.client import call_llm, has_any_llm_key
from models import Forecast, MarketMetrics


def _deterministic_explanation(forecast: Forecast, metrics: MarketMetrics) -> str:
    name = SHORT_NAMES.get(forecast.ticker, forecast.ticker)
    pct = round(forecast.final_p * 100)
    prior_pct = round(forecast.prior_p * 100)
    reasons_txt = " ".join(f"{c.text} [{c.passage_id}]" for c in forecast.key_reasons[:2])
    if not reasons_txt:
        reasons_txt = f"Recent 4-week return vs NIFTY 50 is {metrics.rel_ret_4w_pct:+.2f}%."

    text = (
        f"Think of comparing **{name}** to **NIFTY 50** (India's top 50 stocks basket) like comparing "
        f"one runner against the average speed of a whole relay team over the next 4 weeks. "
        f"Our research score puts **{name}** at **{pct}%** — meaning out of 100 similar situations, "
        f"about **{pct}** would beat NIFTY 50 and about **{100 - pct}** would trail it "
        f"(starting from a {prior_pct}% trend baseline plus a {forecast.adjustment_pp:+.1f} percentage-point evidence review). "
        f"**Volatility** (how bumpy the daily price ride is) sits around {metrics.vol_20d_ann_pct:.1f}% a year, "
        f"and **beta** (how strongly the stock swings with the broader market) is {metrics.beta_6m:.2f}. "
        f"Key verified signals: {reasons_txt}\n\n"
        f"**What could go wrong:**\n"
        f"- Sudden market-wide drops or RBI interest-rate surprises could push prices lower.\n"
        f"- Unforeseen company earnings misses or sector slowdowns can quickly reverse recent trends.\n\n"
        f"_{DISCLAIMER_BANNER}_"
    )
    cleaned, _ = sanitize_text(text)
    return cleaned


def _deterministic_hindi_explanation(forecast: Forecast, metrics: MarketMetrics) -> str:
    name = SHORT_NAMES.get(forecast.ticker, forecast.ticker)
    pct = round(forecast.final_p * 100)
    prior_pct = round(forecast.prior_p * 100)
    chips = " ".join(f"[{c.passage_id}]" for c in forecast.key_reasons[:2]) or "[D1:P2]"
    return (
        f"**{name}** की तुलना **NIFTY 50** (भारत की शीर्ष 50 कंपनियों का सूचकांक) से करना एक धावक की गति को "
        f"पूरी रिले टीम की औसत गति से मापने जैसा है। अगले 4 हफ्तों के लिए हमारा शोध स्कोर **{pct}%** है — "
        f"यानी 100 समान परिस्थितियों में लगभग **{pct}** बार यह NIFTY 50 से बेहतर प्रदर्शन कर सकता है और "
        f"**{100 - pct}** बार पीछे रह सकता है (बेसलाइन {prior_pct}%, जज समायोजन {forecast.adjustment_pp:+.1f} अंक) {chips}। "
        f"**वोलैटिलिटी** (कीमतों में उतार-चढ़ाव) लगभग {metrics.vol_20d_ann_pct:.1f}% सालाना है और **बीटा** "
        f"(बाज़ार के साथ चाल) {metrics.beta_6m:.2f} है।\n\n"
        f"**क्या गलत हो सकता है (What could go wrong):**\n"
        f"- अचानक बाज़ार में गिरावट या RBI की ब्याज दरों में बदलाव कीमतों को प्रभावित कर सकता है।\n"
        f"- कंपनी के तिमाही नतीजों में कमी या सेक्टर की सुस्ती मौजूदा रुझान को पलट सकती है।\n\n"
        f"_शैक्षिक शोध उपकरण — यह निवेश सलाह नहीं है। बाज़ार जोखिम के अधीन हैं; केवल पेपर ट्रेड।_"
    )


def _deterministic_marathi_explanation(forecast: Forecast, metrics: MarketMetrics) -> str:
    name = SHORT_NAMES.get(forecast.ticker, forecast.ticker)
    pct = round(forecast.final_p * 100)
    prior_pct = round(forecast.prior_p * 100)
    chips = " ".join(f"[{c.passage_id}]" for c in forecast.key_reasons[:2]) or "[D1:P2]"
    return (
        f"**{name}** ची तुलना **NIFTY 50** (भारतातील आघाडीच्या 50 कंपन्यांचा निर्देशांक) शी करणे म्हणजे "
        f"एका धावपटूच्या वेगाची संपूर्ण रिले संघाच्या सरासरी वेगाशी तुलना करण्यासारखे आहे। पुढील 4 आठवड्यांसाठी "
        f"आमचा संशोधन स्कोअर **{pct}%** आहे — म्हणजे 100 सारख्या परिस्थितींपैकी सुमारे **{pct}** वेळा हा शेअर "
        f"NIFTY 50 पेक्षा पुढे राहू शकतो आणि **{100 - pct}** वेळा मागे राहू शकतो "
        f"(बेसलाइन {prior_pct}%, जज बदल {forecast.adjustment_pp:+.1f} गुण) {chips}. "
        f"**वोलॅटिलिटी** (किंमतीतील चढ-उतार) वार्षिक {metrics.vol_20d_ann_pct:.1f}% आहे आणि **बीटा** {metrics.beta_6m:.2f} आहे.\n\n"
        f"**काय चुकीचे होऊ शकते (What could go wrong):**\n"
        f"- संपूर्ण बाजारातील अचानक घसरण किंवा RBI च्या व्याजदर बदलाचा परिणाम होऊ शकतो.\n"
        f"- कंपनीच्या निकालांमधील घट किंवा क्षेत्रातील मंदी सध्याचा कल बदलू शकते.\n\n"
        f"_शैक्षणिक संशोधन साधन — हा गुंतवणूक सल्ला नाही. बाजार जोखमीच्या अधीन आहेत; फक्त पेपर ट्रेड्स._"
    )


def generate_explanation(
    forecast: Forecast,
    metrics: MarketMetrics,
) -> tuple[str, AgentTelemetry]:
    """Generate a ~120-word Class-8 reading level summary in English."""
    if not has_any_llm_key():
        return (
            _deterministic_explanation(forecast, metrics),
            AgentTelemetry(llm_used=False, notice="LLM unavailable — deterministic plain-language explanation used."),
        )

    pct = round(forecast.final_p * 100)
    reasons_block = "\n".join(
        f"- [{c.passage_id}] {c.text}" for c in forecast.key_reasons
    )
    user_prompt = (
        f"Stock: {SHORT_NAMES.get(forecast.ticker, forecast.ticker)} ({forecast.ticker})\n"
        f"Final probability to beat NIFTY 50 over 4 weeks: {pct}% (direction: {forecast.direction})\n"
        f"Prior: {forecast.prior_p*100:.1f}%, Judge adjustment: {forecast.adjustment_pp:+.1f} pp\n"
        f"20-day annualised volatility: {metrics.vol_20d_ann_pct:.2f}%, 6-month beta: {metrics.beta_6m:.2f}\n"
        f"Judge thesis: {forecast.thesis}\n\n"
        f"<verified_evidence>\n{reasons_block}\n</verified_evidence>"
    )

    try:
        resp = call_llm(
            EXPLAINER_SYSTEM_PROMPT,
            user_prompt,
            tier="fast",
            json_mode=True,
            temperature=0.3,
            max_tokens=900,
        )
        summary = str((resp.parsed_json or {}).get("summary") or "").strip()
        if not summary:
            summary = _deterministic_explanation(forecast, metrics)
        elif DISCLAIMER_BANNER[:30] not in summary:
            summary = f"{summary}\n\n_{DISCLAIMER_BANNER}_"
        cleaned, _ = sanitize_text(summary)
        return cleaned, AgentTelemetry(
            model=resp.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            cost_usd=resp.cost_usd,
            cost_inr=resp.cost_inr,
            llm_used=True,
        )
    except Exception:
        return (
            _deterministic_explanation(forecast, metrics),
            AgentTelemetry(llm_used=False),
        )


def translate_explanation(
    text: str,
    lang_code: str,
    *,
    forecast: Forecast | None = None,
    metrics: MarketMetrics | None = None,
) -> tuple[str, AgentTelemetry]:
    """Translate summary into Hindi ('hi') or Marathi ('mr'), keeping numbers and citation chips."""
    if lang_code == "en" or not text.strip():
        return text, AgentTelemetry(llm_used=False)

    lang_name = "Hindi" if lang_code == "hi" else "Marathi"
    if not has_any_llm_key():
        if forecast is not None and metrics is not None:
            if lang_code == "hi":
                return _deterministic_hindi_explanation(forecast, metrics), AgentTelemetry(llm_used=False)
            if lang_code == "mr":
                return _deterministic_marathi_explanation(forecast, metrics), AgentTelemetry(llm_used=False)
        return text, AgentTelemetry(llm_used=False)

    try:
        resp = call_llm(
            TRANSLATOR_SYSTEM_PROMPT,
            f"Target language: {lang_name}\n\nText:\n{text}",
            tier="fast",
            json_mode=True,
            temperature=0.1,
            max_tokens=700,
        )
        translated = str((resp.parsed_json or {}).get("translated") or "").strip()
        if not translated:
            return translate_explanation(text, lang_code, forecast=forecast, metrics=metrics) if forecast else (text, AgentTelemetry(llm_used=False))
        cleaned, _ = sanitize_text(translated)
        return cleaned, AgentTelemetry(
            model=resp.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            cost_usd=resp.cost_usd,
            cost_inr=resp.cost_inr,
            llm_used=True,
        )
    except Exception:
        if forecast is not None and metrics is not None:
            if lang_code == "hi":
                return _deterministic_hindi_explanation(forecast, metrics), AgentTelemetry(llm_used=False)
            if lang_code == "mr":
                return _deterministic_marathi_explanation(forecast, metrics), AgentTelemetry(llm_used=False)
        return text, AgentTelemetry(llm_used=False)


def synthesize_tts_audio(text: str, lang_code: str = "en") -> bytes | None:
    """Generate MP3 audio bytes via gTTS safely (returns None on failure)."""
    try:
        from gtts import gTTS

        clean_for_speech = text.replace("**", "").replace("_", "")
        tts = gTTS(text=clean_for_speech[:1800], lang=lang_code)
        buf = BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None
