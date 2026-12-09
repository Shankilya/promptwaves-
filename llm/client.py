"""Unified LLM client: Groq primary, Gemini Flash fallback, JSON parsing, caching, and cost meter."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from config import (
    GEMINI_FAST_MODEL,
    GEMINI_STRONG_MODEL,
    GROQ_ALT_FAST_MODEL,
    GROQ_ALT_STRONG_MODEL,
    GROQ_FAST_MODEL,
    GROQ_STRONG_MODEL,
    LLM_TIMEOUT_SECONDS,
    MODEL_PRICING_USD_PER_1M,
    USD_TO_INR,
)
from core.cache import get_cached_llm_response, make_cache_key, set_cached_llm_response


class LLMUnavailableError(RuntimeError):
    """Raised when both Groq and Gemini fail or no API keys are configured."""


@dataclass
class LLMResponse:
    text: str
    parsed_json: dict[str, Any] | None
    model: str
    provider: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    cost_inr: float
    cached: bool = False


def _get_secret(key: str) -> str | None:
    val = os.getenv(key)
    if val and val.strip():
        return val.strip()
    try:
        import streamlit as st

        if st.runtime.exists() and key in st.secrets:
            sval = str(st.secrets[key]).strip()
            if sval:
                return sval
    except Exception:
        pass
    return None


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> tuple[float, float]:
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(model, (0.20, 0.50))
    usd = (tokens_in / 1_000_000.0) * in_price + (tokens_out / 1_000_000.0) * out_price
    inr = usd * USD_TO_INR
    return round(usd, 6), round(inr, 4)


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Parse JSON from model text, tolerating markdown code fences."""
    if not raw:
        return None
    cleaned = raw.strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _call_groq(
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool,
    temperature: float,
    max_tokens: int,
) -> tuple[str, int, int]:
    api_key = _get_secret("GROQ_API_KEY")
    if not api_key:
        raise LLMUnavailableError("GROQ_API_KEY not configured")

    from groq import Groq

    client = Groq(api_key=api_key, timeout=LLM_TIMEOUT_SECONDS)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    resp = client.chat.completions.create(**kwargs)
    text = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    tin = int(getattr(usage, "prompt_tokens", 0) or 0)
    tout = int(getattr(usage, "completion_tokens", 0) or 0)
    return text, tin, tout


def _call_gemini(
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool,
    temperature: float,
    max_tokens: int,
) -> tuple[str, int, int]:
    api_key = _get_secret("GEMINI_API_KEY")
    if not api_key:
        raise LLMUnavailableError("GEMINI_API_KEY not configured")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    cfg_kwargs: dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    if json_mode:
        cfg_kwargs["response_mime_type"] = "application/json"

    resp = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    text = getattr(resp, "text", None) or ""
    usage = getattr(resp, "usage_metadata", None)
    tin = int(getattr(usage, "prompt_token_count", 0) or 0)
    tout = int(getattr(usage, "candidates_token_count", 0) or 0)
    return text, tin, tout


def has_any_llm_key() -> bool:
    return bool(_get_secret("GROQ_API_KEY") or _get_secret("GEMINI_API_KEY"))


def call_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    tier: str = "fast",  # "fast" | "strong"
    json_mode: bool = True,
    temperature: float = 0.2,
    max_tokens: int = 1200,
    use_cache: bool = True,
) -> LLMResponse:
    """Call Groq (primary) with Gemini automatic fallback, JSON parsing, retries, and disk caching."""
    groq_primary = GROQ_FAST_MODEL if tier == "fast" else GROQ_STRONG_MODEL
    groq_alt = GROQ_ALT_FAST_MODEL if tier == "fast" else GROQ_ALT_STRONG_MODEL
    gemini_model = GEMINI_FAST_MODEL if tier == "fast" else GEMINI_STRONG_MODEL

    cache_key = make_cache_key(f"{tier}:{groq_primary}", system_prompt, user_prompt)
    if use_cache:
        cached = get_cached_llm_response(cache_key)
        if cached:
            return LLMResponse(
                text=cached["text"],
                parsed_json=cached.get("parsed_json"),
                model=f"{cached['model']} (cached)",
                provider=cached["provider"],
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                cost_inr=0.0,
                cached=True,
            )

    attempts = [
        ("groq", groq_primary, _call_groq),
        ("groq", groq_alt, _call_groq),
        ("gemini", gemini_model, _call_gemini),
    ]
    if gemini_model != GEMINI_STRONG_MODEL:
        attempts.append(("gemini", GEMINI_STRONG_MODEL, _call_gemini))

    errors: list[str] = []
    for provider, model_id, caller in attempts:
        try:
            text, tin, tout = caller(
                model_id,
                system_prompt,
                user_prompt,
                json_mode=json_mode,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            parsed = extract_json_object(text) if json_mode else None
            if json_mode and parsed is None:
                raise ValueError(f"Invalid JSON returned by {provider}/{model_id}")
            cost_usd, cost_inr = estimate_cost(model_id, tin, tout)
            if use_cache:
                set_cached_llm_response(
                    cache_key,
                    {
                        "text": text,
                        "parsed_json": parsed,
                        "model": model_id,
                        "provider": provider,
                    },
                )
            return LLMResponse(
                text=text,
                parsed_json=parsed,
                model=model_id,
                provider=provider,
                tokens_in=tin,
                tokens_out=tout,
                cost_usd=cost_usd,
                cost_inr=cost_inr,
                cached=False,
            )
        except LLMUnavailableError as exc:
            errors.append(f"{provider}/{model_id}: {exc}")
        except Exception as exc:
            errors.append(f"{provider}/{model_id}: {exc}")

    raise LLMUnavailableError("; ".join(errors) if errors else "All LLM providers failed")
