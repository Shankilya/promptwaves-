"""LLM client: Groq primary, Gemini fallback, JSON parsing + retry, disk cache, token/cost accounting.

Every call returns (parsed_json | None, CallMeta). It never raises: callers fall back to
deterministic output when the result is None.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import config

log = logging.getLogger(__name__)
Tier = Literal["strong", "fast"]
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


@dataclass
class CallMeta:
    step: str
    provider: str = "none"
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    ms: int = 0
    ok: bool = False
    error: str = ""
    attempts: list[str] = field(default_factory=list)

    @property
    def cost_inr(self) -> float:
        return self.cost_usd * config.USD_INR

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cost_inr"] = self.cost_inr
        return d


def parse_json(text: str) -> dict | None:
    if not text:
        return None
    t = _FENCE.sub("", text.strip())
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else {"items": v} if isinstance(v, list) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if m:
        try:
            v = json.loads(m.group())
            return v if isinstance(v, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def price(model: str, tin: int, tout: int) -> float:
    pin, pout = config.MODEL_PRICES_USD.get(model, (0.0, 0.0))
    return (tin * pin + tout * pout) / 1_000_000


class _Cache:
    def __init__(self) -> None:
        self._mem: dict[str, dict] = {}
        self._disk = None
        try:
            import diskcache  # noqa: PLC0415
            self._disk = diskcache.Cache(".llm_cache", size_limit=200 * 2**20)
        except Exception as e:  # noqa: BLE001
            log.warning("disk cache unavailable: %s", e)

    def get(self, k: str) -> dict | None:
        if k in self._mem:
            return self._mem[k]
        if self._disk is not None:
            try:
                v = self._disk.get(k)
                if v is not None:
                    self._mem[k] = v
                return v
            except Exception:  # noqa: BLE001
                return None
        return None

    def set(self, k: str, v: dict) -> None:
        self._mem[k] = v
        if self._disk is not None:
            try:
                self._disk.set(k, v, expire=24 * 3600)
            except Exception:  # noqa: BLE001
                pass


class LLMClient:
    def __init__(self) -> None:
        self.groq_key = _secret("GROQ_API_KEY")
        self.gemini_key = _secret("GEMINI_API_KEY")
        self.nvidia_key = _secret("NVIDIA_API_KEY")
        self._groq = None
        self._gemini = None
        self._cache = _Cache()
        self._lock = threading.Lock()

    # ------------------------------------------------------------ status
    @property
    def available(self) -> bool:
        return bool(self.groq_key or self.gemini_key or self.nvidia_key)

    def models(self, tier: Tier) -> list[tuple[str, str]]:
        out = []
        if self.groq_key:
            out.append(("groq", config.GROQ_MODEL_STRONG if tier == "strong" else config.GROQ_MODEL_FAST))
        if self.gemini_key:
            out.append(("gemini", config.GEMINI_MODEL_STRONG if tier == "strong" else config.GEMINI_MODEL_FAST))
        if self.nvidia_key:
            out.append(("nvidia", config.NVIDIA_MODEL_STRONG if tier == "strong" else config.NVIDIA_MODEL_FAST))
        return out

    # ------------------------------------------------------------ providers
    def _groq_call(self, model: str, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        if self._groq is None:
            from groq import Groq  # noqa: PLC0415
            self._groq = Groq(api_key=self.groq_key, timeout=config.LLM_TIMEOUT_S, max_retries=1)
        extra: dict[str, Any] = {}
        if "gpt-oss" in model:  # reasoning model: keep reasoning short so tokens go to the answer
            extra["reasoning_effort"] = "low"
            max_tokens += 1500
        r = self._groq.chat.completions.create(
            model=model, temperature=0.2, max_tokens=max_tokens, **extra,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        u = r.usage
        return r.choices[0].message.content or "", getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)

    def _gemini_call(self, model: str, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        from google.genai import types  # noqa: PLC0415
        if self._gemini is None:
            from google import genai  # noqa: PLC0415
            self._gemini = genai.Client(api_key=self.gemini_key,
                                        http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_S * 1000))
        r = self._gemini.models.generate_content(
            model=model, contents=user,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.2,
                                               max_output_tokens=max_tokens, response_mime_type="application/json"),
        )
        u = r.usage_metadata
        return (r.text or "", getattr(u, "prompt_token_count", 0) or 0, getattr(u, "candidates_token_count", 0) or 0)

    def _nvidia_call(self, model: str, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        import requests  # noqa: PLC0415
        r = requests.post(
            f"{config.NVIDIA_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {self.nvidia_key}", "Accept": "application/json"},
            json={"model": model, "temperature": 0.2, "max_tokens": max_tokens,
                  "messages": [{"role": "system", "content": system + "\nRespond with one JSON object only."},
                               {"role": "user", "content": user}]},
            timeout=config.LLM_TIMEOUT_S,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"NVIDIA HTTP {r.status_code}: {r.text[:120]}")
        j = r.json()
        u = j.get("usage") or {}
        return (j["choices"][0]["message"].get("content") or "", int(u.get("prompt_tokens", 0)),
                int(u.get("completion_tokens", 0)))

    # ------------------------------------------------------------ main entry
    def complete_json(self, step: str, system: str, user: str, tier: Tier = "strong",
                      max_tokens: int = 1500) -> tuple[dict | None, CallMeta]:
        meta = CallMeta(step=step)
        t0 = time.time()
        if not self.available:
            meta.error = "no LLM API key configured"
            return None, meta
        for provider, model in self.models(tier):
            key = hashlib.sha256(f"{model}\x00{system}\x00{user}".encode()).hexdigest()
            hit = self._cache.get(key)
            if hit is not None:
                meta.provider, meta.model, meta.cached, meta.ok = provider, model, True, True
                meta.ms = int((time.time() - t0) * 1000)
                return hit, meta
            for attempt in range(config.LLM_MAX_RETRIES):
                meta.attempts.append(f"{provider}:{model}#{attempt + 1}")
                try:
                    fn = {"groq": self._groq_call, "gemini": self._gemini_call, "nvidia": self._nvidia_call}[provider]
                    u = user if attempt == 0 else user + "\n\nReturn ONLY one valid JSON object, nothing else."
                    text, tin, tout = fn(model, system, u, max_tokens)
                    meta.tokens_in += tin
                    meta.tokens_out += tout
                    meta.cost_usd += price(model, tin, tout)
                    parsed = parse_json(text)
                    if parsed is not None:
                        self._cache.set(key, parsed)
                        meta.provider, meta.model, meta.ok = provider, model, True
                        meta.error = ""
                        meta.ms = int((time.time() - t0) * 1000)
                        return parsed, meta
                    meta.error = "unparseable JSON"
                except Exception as e:  # noqa: BLE001
                    meta.error = f"{type(e).__name__}: {str(e)[:160]}"
                    log.warning("LLM %s %s failed: %s", provider, model, meta.error)
                    if "429" in str(e) or "rate limit" in str(e).lower() or "quota" in str(e).lower() \
                            or "resource_exhausted" in str(e).lower():
                        break  # rate-limited: move straight to the next provider
        meta.ms = int((time.time() - t0) * 1000)
        return None, meta


def _secret(name: str) -> str | None:
    v = os.getenv(name)
    if v:
        return v
    try:
        import streamlit as st  # noqa: PLC0415
        return st.secrets.get(name)  # type: ignore[no-any-return]
    except Exception:  # noqa: BLE001
        return None


_client: LLMClient | None = None


def get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
