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
Tier = Literal["strong", "fast", "alt"]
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


_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)


def parse_json(text: str) -> dict | None:
    if not text:
        return None
    t = _FENCE.sub("", _THINK.sub("", text).strip())  # reasoning models may prepend <think>...</think>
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
        self.groq_key, self.gemini_key, self.nvidia_key = _keys()
        self._groq = None
        self._gemini = None
        self._cache = _Cache()
        self._lock = threading.Lock()
        self._dead: set[str] = set()                # providers whose key was rejected (until keys change)
        self._cooldown: dict[str, float] = {}      # model -> time it may be tried again (after a 429)
        self._gemini_thinking_cfg = True            # switched off if a model rejects thinking_level

    # ------------------------------------------------------------ status
    @property
    def available(self) -> bool:
        return bool(self.groq_key or self.gemini_key or self.nvidia_key)

    def models(self, tier: Tier) -> list[tuple[str, str]]:
        have = {"groq": self.groq_key, "gemini": self.gemini_key, "nvidia": self.nvidia_key}
        return [(p, m) for p, m in config.LLM_CHAIN[tier] if have.get(p)]

    # ------------------------------------------------------------ providers
    def _groq_call(self, model: str, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        with self._lock:  # parallel debate threads must share one client (a discarded one gets closed mid-request)
            if self._groq is None:
                from groq import Groq  # noqa: PLC0415
                # no SDK-level retries: its 429 back-off sleeps 2-15 s; our loop falls through to the next provider
                self._groq = Groq(api_key=self.groq_key, timeout=config.LLM_TIMEOUT_S, max_retries=0)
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
            with self._lock:  # one shared client across threads (see _groq_call)
                if self._gemini is None:
                    from google import genai  # noqa: PLC0415
                    self._gemini = genai.Client(api_key=self.gemini_key,
                                                http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_S * 1000))
        # Flash models think before answering and thinking tokens count against max_output_tokens:
        # leave headroom so the JSON answer is not cut off.
        def cfg(thinking: bool):
            extra = {"thinking_config": types.ThinkingConfig(thinking_level="LOW")} if thinking else {}
            return types.GenerateContentConfig(system_instruction=system, temperature=0.2,
                                               max_output_tokens=max_tokens + 2048,
                                               response_mime_type="application/json", **extra)
        try:
            r = self._gemini.models.generate_content(model=model, contents=user,
                                                     config=cfg(self._gemini_thinking_cfg))
        except Exception as e:  # noqa: BLE001
            if not (self._gemini_thinking_cfg and "think" in str(e).lower()):
                raise
            self._gemini_thinking_cfg = False  # this model doesn't accept a thinking level: plain call
            r = self._gemini.models.generate_content(model=model, contents=user, config=cfg(False))
        u = r.usage_metadata
        return (r.text or "", getattr(u, "prompt_token_count", 0) or 0, getattr(u, "candidates_token_count", 0) or 0)

    def _nvidia_call(self, model: str, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        import requests  # noqa: PLC0415
        r = requests.post(
            f"{config.NVIDIA_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {self.nvidia_key}", "Accept": "application/json"},
            json={"model": model, "temperature": 0.2, "max_tokens": max_tokens + 1500,  # room for reasoning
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
        chain = self.models(tier)
        # Any model's cached answer for this exact prompt wins before any network call. This keeps re-runs
        # deterministic (a fake shock that adds no evidence must reproduce the earlier forecast exactly) even
        # when a different model in the chain answered last time because of rate limits.
        for provider, model in chain:
            hit = self._cache.get(hashlib.sha256(f"{model}\x00{system}\x00{user}".encode()).hexdigest())
            if hit is not None:
                meta.provider, meta.model, meta.cached, meta.ok = provider, model, True, True
                meta.ms = int((time.time() - t0) * 1000)
                return hit, meta
        for provider, model in chain:
            key = hashlib.sha256(f"{model}\x00{system}\x00{user}".encode()).hexdigest()
            if provider in self._dead:
                continue
            if time.time() - t0 > config.LLM_CALL_BUDGET_S:
                meta.attempts.append("budget-exhausted")
                break
            if self._cooldown.get(model, 0) > time.time():  # Groq limits are per model
                meta.attempts.append(f"{provider}:cooling-down")
                continue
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
                    if _is_auth_error(e):
                        self._dead.add(provider)
                    if _is_rate_limit(e):
                        wait = _retry_after(e)
                        if wait is not None and wait <= config.LLM_SHORT_WAIT_S and attempt == 0:
                            time.sleep(wait + 0.2)  # token bucket refills quickly: wait it out, same model
                            continue
                        self._cooldown[model] = time.time() + (wait if wait is not None else RATE_LIMIT_COOLDOWN_S)
                    if _skip_provider(e):
                        break  # rate limit / bad key / unknown model / timeout: try the next provider
        meta.ms = int((time.time() - t0) * 1000)
        return None, meta


RATE_LIMIT_COOLDOWN_S = 20
_RATE = ("429", "rate limit", "rate_limit", "quota", "resource_exhausted")


_AUTH = ("401", "403", "unauthorized", "invalid api key", "invalid_api_key", "api key not valid",
         "permission_denied", "authentication")


def _is_auth_error(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return any(k in s for k in _AUTH)


_RETRY_AFTER = re.compile(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)", re.IGNORECASE)


def _retry_after(e: Exception) -> float | None:
    """Seconds to wait from a provider hint like 'Please try again in 1m2.5s' / '450ms'."""
    m = _RETRY_AFTER.search(str(e))
    if not m:
        return None
    mins, val, unit = m.groups()
    secs = float(val) / (1000 if unit.lower() == "ms" else 1)
    return secs + 60 * int(mins or 0)


def _is_rate_limit(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return any(k in s for k in _RATE)


_SKIP = ("timeout", "timed out", "deadline", "504", "503", "unavailable", "overloaded", "429", "rate limit", "rate_limit", "quota", "resource_exhausted", "401", "403", "404", "unauthorized",
         "invalid api key", "invalid_api_key", "api key not valid", "permission", "not found", "does not exist",
         "decommissioned")


def _skip_provider(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return any(k in s for k in _SKIP)


def _clean_key(v: object) -> str | None:
    if not isinstance(v, str):
        return None
    v = v.strip().strip('"').strip("'").strip()
    return v or None


def _secret(name: str) -> str | None:
    v = _clean_key(os.getenv(name))
    if v:
        return v
    try:
        import streamlit as st  # noqa: PLC0415
        return _clean_key(st.secrets.get(name))
    except Exception:  # noqa: BLE001
        return None


def _keys() -> tuple[str | None, str | None, str | None]:
    return _secret("GROQ_API_KEY"), _secret("GEMINI_API_KEY"), _secret("NVIDIA_API_KEY")


_client: LLMClient | None = None
_client_lock = threading.Lock()


def get_client() -> LLMClient:
    """Shared client; rebuilt when keys change (e.g. pasted into .env while the app is running)."""
    global _client
    keys = _keys()
    with _client_lock:
        if _client is None or (_client.groq_key, _client.gemini_key, _client.nvidia_key) != keys:
            _client = LLMClient()
    return _client
