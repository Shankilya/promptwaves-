"""Persistent disk cache helper for LLM responses."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import diskcache

from config import LLM_CACHE_DIR

_cache: diskcache.Cache | None = None


def _get_cache() -> diskcache.Cache:
    global _cache
    if _cache is None:
        LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache = diskcache.Cache(str(LLM_CACHE_DIR))
    return _cache


def make_cache_key(model: str, system_prompt: str, user_prompt: str) -> str:
    """Compute deterministic cache key from model, system prompt, and user payload."""
    payload = json.dumps(
        {"model": model, "system": system_prompt, "user": user_prompt},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached_llm_response(key: str) -> dict[str, Any] | None:
    try:
        val = _get_cache().get(key)
        return val if isinstance(val, dict) else None
    except Exception:
        return None


def set_cached_llm_response(key: str, value: dict[str, Any], expire: int = 86400) -> None:
    try:
        _get_cache().set(key, value, expire=expire)
    except Exception:
        pass
