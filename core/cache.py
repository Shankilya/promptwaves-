"""Deterministic disk cache for LLM responses."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from diskcache import Cache

import config

_CACHE: Cache | None = None


def _get_cache() -> Cache:
    global _CACHE
    if _CACHE is None:
        config.LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _CACHE = Cache(str(config.LLM_CACHE_DIR))
    return _CACHE


def make_cache_key(model: str, system_prompt: str, user_prompt: str, evidence: str = "") -> str:
    payload = json.dumps(
        {
            "model": model,
            "system": system_prompt,
            "user": user_prompt,
            "evidence": evidence,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached_json(key: str) -> dict[str, Any] | None:
    try:
        val = _get_cache().get(key)
        if isinstance(val, dict):
            return val
    except Exception:
        pass
    return None


def set_cached_json(key: str, value: dict[str, Any], expire_seconds: int = 86400) -> None:
    try:
        _get_cache().set(key, value, expire=expire_seconds)
    except Exception:
        pass
