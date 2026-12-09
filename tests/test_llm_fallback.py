"""Tests for 3-tier LLM fallback chain: Groq -> Gemini -> NVIDIA NIM."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import llm.client as client_mod


def test_groq_and_gemini_failure_falls_back_to_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        client_mod,
        "_call_groq",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("429 rate_limit exceeded")),
    )
    monkeypatch.setattr(
        client_mod,
        "_call_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("429 quota exhausted")),
    )
    monkeypatch.setattr(
        client_mod,
        "_call_nvidia",
        lambda model, *args, **kwargs: ({"ok": True, "source": "nvidia"}, '{"ok": true}', 20, 10),
    )

    client_mod._PROVIDER_COOLDOWN.clear()
    res = client_mod.call_llm_json(
        tier="strong",
        system_prompt="Return JSON",
        user_prompt="ping",
        use_cache=False,
    )
    assert res.ok is True
    assert res.provider == "nvidia"
    assert res.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert res.data == {"ok": True, "source": "nvidia"}
