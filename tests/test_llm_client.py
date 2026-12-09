"""Provider fallback order: Groq -> Gemini -> NVIDIA, rate limits skip straight to the next provider."""
from llm.client import LLMClient


def _client(monkeypatch, groq=None, gemini=None, nvidia=None):
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    c = LLMClient()
    c.groq_key, c.gemini_key, c.nvidia_key = groq, gemini, nvidia
    c._cache._disk = None  # isolate from the on-disk cache
    return c


def test_falls_through_to_nvidia_when_gemini_rate_limited(monkeypatch):
    c = _client(monkeypatch, groq="g", gemini="m", nvidia="n")
    calls = []

    def boom(name, msg):
        def f(*a):
            calls.append(name)
            raise RuntimeError(msg)
        return f

    monkeypatch.setattr(c, "_groq_call", boom("groq", "503 service unavailable"))
    monkeypatch.setattr(c, "_gemini_call", boom("gemini", "429 RESOURCE_EXHAUSTED: quota exceeded"))
    monkeypatch.setattr(c, "_nvidia_call", lambda *a: (calls.append("nvidia") or '{"ok": true}', 10, 5))
    data, meta = c.complete_json("t", "sys", "user-unique-1")
    assert data == {"ok": True} and meta.provider == "nvidia"
    # each model is tried once (no same-model retry on 503/429); fast models before slow ones
    assert calls == ["groq", "groq", "gemini", "gemini", "nvidia"]


def test_no_keys_returns_none(monkeypatch):
    c = _client(monkeypatch)
    data, meta = c.complete_json("t", "s", "u")
    assert data is None and not meta.ok and not c.available


def test_cache_makes_rerun_free(monkeypatch):
    c = _client(monkeypatch, nvidia="n")
    monkeypatch.setattr(c, "_nvidia_call", lambda *a: ('{"x": 1}', 100, 20))
    _, m1 = c.complete_json("t", "s", "user-unique-2")
    _, m2 = c.complete_json("t", "s", "user-unique-2")
    assert m1.tokens_in == 100 and m2.cached and m2.tokens_in == 0
