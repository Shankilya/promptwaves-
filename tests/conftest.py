"""Test isolation: no test may read or write the real LLM disk cache, the real forecast log, or real API keys."""
import pytest

from core import forecast
from llm import client as llm_client


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    def mem_only_init(self):
        self._mem, self._disk = {}, None

    monkeypatch.setattr(llm_client._Cache, "__init__", mem_only_init)
    monkeypatch.setattr(forecast, "LOG_PATH", tmp_path / "forecasts.jsonl")
    monkeypatch.setattr(llm_client, "_client", None)
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY"):
        monkeypatch.setenv(k, "")
