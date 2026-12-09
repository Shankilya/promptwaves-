"""Regression tests for bugs found in the full test pass (one test per bug)."""
import math
from datetime import datetime, timezone

import pytest

from agents import explainer
from agents.classifier import LLMClassifier
from core import citations, forecast, pipeline
from core.feed import FeedStore
from data import market, news
from llm import client as llm_client
from llm.client import CallMeta
from models import Document, Forecast, Metrics, Quote

NOW = datetime.now(timezone.utc)


# ---------------------------------------------------------------- forecast maths
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "nan", "abc", None])
def test_combine_rejects_non_finite_adjustment(bad):
    final, adj, _ = forecast.combine(0.5, bad, 3)
    assert adj == 0.0 and final == 0.5 and math.isfinite(final)


# ---------------------------------------------------------------- feed IDs
def test_reset_never_reuses_ids():
    fs = FeedStore()
    a = fs.add(Document(title="a", text="A.", source_name="x", source_type="other_news", fetched_at=NOW))
    fs.reset()
    b = fs.add(Document(title="b", text="B.", source_name="x", source_type="other_news", fetched_at=NOW))
    assert a.id != b.id


def test_classifier_verdict_does_not_leak_to_a_different_doc_with_same_id():
    class LLM:
        available = True

        def complete_json(self, step, system, user, tier="fast", max_tokens=0):
            return {"results": [{"id": "D1", "is_rumour": True, "reason": "r"}]}, CallMeta(step=step, ok=True)

    clf = LLMClassifier(LLM())  # type: ignore[arg-type]
    d1 = Document(id="D1", title="rumour", text="Unconfirmed chatter.", source_name="x", source_type="other_news",
                  fetched_at=NOW)
    clf.prefetch([d1])
    assert clf(d1)["is_rumour"] is True
    other = d1.model_copy(update={"title": "RBI policy", "text": "The RBI kept rates unchanged."})
    assert clf(other) is None


# ---------------------------------------------------------------- LLM client
def test_client_picks_up_keys_added_after_start(monkeypatch):
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY"):
        monkeypatch.setenv(k, "")
    monkeypatch.setattr(llm_client, "_client", None)
    assert not llm_client.get_client().available
    monkeypatch.setenv("GEMINI_API_KEY", '  "abc123"  ')
    c = llm_client.get_client()
    assert c.available and c.gemini_key == "abc123"


@pytest.mark.parametrize("msg,skip", [
    ("Error code: 429 - rate limit", True), ("Error code: 401 - Invalid API Key", True),
    ("404 model `x` does not exist", True), ("400 API key not valid", True),
    ("ReadTimeout", True), ("504 DEADLINE_EXCEEDED", True), ("Connection reset", False),
    ("unparseable", False)])
def test_non_retriable_errors_skip_provider(msg, skip):
    assert llm_client._skip_provider(RuntimeError(msg)) is skip


def test_bad_key_does_not_retry(monkeypatch):
    c = llm_client.LLMClient()
    c.groq_key, c.gemini_key, c.nvidia_key = "k", None, None
    calls = []

    def boom(*a):
        calls.append(1)
        raise RuntimeError("Error code: 401 - Invalid API Key")

    monkeypatch.setattr(c, "_groq_call", boom)
    data, meta = c.complete_json("x", "sys-regression", "user-regression")
    assert data is None and len(calls) == 1 and "401" in meta.error


# ---------------------------------------------------------------- invented numbers in free text
def test_strip_unsupported_drops_only_bad_sentences():
    out, n = citations.strip_unsupported("Volatility is 21.4% here. It will surely rise 37%. Momentum is weak.",
                                         {21.4})
    assert n == 1 and "37" not in out and "21.4" in out and "Momentum" in out


def test_explainer_number_check():
    f = Forecast(ticker="TCS.NS", prior_p=0.55, final_p=0.58, created_at=NOW)
    ok = "About 58 out of 100 would beat the index; about 42 would not."
    assert not explainer.has_unsupported_numbers(ok, ["Short 4 weeks."], f, [])
    assert explainer.has_unsupported_numbers("About 72 out of 100 would.", [], f, [])
    assert explainer.has_unsupported_numbers("A good chance.", [], f, [])  # probability missing


# ---------------------------------------------------------------- pipeline-level
def _m(t):
    return Metrics(ticker=t, ret_4w=0.03, ret_3m=0.05, bench_ret_4w=0.01, bench_ret_3m=0.02, rel_ret_4w=0.02,
                   rel_ret_3m=0.03, vol_20d=0.2, vol_60d=0.22, vol_daily=0.014, beta_6m=1.1,
                   max_drawdown_6m=-0.1, dist_from_high_6m=-0.03, fetched_at=NOW)


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setattr(market, "compute_metrics", lambda t, **k: _m(t))
    monkeypatch.setattr(market, "get_live_quote", lambda t: Quote(ticker=t, price=100.0, change_pct=0, as_of=NOW))
    monkeypatch.setattr(news, "get_company_news", lambda t: [])
    monkeypatch.setattr(news, "get_macro_news", lambda: [])
    fs = FeedStore()
    for t in ("TCS.NS", "HDFCBANK.NS"):
        fs.add(market.metrics_to_document(_m(t)))
    fs.add(Document(ticker="HDFCBANK.NS", title="HDFC update", source_name="Mint", source_domain="livemint.com",
                    source_type="reputable_news", published_at=NOW, fetched_at=NOW,
                    text="HDFC Bank loans grew 18% year on year."))
    return fs


class JudgeLLM:
    available = True

    def __init__(self, judge):
        self.judge = judge

    def complete_json(self, step, system, user, tier="strong", max_tokens=0):
        meta = CallMeta(step=step, provider="fake", model="fake", ok=True)
        if step == "judge":
            return self.judge, meta
        return {"claims": [], "points": [], "rebuttal": [], "results": [], "summary": "",
                "what_could_go_wrong": []}, meta


def test_reason_citing_another_stock_is_dropped(live):
    cross = {"text": "Loans grew 18%", "passage_id": "D3:P1", "quote": "HDFC Bank loans grew 18% year on year"}
    llm = JudgeLLM({"adjustment_pp": 10, "thesis": "x", "key_reasons": [cross], "what_would_change_my_mind": []})
    r = pipeline.run_analysis("TCS.NS", live, llm=llm, log=False)  # type: ignore[arg-type]
    assert not r.forecast.key_reasons and r.forecast.adjustment_pp == 0
    assert any(d["claim"]["fail_reason"] == "UNKNOWN_OR_UNVERIFIED_SOURCE" for d in r.dropped)


def test_judge_thesis_invented_number_removed(live):
    j = {"adjustment_pp": 0, "thesis": "Momentum is modest. Expect a 37% rally by March.",
         "key_reasons": [], "what_would_change_my_mind": ["A 99% crash", "Weaker results"]}
    r = pipeline.run_analysis("TCS.NS", live, llm=JudgeLLM(j), log=False)  # type: ignore[arg-type]
    assert "37" not in r.forecast.thesis and "Momentum is modest." in r.forecast.thesis
    assert r.forecast.what_would_change_my_mind == ["Weaker results"]


def test_rate_limited_model_cools_down(monkeypatch):
    c = llm_client.LLMClient()
    c.groq_key, c.gemini_key, c.nvidia_key = "g", None, "n"
    calls = []

    def groq(*a):
        calls.append("groq")
        raise RuntimeError("Error code: 429 - rate limit")

    monkeypatch.setattr(c, "_groq_call", groq)
    monkeypatch.setattr(c, "_nvidia_call", lambda *a: (calls.append("nvidia") or '{"ok": 1}', 1, 1))
    c.complete_json("a", "s", "cooldown-1")
    c.complete_json("b", "s", "cooldown-2")
    # call 1: both Groq models rate-limited -> NVIDIA; call 2: Groq still cooling down -> straight to NVIDIA
    assert calls == ["groq", "groq", "nvidia", "nvidia"]


def test_gemini_falls_back_when_thinking_level_rejected(monkeypatch):
    from types import SimpleNamespace
    c = llm_client.LLMClient()
    c.groq_key, c.gemini_key, c.nvidia_key = None, "m", None
    seen = []

    def gen(model, contents, config):
        seen.append(config.thinking_config is not None)
        if config.thinking_config is not None:
            raise RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported for this model")
        return SimpleNamespace(text='{"ok": 1}', usage_metadata=None)

    c._gemini = SimpleNamespace(models=SimpleNamespace(generate_content=gen))
    data, meta = c.complete_json("t", "s", "gemini-thinking-1")
    assert data == {"ok": 1} and seen == [True, False] and c._gemini_thinking_cfg is False


def test_unicode_hyphen_labels_and_source_dates_are_not_invented_numbers():
    d = Document(id="D1", ticker="TCS.NS", title="t", source_name="Mint", source_type="reputable_news",
                 status="verified", fetched_at=NOW, published_at=datetime(2026, 12, 9, 6, 0, tzinfo=timezone.utc),
                 text="TCS 6‑month beta is 1.25. Shares slipped 1% as gains faded.")
    from core.feed import split_passages
    d.passages = split_passages("D1", d.text)
    from models import Claim
    ok1 = Claim(text="TCS's 6‑month beta is 1.25", passage_id="D1:P1", quote="6‑month beta is 1.25")
    ok2 = Claim(text="On 9 Dec 2026 shares slipped 1%", passage_id="D1:P1", quote="Shares slipped 1% as gains faded")
    bad = Claim(text="Shares slipped 4% on 9 Dec 2026", passage_id="D1:P1", quote="Shares slipped 1% as gains faded")
    kept, dropped = citations.verify_claims([ok1, ok2, bad], [d])
    assert len(kept) == 2 and dropped[0].fail_reason.startswith("UNSUPPORTED_NUMBER (4)")


def test_short_groq_wait_is_waited_out_on_same_model(monkeypatch):
    c = llm_client.LLMClient()
    c.groq_key, c.gemini_key, c.nvidia_key = "g", None, None
    calls = []
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: calls.append(f"sleep{s:.1f}"))

    def groq(model, *a):
        calls.append(model)
        if len(calls) == 1:
            raise RuntimeError("Error code: 429 - Rate limit reached. Please try again in 1.2s.")
        return '{"ok": 1}', 1, 1

    monkeypatch.setattr(c, "_groq_call", groq)
    data, meta = c.complete_json("t", "s", "short-wait-1")
    assert data == {"ok": 1} and calls == ["openai/gpt-oss-120b", "sleep1.4", "openai/gpt-oss-120b"]


def test_parse_json_ignores_reasoning_block():
    raw = '<think>The user wants {"maybe": 1} ... let me think</think>\n{"summary": "ok", "n": 2}'
    assert llm_client.parse_json(raw) == {"summary": "ok", "n": 2}
    assert llm_client.parse_json("<think>never closed {\"a\": 1}") is None


def test_cached_answer_from_fallback_model_is_reused_before_calling_primary(monkeypatch):
    c = llm_client.LLMClient()
    c.groq_key, c.gemini_key, c.nvidia_key = "g", None, None
    calls = []

    def groq(model, *a):
        calls.append(model)
        if model.endswith("120b") and len(calls) == 1:
            raise RuntimeError("Error code: 429 - rate limit. Please try again in 30s")
        return '{"from": "%s"}' % model, 1, 1

    monkeypatch.setattr(c, "_groq_call", groq)
    first, _ = c.complete_json("t", "s", "determinism-1")
    c._cooldown.clear()  # the primary model is free again
    second, meta = c.complete_json("t", "s", "determinism-1")
    assert first == second == {"from": "openai/gpt-oss-20b"} and meta.cached and len(calls) == 2


def test_parallel_threads_share_one_gemini_client(monkeypatch):
    import threading
    import time as _t
    from types import SimpleNamespace

    from google import genai
    made = []

    def slow_client(**kw):
        _t.sleep(0.05)  # widen the race window
        made.append(1)
        return SimpleNamespace(models=SimpleNamespace(
            generate_content=lambda **k: SimpleNamespace(text='{"ok": 1}', usage_metadata=None)))

    monkeypatch.setattr(genai, "Client", slow_client)
    c = llm_client.LLMClient()
    c.gemini_key = "m"
    ts = [threading.Thread(target=c._gemini_call, args=("gemini-x", "s", "u", 10)) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(made) == 1


def test_failed_debate_agent_falls_back_to_verified_pool_claims(live):
    from models import Claim
    m = "4-week return"
    p = next(p for d in live.docs.values() if d.ticker == "TCS.NS" for p in d.passages if p.text.startswith(m))

    class LLM(JudgeLLM):
        def complete_json(self, step, system, user, tier="strong", max_tokens=0):
            meta = CallMeta(step=step, provider="fake", model="fake", ok=True)
            if step == "extract":
                return {"claims": [{"text": "Relative momentum is positive", "passage_id": p.id,
                                    "quote": p.text[:40], "stance": "bull"}]}, meta
            if step.startswith("debate"):
                return None, CallMeta(step=step, error="429")
            return super().complete_json(step, system, user, tier, max_tokens)

    r = pipeline.run_analysis("TCS.NS", live, llm=LLM({}), log=False)  # type: ignore[arg-type]
    bull = r.arguments["bull"]
    assert bull.fallback and bull.points and all(isinstance(c, Claim) and c.verified for c in bull.points)
