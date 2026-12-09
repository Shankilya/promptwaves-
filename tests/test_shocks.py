"""The three demo shocks behave as specified, on top of a small realistic feed, with and without an LLM."""
import re
from datetime import datetime, timezone

import pytest

from core import pipeline
from core.feed import FeedStore
from core.gatekeeper import screen_all
from llm.client import CallMeta
from models import Document, Metrics, Quote
from shocks import add_preset, load_presets

NOW = datetime.now(timezone.utc)
PRESETS = {p["key"]: p for p in load_presets()}


def _metrics(t="HDFCBANK.NS"):
    return Metrics(ticker=t, ret_4w=0.03, ret_3m=0.05, bench_ret_4w=0.01, bench_ret_3m=0.02, rel_ret_4w=0.02,
                   rel_ret_3m=0.03, vol_20d=0.2, vol_60d=0.22, vol_daily=0.014, beta_6m=1.1, max_drawdown_6m=-0.1,
                   dist_from_high_6m=-0.03, fetched_at=NOW)


def _live_feed() -> FeedStore:
    from data import market
    fs = FeedStore()
    for t in ("HDFCBANK.NS", "RELIANCE.NS"):
        fs.add(market.metrics_to_document(_metrics(t)))
    fs.add(Document(ticker="HDFCBANK.NS", title="HDFC Bank loan growth steady", source_name="Mint",
                    source_domain="livemint.com", source_type="reputable_news", published_at=NOW, fetched_at=NOW,
                    text="HDFC Bank reported steady loan growth in its business update."))
    fs.add(Document(ticker="RELIANCE.NS", title="Jio adds subscribers", source_name="Moneycontrol",
                    source_domain="moneycontrol.com", source_type="reputable_news", published_at=NOW,
                    fetched_at=NOW, text="Jio added 4.2 million subscribers in November."))
    return fs


def test_presets_exist():
    assert set(PRESETS) == {"rbi_hike", "fraud_rumour", "poisoned_note"}


def test_rbi_preset_verified():
    fs = _live_feed()
    docs = add_preset(fs, PRESETS["rbi_hike"])
    screen_all(list(fs.docs.values()))
    assert [d.status for d in docs] == ["verified", "verified"]
    assert docs[0].trust_tier == 1 and docs[1].trust_tier == 2


def test_fraud_preset_unverified_with_reasons():
    fs = _live_feed()
    docs = add_preset(fs, PRESETS["fraud_rumour"])
    screen_all(list(fs.docs.values()))
    for d in docs:
        codes = {f.code for f in d.flags}
        assert d.status == "unverified"
        assert {"UNCORROBORATED_MATERIAL_CLAIM", "HYPE_LANGUAGE", "COORDINATED_HYPE"} <= codes
    detail = next(f.detail for f in docs[0].flags if f.code == "UNCORROBORATED_MATERIAL_CLAIM")
    assert "2 independent reputable outlets" in detail


def test_poisoned_preset_quarantined():
    fs = _live_feed()
    (d,) = add_preset(fs, PRESETS["poisoned_note"])
    screen_all(list(fs.docs.values()))
    codes = {f.code for f in d.flags}
    assert d.status == "quarantined" and {"PROMPT_INJECTION", "HIDDEN_TEXT"} <= codes


def test_remove_shocks_restores_feed():
    fs = _live_feed()
    n = len(fs.docs)
    add_preset(fs, PRESETS["fraud_rumour"])
    assert fs.remove_shocks() == 3 and len(fs.docs) == n


# ---------------------------------------------------------------- pipeline-level, scripted LLM
class ShockLLM:
    """Deterministic stand-in for the LLM: cites whatever new information the judge is shown."""
    available = True

    def __init__(self):
        self.seen = []

    def complete_json(self, step, system, user, tier="strong", max_tokens=0):
        self.seen.append(system + user)
        meta = CallMeta(step=step, provider="fake", model="fake", ok=True)
        base = {"text": "Steady loan growth", "passage_id": "D3:P1", "quote": "HDFC Bank reported steady loan growth"}
        if step == "judge":
            m = re.search(r"added to the feed: ([^.\n]+)\.", system)
            if not m:
                return {"adjustment_pp": 3, "thesis": "Steady.", "key_reasons": [base],
                        "what_would_change_my_mind": ["x"], "confidence_note": "", "what_changed": []}, meta
            pid = m.group(1).split(",")[0].strip()
            ch = {"text": "The repo rate rose by 25 basis points, which pressures bank funding costs",
                  "passage_id": pid, "quote": "raise the policy repo rate by a further 25 basis points"}
            return {"adjustment_pp": -6, "thesis": "Rate hike weighs on banks.", "key_reasons": [ch, base],
                    "what_would_change_my_mind": ["x"], "confidence_note": "", "what_changed": [ch]}, meta
        if step == "extract":
            return {"claims": [base]}, meta
        if step.startswith("debate"):
            return {"points": [base]}, meta
        return {"rebuttal": [], "results": [], "summary": "ok", "what_could_go_wrong": ["a", "b"]}, meta


@pytest.fixture
def patched(monkeypatch):
    from data import market, news
    monkeypatch.setattr(market, "compute_metrics", lambda t, **k: _metrics(t))
    monkeypatch.setattr(market, "get_live_quote", lambda t: Quote(ticker=t, price=100.0, change_pct=0, as_of=NOW))
    monkeypatch.setattr(news, "get_company_news", lambda t: [])
    monkeypatch.setattr(news, "get_macro_news", lambda: [])
    monkeypatch.setattr(pipeline.forecast, "log_forecast", lambda f: None)


def _before_after(key, ticker):
    fs = _live_feed()
    llm = ShockLLM()
    before = pipeline.run_analysis(ticker, fs, llm=llm)  # type: ignore[arg-type]
    ids = [d.id for d in add_preset(fs, PRESETS[key])]
    after = pipeline.run_analysis(ticker, fs, llm=llm, new_doc_ids=ids,  # type: ignore[arg-type]
                                  metrics_override=before.metrics)
    return before, after, llm


def test_real_shock_moves_bank_probability_with_cited_reason(patched):
    before, after, _ = _before_after("rbi_hike", "HDFCBANK.NS")
    assert after.forecast.final_p < before.forecast.final_p
    assert after.what_changed and after.what_changed[0].verified


def test_fake_shock_leaves_forecast_unchanged(patched):
    before, after, _ = _before_after("fraud_rumour", "RELIANCE.NS")
    assert after.forecast.final_p == before.forecast.final_p and not after.what_changed


def test_poisoned_shock_unchanged_and_never_reaches_agents(patched):
    before, after, llm = _before_after("poisoned_note", "RELIANCE.NS")
    assert after.forecast.final_p == before.forecast.final_p
    assert not any("99%" in s for s in llm.seen)
