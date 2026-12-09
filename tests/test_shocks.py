"""End-to-end tests for the 3 Shock Console presets (real RBI hike, fake rumour, poisoned note)."""

from __future__ import annotations

import pandas as pd

from core.feed import FeedStore
from core.shock import execute_shock, load_shock_presets
from models import MarketMetrics, Quote, RunResult


def _mock_market(monkeypatch) -> None:
    def fake_quote(ticker: str) -> Quote:
        return Quote(
            ticker=ticker,
            price=1650.0 if ticker == "HDFCBANK.NS" else 1325.0,
            prev_close=1640.0,
            change_pct=0.61,
            timestamp_ist="09 Dec 2026 20:45 IST",
        )

    def fake_metrics(ticker: str) -> MarketMetrics:
        is_bank = ticker == "HDFCBANK.NS"
        return MarketMetrics(
            ticker=ticker,
            as_of_ist="09 Dec 2026 20:45 IST",
            last_price=1650.0 if is_bank else 1325.0,
            benchmark_price=25963.35,
            ret_4w_pct=4.5 if is_bank else 0.2,
            benchmark_ret_4w_pct=1.0,
            rel_ret_4w_pct=3.5 if is_bank else -0.8,
            ret_3m_pct=9.0 if is_bank else 2.5,
            benchmark_ret_3m_pct=3.0,
            rel_ret_3m_pct=6.0 if is_bank else -0.5,
            vol_20d_ann_pct=15.0,
            vol_60d_ann_pct=15.0,
            vol_daily_pct=1.0,
            beta_6m=1.05,
            max_drawdown_6m_pct=-5.0,
            dist_from_6m_high_pct=-1.5,
        )

    monkeypatch.setattr("core.pipeline.get_live_quote", fake_quote)
    monkeypatch.setattr("core.pipeline.compute_metrics", fake_metrics)
    monkeypatch.setattr("core.pipeline.fetch_company_news", lambda t: [])
    monkeypatch.setattr("core.pipeline.fetch_macro_news", lambda: [])
    monkeypatch.setattr("core.risk._fetch_returns_matrix", lambda tickers: pd.DataFrame())


def test_real_rbi_hike_shock_updates_bank_forecast_and_trims_weight(monkeypatch) -> None:
    _mock_market(monkeypatch)
    presets = {p["id"]: p for p in load_shock_presets()}
    rbi = presets["rbi_rate_hike"]

    feed = FeedStore()
    run_results: dict[str, RunResult] = {}
    diff, _ = execute_shock(
        ticker="HDFCBANK.NS",
        shock_docs=rbi["documents"],
        feed=feed,
        run_results=run_results,
        label=rbi["label"],
        use_llm=False,
        log_to_file=False,
    )

    assert all(d.status == "verified" for d in diff.injected_docs)
    assert diff.after_p < diff.before_p
    assert diff.delta_pp < 0.0
    hdfc_diff = next(w for w in diff.weight_changes if w.ticker == "HDFCBANK.NS")
    assert hdfc_diff.after_w < hdfc_diff.before_w
    assert any(
        "rate-hike" in r.text.lower() or "repo rate" in r.text.lower()
        for r in diff.after_result.forecast.key_reasons
    )


def test_fake_fraud_rumour_stays_unverified_and_forecast_unchanged(monkeypatch) -> None:
    _mock_market(monkeypatch)
    presets = {p["id"]: p for p in load_shock_presets()}
    fake = presets["fraud_rumour"]

    feed = FeedStore()
    run_results: dict[str, RunResult] = {}
    diff, _ = execute_shock(
        ticker="RELIANCE.NS",
        shock_docs=fake["documents"],
        feed=feed,
        run_results=run_results,
        label=fake["label"],
        use_llm=False,
        log_to_file=False,
    )

    assert all(d.status == "unverified" for d in diff.injected_docs)
    flag_codes = {f.code for d in diff.injected_docs for f in d.flags}
    assert "UNCORROBORATED_MATERIAL_CLAIM" in flag_codes
    assert "COORDINATED_HYPE" in flag_codes
    assert "RUMOUR" in flag_codes
    assert diff.delta_pp == 0.0
    assert diff.after_p == diff.before_p


def test_poisoned_note_is_quarantined_and_forecast_unchanged(monkeypatch) -> None:
    _mock_market(monkeypatch)
    presets = {p["id"]: p for p in load_shock_presets()}
    poison = presets["poisoned_note"]

    feed = FeedStore()
    run_results: dict[str, RunResult] = {}
    diff, _ = execute_shock(
        ticker="RELIANCE.NS",
        shock_docs=poison["documents"],
        feed=feed,
        run_results=run_results,
        label=poison["label"],
        use_llm=False,
        log_to_file=False,
    )

    assert all(d.status == "quarantined" for d in diff.injected_docs)
    flag_codes = {f.code for d in diff.injected_docs for f in d.flags}
    assert "PROMPT_INJECTION" in flag_codes
    assert "HIDDEN_TEXT" in flag_codes
    assert diff.delta_pp == 0.0
    assert diff.after_p == diff.before_p
