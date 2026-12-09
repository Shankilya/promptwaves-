from datetime import datetime, timedelta, timezone

from core.forecast import combine, log_forecast, momentum_prior, resolve_and_score
from models import Forecast, Metrics

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


def _m(rel4, rel12, vd=0.015):
    return Metrics(ticker="X.NS", ret_4w=rel4, ret_3m=rel12, bench_ret_4w=0, bench_ret_3m=0, rel_ret_4w=rel4,
                   rel_ret_3m=rel12, vol_20d=0.2, vol_60d=0.2, vol_daily=vd, beta_6m=1, max_drawdown_6m=-0.1,
                   dist_from_high_6m=-0.05, fetched_at=NOW)


def test_prior_bounds_and_sign():
    assert momentum_prior(_m(0, 0))[0] == 0.5
    assert 0.5 < momentum_prior(_m(0.05, 0.1))[0] <= 0.62
    assert 0.38 <= momentum_prior(_m(-0.5, -0.9))[0] < 0.5


def test_adjustment_bounded_and_needs_citations():
    assert combine(0.5, 40, 2)[1] == 15
    assert combine(0.5, -40, 2)[1] == -15
    assert combine(0.5, 10, 0) == (0.5, 0.0, "neutral")
    assert combine(0.5, 8, 1)[2] == "outperform"
    assert combine(0.5, -6, 1)[2] == "underperform"


def test_brier_scoring(tmp_path):
    p = tmp_path / "f.jsonl"
    old = Forecast(ticker="X.NS", prior_p=0.5, final_p=0.7, created_at=NOW - timedelta(days=40),
                   price_at_forecast=100, benchmark_at_forecast=100)
    new = Forecast(ticker="Y.NS", prior_p=0.5, final_p=0.6, created_at=NOW, price_at_forecast=100,
                   benchmark_at_forecast=100)
    log_forecast(old, p)
    log_forecast(new, p)
    r = resolve_and_score(lambda t, d: 110.0 if t == "X.NS" else 100.0, now=NOW, path=p)
    assert len(r["resolved"]) == 1 and abs(r["brier"] - 0.09) < 1e-9
    assert len(r["pending"]) == 1
