import random
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import config
from core import risk

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)
TICKERS = list(config.UNIVERSE)


def _check_limits(w: dict[str, float]) -> None:
    assert all(v <= config.MAX_POSITION + 1e-9 for v in w.values())
    assert all(v >= config.MIN_POSITION - 1e-9 for v in w.values())
    assert sum(w.values()) <= config.MAX_INVESTED + 1e-9
    sec: dict[str, float] = {}
    for t, v in w.items():
        sec[config.UNIVERSE[t]] = sec.get(config.UNIVERSE[t], 0) + v
    assert all(v <= config.MAX_SECTOR + 1e-9 for v in sec.values())
    assert all(v >= 0 for v in w.values())  # long-only


@pytest.mark.parametrize("seed", range(200))
def test_limits_never_exceeded(seed):
    rnd = random.Random(seed)
    probs = {t: rnd.uniform(0.3, 0.95) for t in TICKERS}
    vols = {t: rnd.uniform(0.08, 0.6) for t in TICKERS}
    betas = {t: rnd.uniform(0.5, 1.6) for t in TICKERS}
    a = risk.target_weights(probs, vols, drawdown=rnd.uniform(0, 0.3),
                            stress_fn=lambda w, s: risk.stress_pnl(w, s, betas))
    _check_limits(a.weights)
    worst = min(risk.stress_pnl(a.weights, s, betas) for s in config.STRESS_SCENARIOS)
    assert worst >= -config.STRESS_WORST_MAX_LOSS - 1e-9


def test_below_threshold_gets_nothing():
    a = risk.target_weights({"TCS.NS": 0.54}, {"TCS.NS": 0.2})
    assert a.weights == {} and "no position" in a.log[0]


def test_sector_cap_logged():
    probs = {"HDFCBANK.NS": 0.9, "ICICIBANK.NS": 0.9, "SBIN.NS": 0.9}
    a = risk.target_weights(probs, {t: 0.1 for t in probs})
    assert abs(sum(a.weights.values()) - config.MAX_SECTOR) < 1e-9
    assert any("max per sector" in line for line in a.log)


def test_drawdown_rule_halves_weights():
    probs, vols = {"TCS.NS": 0.62}, {"TCS.NS": 0.5}
    base = risk.target_weights(probs, vols, drawdown=0.05).weights["TCS.NS"]
    cut = risk.target_weights(probs, vols, drawdown=0.20)
    assert cut.drawdown_halved and abs(cut.weights["TCS.NS"] - base / 2) < 1e-9


def test_paper_book_drawdown_tracks_peak():
    b = risk.PaperBook()
    b.rebalance({"TCS.NS": 0.10}, {"TCS.NS": 100.0}, {}, NOW)
    b.mark({"TCS.NS": 100.0}, NOW)
    assert abs(b.equity({"TCS.NS": 100.0}) - config.PAPER_CAPITAL_INR) < 1e-6
    # stock goes to zero: lose 10% of capital
    assert abs(b.drawdown({"TCS.NS": 0.0}) - 0.10) < 1e-9
    assert all(t.action.startswith("PAPER") for t in b.ledger)


def test_stress_rbi_hits_banks_harder_than_it():
    s = config.STRESS_SCENARIOS[1]
    assert risk.scenario_move("SBIN.NS", 1.0, s) < risk.scenario_move("TCS.NS", 1.0, s)


def test_var_and_vol_from_returns():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, 0.01, (120, 2)), columns=["TCS.NS", "ITC.NS"])
    m = risk.risk_metrics({"TCS.NS": 0.1, "ITC.NS": 0.1}, r, {"TCS.NS": 1, "ITC.NS": 1}, 1_000_000)
    assert 0 < m.var_1d_95_pct < 0.01 and 0 < m.ann_vol < 0.1 and abs(m.cash - 0.8) < 1e-9
