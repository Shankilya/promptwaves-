"""Builds the PAPER portfolio from cached forecasts using live prices and the live 6-month window."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

import config
from core import risk
from data import market
from models import RunResult


@dataclass
class PortfolioView:
    weights: dict[str, float]
    allocation_log: list[str]
    trades: list[risk.PaperTrade]
    metrics: risk.RiskMetrics
    stress: pd.DataFrame
    equity: float
    drawdown: float
    drawdown_halved: bool
    stress_scaled: bool
    probs: dict[str, float]
    prices: dict[str, float]
    notes: list[str] = field(default_factory=list)


def _returns(tickers: list[str]) -> pd.DataFrame:
    cols = {}
    for t in tickers:
        df, _, _ = market.get_window(t)
        s = df["Close"].copy()
        s.index = s.index.date
        cols[t] = s
    return pd.DataFrame(cols).dropna().pct_change().dropna()


def build(runs: dict[str, RunResult], book: risk.PaperBook, now: datetime | None = None) -> PortfolioView:
    now = now or datetime.now(config.IST)
    notes: list[str] = []
    tickers = sorted(runs)
    probs = {t: runs[t].forecast.final_p for t in tickers}
    vols, betas, prices = {}, {}, {}
    for t in tickers:
        try:
            m = market.compute_metrics(t, with_info=False)
            vols[t], betas[t] = m.vol_60d, m.beta_6m
            prices[t] = market.get_live_quote(t).price
        except Exception as e:  # noqa: BLE001
            notes.append(f"{t}: market data unavailable ({e}); excluded from the book")
            probs.pop(t, None)
    dd = book.drawdown(prices)
    alloc = risk.target_weights(probs, vols, dd, stress_fn=lambda w, s: risk.stress_pnl(w, s, betas))
    reasons = {}
    for t in set(probs) | set(book.shares):
        tw = alloc.weights.get(t, 0.0)
        last = next((line for line in reversed(alloc.log) if line.startswith(t)), "")
        reasons[t] = f"P(beat NIFTY) {probs.get(t, 0):.1%} → target {tw:.1%}" + (f" · {last}" if last else "")
    trades = book.rebalance(alloc.weights, prices, reasons, now)
    equity = book.mark(prices, now)
    returns = _returns(list(alloc.weights)) if alloc.weights else pd.DataFrame()
    metrics = risk.risk_metrics(alloc.weights, returns, betas, equity)
    stress = risk.stress_table(alloc.weights, betas, equity)
    return PortfolioView(weights=alloc.weights, allocation_log=alloc.log, trades=trades, metrics=metrics,
                         stress=stress, equity=equity, drawdown=book.drawdown(prices),
                         drawdown_halved=alloc.drawdown_halved, stress_scaled=alloc.stress_scaled,
                         probs=probs, prices=prices, notes=notes)
