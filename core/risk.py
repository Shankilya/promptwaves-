"""Risk engine and PAPER portfolio. Long-only, no leverage, no shorting, no real orders anywhere.

Order of operations (every change is logged as a human-readable reason):
  1. vol-scaled sizing      raw_w = k * (p - 0.5) / ann_vol, only if p >= 0.55
  2. position limit          <= 10%
  3. sector limit            <= 30% (scaled pro-rata inside the sector)
  4. invested limit          <= 85% (>= 15% cash)
  5. drawdown control        halve all targets if paper equity is > 15% below its peak
  6. stress control          scale down if the worst stress scenario loses > 12% of capital
  7. minimum position        < 2% -> 0
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

import config


# ================================================================== sizing + limits
@dataclass
class Allocation:
    weights: dict[str, float]
    log: list[str] = field(default_factory=list)
    drawdown_halved: bool = False
    stress_scaled: bool = False


def _sector(t: str) -> str:
    return config.UNIVERSE.get(t, "Other")


def target_weights(probs: dict[str, float], ann_vol: dict[str, float], drawdown: float = 0.0,
                   stress_fn=None) -> Allocation:  # type: ignore[no-untyped-def]
    log: list[str] = []
    w: dict[str, float] = {}
    for t, p in sorted(probs.items()):
        vol = max(ann_vol.get(t, 0.3), 0.05)
        if p < config.OUTPERFORM_AT:
            log.append(f"{t}: P(beat NIFTY) {p:.1%} < {config.OUTPERFORM_AT:.0%} → no position")
            continue
        raw = config.SIZING_K * (p - 0.5) / vol
        w[t] = raw
        log.append(f"{t}: raw weight {raw:.1%} = {config.SIZING_K} × ({p:.3f} − 0.500) / vol {vol:.1%}")

    for t in list(w):
        if w[t] > config.MAX_POSITION:
            log.append(f"{t}: capped {w[t]:.1%} → {config.MAX_POSITION:.0%} (max per position)")
            w[t] = config.MAX_POSITION

    sectors: dict[str, list[str]] = {}
    for t in w:
        sectors.setdefault(_sector(t), []).append(t)
    for s, ts in sectors.items():
        tot = sum(w[t] for t in ts)
        if tot > config.MAX_SECTOR:
            f = config.MAX_SECTOR / tot
            for t in ts:
                w[t] *= f
            log.append(f"{s}: sector exposure {tot:.1%} → {config.MAX_SECTOR:.0%} (max per sector), "
                       f"scaled {', '.join(ts)} by {f:.2f}")

    tot = sum(w.values())
    if tot > config.MAX_INVESTED:
        f = config.MAX_INVESTED / tot
        w = {t: v * f for t, v in w.items()}
        log.append(f"Portfolio: invested {tot:.1%} → {config.MAX_INVESTED:.0%} (keep ≥ "
                   f"{1 - config.MAX_INVESTED:.0%} cash), all positions scaled by {f:.2f}")

    halved = False
    if drawdown > config.DRAWDOWN_HALVE_AT:
        w = {t: v / 2 for t, v in w.items()}
        halved = True
        log.append(f"Drawdown {drawdown:.1%} > {config.DRAWDOWN_HALVE_AT:.0%}: all target weights halved")

    scaled = False
    if stress_fn is not None and w:
        worst_name, worst = min(((s["name"], stress_fn(w, s)) for s in config.STRESS_SCENARIOS), key=lambda x: x[1])
        if worst < -config.STRESS_WORST_MAX_LOSS:
            f = config.STRESS_WORST_MAX_LOSS / -worst
            w = {t: v * f for t, v in w.items()}
            scaled = True
            log.append(f"Stress: worst case '{worst_name}' loses {-worst:.1%} > {config.STRESS_WORST_MAX_LOSS:.0%} "
                       f"of capital → book scaled by {f:.2f}")

    for t in list(w):
        if w[t] < config.MIN_POSITION:
            log.append(f"{t}: {w[t]:.1%} < {config.MIN_POSITION:.0%} minimum → dropped")
            del w[t]
    return Allocation(weights=w, log=log, drawdown_halved=halved, stress_scaled=scaled)


# ================================================================== stress + risk metrics
def scenario_move(t: str, beta: float, s: dict) -> float:
    sec = s["sectors"]
    sector_move = sec.get(_sector(t), sec.get("*", 0.0))
    return beta * s["market"] + sector_move


def stress_pnl(weights: dict[str, float], s: dict, betas: dict[str, float]) -> float:
    """Portfolio return (fraction of capital) under an instant shock. Cash is unaffected."""
    return sum(w * scenario_move(t, betas.get(t, 1.0), s) for t, w in weights.items())


def stress_table(weights: dict[str, float], betas: dict[str, float], capital: float) -> pd.DataFrame:
    rows = []
    for s in config.STRESS_SCENARIOS:
        r = stress_pnl(weights, s, betas)
        rows.append({"scenario": s["name"], "P&L %": r * 100, "P&L ₹": r * capital})
    return pd.DataFrame(rows)


@dataclass
class RiskMetrics:
    ann_vol: float
    var_1d_95_pct: float
    var_1d_95_inr: float
    beta: float
    invested: float
    cash: float
    sector_exposure: dict[str, float]


def risk_metrics(weights: dict[str, float], returns: pd.DataFrame, betas: dict[str, float],
                 capital: float) -> RiskMetrics:
    """returns: daily simple returns, columns = tickers (6-month live window)."""
    ts = [t for t in weights if t in returns.columns]
    w = np.array([weights[t] for t in ts])
    if len(ts) and len(returns) > 5:
        r = returns[ts].dropna()
        cov = np.cov(r.values, rowvar=False) if len(ts) > 1 else np.array([[r[ts[0]].var()]])
        ann_vol = float(np.sqrt(w @ cov @ w * 252))
        port = r.values @ w
        var = float(-np.percentile(port, (1 - config.VAR_CONFIDENCE) * 100))
    else:
        ann_vol, var = 0.0, 0.0
    sec: dict[str, float] = {}
    for t, v in weights.items():
        sec[_sector(t)] = sec.get(_sector(t), 0) + v
    inv = sum(weights.values())
    return RiskMetrics(ann_vol=ann_vol, var_1d_95_pct=max(var, 0.0), var_1d_95_inr=max(var, 0.0) * capital,
                       beta=sum(v * betas.get(t, 1.0) for t, v in weights.items()), invested=inv,
                       cash=1 - inv, sector_exposure=sec)


# ================================================================== paper book
@dataclass
class PaperTrade:
    ts: datetime
    ticker: str
    action: str  # PAPER BUY | PAPER SELL
    from_w: float
    to_w: float
    shares: float
    price: float
    reason: str


@dataclass
class PaperBook:
    """Hypothetical book kept in the user's session. Nothing here can place an order."""
    cash: float = float(config.PAPER_CAPITAL_INR)
    shares: dict[str, float] = field(default_factory=dict)
    peak: float = float(config.PAPER_CAPITAL_INR)
    equity_history: list[tuple[datetime, float]] = field(default_factory=list)
    ledger: list[PaperTrade] = field(default_factory=list)

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(n * prices.get(t, 0.0) for t, n in self.shares.items())

    def mark(self, prices: dict[str, float], now: datetime) -> float:
        eq = self.equity(prices)
        self.peak = max(self.peak, eq)
        self.equity_history.append((now, eq))
        return eq

    def drawdown(self, prices: dict[str, float]) -> float:
        eq = self.equity(prices)
        return max(0.0, 1 - eq / self.peak) if self.peak else 0.0

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        eq = self.equity(prices)
        return {t: n * prices.get(t, 0.0) / eq for t, n in self.shares.items() if n} if eq else {}

    def rebalance(self, targets: dict[str, float], prices: dict[str, float], reasons: dict[str, str],
                  now: datetime) -> list[PaperTrade]:
        eq = self.equity(prices)
        cur = self.weights(prices)
        trades: list[PaperTrade] = []
        for t in sorted(set(cur) | set(targets)):
            frm, to = cur.get(t, 0.0), targets.get(t, 0.0)
            if abs(to - frm) < 0.0025 or t not in prices:
                continue
            delta_sh = (to - frm) * eq / prices[t]
            self.shares[t] = self.shares.get(t, 0.0) + delta_sh
            self.cash -= delta_sh * prices[t]
            if abs(self.shares[t]) < 1e-9:
                del self.shares[t]
            trades.append(PaperTrade(ts=now, ticker=t, action="PAPER BUY" if delta_sh > 0 else "PAPER SELL",
                                     from_w=frm, to_w=to, shares=abs(delta_sh), price=prices[t],
                                     reason=reasons.get(t, "target weight change")))
        self.ledger.extend(trades)
        return trades
