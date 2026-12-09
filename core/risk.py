"""Deterministic risk engine, vol-scaled sizing, portfolio limits, VaR, stress tests, and paper ledger."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pandas as pd

from config import (
    BENCHMARK_TICKER,
    DRAWDOWN_LIMIT,
    INITIAL_PAPER_CAPITAL_INR,
    IST,
    MAX_INVESTED_WEIGHT,
    MAX_POSITION_WEIGHT,
    MAX_SECTOR_WEIGHT,
    MIN_POSITION_WEIGHT,
    OUTPERFORM_THRESHOLD,
    STRESS_MAX_LOSS_LIMIT,
    UNIVERSE,
    VOL_SCALE_K,
)
from data.market import get_window
from models import (
    Forecast,
    LedgerEntry,
    MarketMetrics,
    PortfolioState,
    Position,
    StressTestResult,
)


def _fetch_returns_matrix(tickers: list[str]) -> pd.DataFrame:
    """Fetch 6-month daily returns matrix for given tickers from live market windows."""
    if not tickers:
        return pd.DataFrame()
    series_map: dict[str, pd.Series] = {}
    for t in tickers:
        try:
            df, _, _ = get_window(t, period="6mo", interval="1d")
            if not df.empty and "Close" in df.columns:
                series_map[t] = df["Close"].pct_change().dropna()
        except Exception:
            continue
    if not series_map:
        return pd.DataFrame()
    return pd.DataFrame(series_map).dropna(how="all").fillna(0.0)


def _apply_limits(
    raw_weights: dict[str, float],
    sectors: dict[str, str],
    drawdown_from_peak: float,
) -> tuple[dict[str, float], list[str], bool]:
    """Apply position, sector, cash, min-position, and drawdown limits in strict order."""
    weights = {t: max(0.0, w) for t, w in raw_weights.items() if w > 0.0}
    logs: list[str] = []

    # 1. Max single-position limit (10%)
    for t in list(weights.keys()):
        if weights[t] > MAX_POSITION_WEIGHT:
            old = weights[t]
            weights[t] = MAX_POSITION_WEIGHT
            logs.append(
                f"{t} clipped from {old*100:.1f}% to {MAX_POSITION_WEIGHT*100:.1f}% "
                f"(max {MAX_POSITION_WEIGHT*100:.0f}% position limit)."
            )

    # 2. Max sector limit (30%)
    sector_totals: dict[str, float] = {}
    for t, w in weights.items():
        sec = sectors.get(t, "Other")
        sector_totals[sec] = sector_totals.get(sec, 0.0) + w

    for sec, tot in sector_totals.items():
        if tot > MAX_SECTOR_WEIGHT + 1e-9:
            scale = MAX_SECTOR_WEIGHT / tot
            for t in list(weights.keys()):
                if sectors.get(t, "Other") == sec:
                    weights[t] *= scale
            logs.append(
                f"Sector '{sec}' scaled from {tot*100:.1f}% to {MAX_SECTOR_WEIGHT*100:.1f}% "
                f"(max {MAX_SECTOR_WEIGHT*100:.0f}% sector limit)."
            )

    # 3. Max invested weight (85% -> >=15% cash)
    total_inv = sum(weights.values())
    if total_inv > MAX_INVESTED_WEIGHT + 1e-9:
        scale = MAX_INVESTED_WEIGHT / total_inv
        for t in list(weights.keys()):
            weights[t] *= scale
        logs.append(
            f"Total invested weight scaled from {total_inv*100:.1f}% to {MAX_INVESTED_WEIGHT*100:.1f}% "
            f"(>= {(1-MAX_INVESTED_WEIGHT)*100:.0f}% cash reserve limit)."
        )

    # 4. Min position threshold (2% -> smaller dropped to 0)
    for t in list(weights.keys()):
        if 0.0 < weights[t] < MIN_POSITION_WEIGHT - 1e-9:
            old = weights[t]
            weights[t] = 0.0
            logs.append(
                f"{t} dropped from {old*100:.2f}% to 0.0% "
                f"(below {MIN_POSITION_WEIGHT*100:.0f}% min position size)."
            )

    weights = {t: w for t, w in weights.items() if w > 0.0}

    # 5. Drawdown control (>15% drawdown from peak -> halve all target weights)
    drawdown_halved = False
    if drawdown_from_peak > DRAWDOWN_LIMIT:
        drawdown_halved = True
        for t in list(weights.keys()):
            weights[t] *= 0.5
        logs.append(
            f"Drawdown control triggered ({drawdown_from_peak*100:.1f}% > {DRAWDOWN_LIMIT*100:.0f}%): "
            f"all target weights halved."
        )

    return weights, logs, drawdown_halved


def compute_stress_tests(
    weights: dict[str, float],
    sectors: dict[str, str],
    betas: dict[str, float],
    capital_inr: float,
) -> list[StressTestResult]:
    """Evaluate 4 deterministic stress scenarios (shock = beta * market_move + sector_move)."""
    scenarios = [
        (
            "NIFTY −10%",
            "Broad market sell-off (beta × −10% across equities)",
            -0.10,
            {},
            0.0,
        ),
        (
            "RBI +50bp",
            "Rate hike: Banks −4%, Realty/Auto −5%, IT −1%, FMCG −1%, others −2%",
            0.0,
            {"Banks": -0.04, "Realty": -0.05, "Auto": -0.05, "IT": -0.01, "FMCG": -0.01},
            -0.02,
        ),
        (
            "IT sector −15%",
            "US slowdown shock: IT −15%, other sectors 0%",
            0.0,
            {"IT": -0.15},
            0.0,
        ),
        (
            "Oil +20%",
            "Crude spike: Energy/Conglomerate +3%, all other equities −2%",
            0.0,
            {"Energy/Conglomerate": 0.03},
            -0.02,
        ),
    ]

    results: list[StressTestResult] = []
    for name, desc, mkt_move, sec_map, default_sec_move in scenarios:
        port_move = 0.0
        for t, w in weights.items():
            sec = sectors.get(t, "Other")
            beta = betas.get(t, 1.0)
            s_move = sec_map.get(sec, default_sec_move)
            stock_shock = beta * mkt_move + s_move
            port_move += w * stock_shock
        pnl_pct = round(port_move * 100.0, 2)
        pnl_inr = round(capital_inr * port_move, 2)
        results.append(
            StressTestResult(
                scenario=name,
                description=desc,
                pnl_inr=pnl_inr,
                pnl_pct=pnl_pct,
            )
        )
    return results


def _compute_portfolio_risk_metrics(
    weights: dict[str, float],
    betas: dict[str, float],
    ann_vols: dict[str, float],
    returns_df: pd.DataFrame,
) -> tuple[float, float, float]:
    """Compute (portfolio_ann_vol_pct, var_1d_95_pct, portfolio_beta)."""
    if not weights:
        return 0.0, 0.0, 0.0

    port_beta = sum(w * betas.get(t, 1.0) for t, w in weights.items())
    active_tickers = [t for t in weights if t in returns_df.columns]

    if active_tickers and len(returns_df) >= 10:
        sub_df = returns_df[active_tickers]
        w_vec = np.array([weights[t] for t in active_tickers], dtype=float)
        cov_mat = sub_df.cov().to_numpy(dtype=float)
        port_var = float(w_vec @ cov_mat @ w_vec)
        ann_vol_pct = math.sqrt(max(port_var, 0.0)) * math.sqrt(252.0) * 100.0

        port_daily = (sub_df.to_numpy(dtype=float) @ w_vec)
        q5 = float(np.percentile(port_daily, 5))
        var_1d_95_pct = max(0.0, -q5 * 100.0)
        return round(ann_vol_pct, 2), round(var_1d_95_pct, 2), round(port_beta, 2)

    # Analytical fallback if return matrix unavailable
    port_vol_approx = math.sqrt(sum((w * ann_vols.get(t, 0.20)) ** 2 for t, w in weights.items()))
    ann_vol_pct = port_vol_approx * 100.0
    var_1d_95_pct = (port_vol_approx / math.sqrt(252.0)) * 1.645 * 100.0
    return round(ann_vol_pct, 2), round(var_1d_95_pct, 2), round(port_beta, 2)


def build_portfolio(
    forecasts: dict[str, Forecast],
    metrics_map: dict[str, MarketMetrics],
    *,
    capital_inr: float = INITIAL_PAPER_CAPITAL_INR,
    drawdown_from_peak: float = 0.0,
    prev_weights: dict[str, float] | None = None,
    returns_df: pd.DataFrame | None = None,
    reason_prefix: str = "Model rebalance",
) -> PortfolioState:
    """Build a risk-managed long-only paper portfolio from calibrated forecasts."""
    sectors: dict[str, str] = {}
    betas: dict[str, float] = {}
    ann_vols: dict[str, float] = {}
    raw_weights: dict[str, float] = {}

    for ticker, fc in forecasts.items():
        m = metrics_map.get(ticker)
        sec = UNIVERSE.get(ticker, "Other")
        sectors[ticker] = sec
        betas[ticker] = m.beta_6m if m else 1.0
        vol_ann = max((m.vol_60d_ann_pct / 100.0) if m and m.vol_60d_ann_pct > 0 else 0.20, 0.05)
        ann_vols[ticker] = vol_ann

        if fc.final_p >= OUTPERFORM_THRESHOLD:
            raw_weights[ticker] = VOL_SCALE_K * (fc.final_p - 0.5) / vol_ann
        else:
            raw_weights[ticker] = 0.0

    weights, limits_log, drawdown_halved = _apply_limits(
        raw_weights, sectors, drawdown_from_peak
    )

    # Stress tests + automatic book scale-down if worst loss > 12%
    stress_results = compute_stress_tests(weights, sectors, betas, capital_inr)
    worst_pct = min((s.pnl_pct for s in stress_results), default=0.0)
    stress_scaled = False
    if worst_pct < -(STRESS_MAX_LOSS_LIMIT * 100.0) and weights:
        scale = (STRESS_MAX_LOSS_LIMIT * 100.0) / abs(worst_pct)
        weights = {t: w * scale for t, w in weights.items()}
        stress_scaled = True
        limits_log.append(
            f"Worst stress loss ({worst_pct:.2f}%) exceeded -{STRESS_MAX_LOSS_LIMIT*100:.0f}% cap: "
            f"book scaled down by {scale:.2f}x."
        )
        stress_results = compute_stress_tests(weights, sectors, betas, capital_inr)
        worst_pct = min((s.pnl_pct for s in stress_results), default=0.0)

    # Round weights cleanly
    weights = {t: round(w, 4) for t, w in weights.items() if w > 0.0}
    invested_w = round(sum(weights.values()), 4)
    cash_w = round(max(0.0, 1.0 - invested_w), 4)
    cash_inr = round(capital_inr * cash_w, 2)

    if returns_df is None and weights:
        returns_df = _fetch_returns_matrix(list(weights.keys()))
    elif returns_df is None:
        returns_df = pd.DataFrame()

    port_vol, var_pct, port_beta = _compute_portfolio_risk_metrics(
        weights, betas, ann_vols, returns_df
    )
    var_inr = round(capital_inr * (var_pct / 100.0), 2)

    positions: list[Position] = []
    sector_weights: dict[str, float] = {}
    for t, w in sorted(weights.items(), key=lambda kv: kv[1], reverse=True):
        sec = sectors.get(t, "Other")
        sector_weights[sec] = round(sector_weights.get(sec, 0.0) + w, 4)
        positions.append(
            Position(
                ticker=t,
                sector=sec,
                weight=w,
                value_inr=round(capital_inr * w, 2),
                final_p=forecasts[t].final_p,
                ann_vol_pct=round(ann_vols[t] * 100.0, 2),
                beta=round(betas[t], 2),
            )
        )

    # Paper ledger diff
    prev = prev_weights or {}
    now_str = datetime.now(IST).strftime("%d %b %Y %H:%M:%S IST")
    ledger: list[LedgerEntry] = []
    all_tickers = sorted(set(prev.keys()) | set(weights.keys()))
    for t in all_tickers:
        pw = round(prev.get(t, 0.0), 4)
        nw = round(weights.get(t, 0.0), 4)
        delta = round(nw - pw, 4)
        if abs(delta) >= 0.0001:
            fc = forecasts.get(t)
            p_txt = f" (P={fc.final_p*100:.1f}%)" if fc else ""
            ledger.append(
                LedgerEntry(
                    timestamp_ist=now_str,
                    ticker=t,
                    prev_weight=pw,
                    new_weight=nw,
                    delta_weight=delta,
                    reason=f"{reason_prefix}{p_txt}",
                )
            )

    return PortfolioState(
        capital_inr=capital_inr,
        invested_weight=invested_w,
        cash_weight=cash_w,
        cash_inr=cash_inr,
        positions=positions,
        sector_weights=sector_weights,
        portfolio_ann_vol_pct=port_vol,
        var_1d_95_pct=var_pct,
        var_1d_95_inr=var_inr,
        portfolio_beta=port_beta,
        drawdown_from_peak_pct=round(drawdown_from_peak * 100.0, 2),
        drawdown_halved=drawdown_halved,
        stress_tests=stress_results,
        worst_stress_pct=round(worst_pct, 2),
        stress_scaled_down=stress_scaled,
        limits_log=limits_log,
        ledger=ledger,
    )
