"""Deterministic risk engine, paper portfolio builder, VaR, drawdown control, and stress tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable

import numpy as np
import pandas as pd

import config
from data.market import get_window
from models import (
    Forecast,
    LedgerEntry,
    MarketMetrics,
    PortfolioSnapshot,
    Position,
    StressTestResult,
)

IST = timezone(timedelta(hours=5, minutes=30))


def _now_ist_str() -> str:
    return datetime.now(IST).strftime("%d %b %Y %H:%M IST")


def _compute_stress_tests(
    positions: list[Position],
    betas: dict[str, float],
    capital_inr: float,
) -> list[StressTestResult]:
    scenarios = [
        (
            "NIFTY -10%",
            "Broad market selloff (-10% index shock, scaled by each stock's 6m beta)",
        ),
        (
            "RBI +50bp",
            "Rate hike: Banks -4%, Realty/Auto -5%, IT -1%, FMCG -1%, others -2%",
        ),
        (
            "IT sector -15% (US slowdown)",
            "US tech spending slowdown: IT -15%, non-IT 0%",
        ),
        (
            "Oil +20%",
            "Crude spike: Energy/Conglomerate +3%, all other sectors -2%",
        ),
    ]

    results: list[StressTestResult] = []
    for name, desc in scenarios:
        total_pnl_pct = 0.0
        for pos in positions:
            beta = betas.get(pos.ticker, 1.0)
            sec = pos.sector
            if name == "NIFTY -10%":
                shock = beta * (-0.10)
            elif name == "RBI +50bp":
                if sec == "Banks":
                    shock = -0.04
                elif sec in ("Realty", "Auto"):
                    shock = -0.05
                elif sec in ("IT", "FMCG"):
                    shock = -0.01
                else:
                    shock = -0.02
            elif name == "IT sector -15% (US slowdown)":
                shock = -0.15 if sec == "IT" else 0.0
            else:  # Oil +20%
                shock = 0.03 if "Energy" in sec else -0.02

            total_pnl_pct += pos.target_weight * shock * 100.0

        pnl_inr = capital_inr * (total_pnl_pct / 100.0)
        results.append(
            StressTestResult(
                scenario=name,
                description=desc,
                portfolio_pnl_inr=round(pnl_inr, 2),
                portfolio_pnl_pct=round(total_pnl_pct, 2),
            )
        )
    return results


def _compute_portfolio_vol_and_var(
    positions: list[Position],
    returns_map: dict[str, pd.Series] | None = None,
) -> tuple[float, float]:
    """Compute annualised portfolio volatility (%) and 1-day 95% historical VaR (%)."""
    if not positions:
        return (0.0, 0.0)

    weights = np.array([p.target_weight for p in positions], dtype=float)
    tickers = [p.ticker for p in positions]

    # Fetch live 6-month return series if not supplied
    series_list: list[pd.Series] = []
    for tk in tickers:
        if returns_map and tk in returns_map:
            s = returns_map[tk]
        else:
            try:
                df, _, _ = get_window(tk)
                s = df["Close"].astype(float).pct_change().dropna()
            except Exception:
                s = pd.Series(dtype=float)
        series_list.append(s.rename(tk))

    aligned = pd.concat(series_list, axis=1, join="inner").dropna()
    if len(aligned) >= 15:
        cov_daily = aligned.cov().to_numpy(dtype=float)
        port_var_daily = float(weights @ cov_daily @ weights)
        port_vol_ann = float(np.sqrt(max(port_var_daily, 0.0)) * np.sqrt(252.0) * 100.0)
        port_daily_rets = aligned.to_numpy(dtype=float) @ weights
        q5 = float(np.percentile(port_daily_rets, 5))
        var_1d_95_pct = max(-q5 * 100.0, 0.0)
        return (round(port_vol_ann, 2), round(var_1d_95_pct, 2))

    # Fallback approximation if return alignment unavailable
    approx_vol = float(np.sqrt(sum((p.target_weight * p.ann_vol) ** 2 for p in positions)) * 100.0)
    approx_var = approx_vol / np.sqrt(252.0) * 1.645
    return (round(approx_vol, 2), round(approx_var, 2))


def build_portfolio(
    forecasts: Iterable[Forecast],
    metrics_by_ticker: dict[str, MarketMetrics],
    *,
    capital_inr: float = config.INITIAL_CAPITAL_INR,
    peak_equity_inr: float = config.INITIAL_CAPITAL_INR,
    current_equity_inr: float | None = None,
    prev_weights: dict[str, float] | None = None,
    returns_map: dict[str, pd.Series] | None = None,
) -> tuple[PortfolioSnapshot, list[LedgerEntry]]:
    """Build a risk-managed paper portfolio from forecasts with strict limits and stress checks."""
    fc_list = list(forecasts)
    curr_eq = capital_inr if current_equity_inr is None else float(current_equity_inr)
    peak_eq = max(float(peak_equity_inr), curr_eq, 1.0)
    drawdown = max(0.0, (peak_eq - curr_eq) / peak_eq)

    limit_logs: list[str] = []
    raw_weights: dict[str, float] = {}
    working: dict[str, float] = {}
    ann_vols: dict[str, float] = {}
    betas: dict[str, float] = {}
    fc_map: dict[str, Forecast] = {}

    # 1. Raw vol-scaled sizing for final_p >= 0.55
    for fc in fc_list:
        fc_map[fc.ticker] = fc
        m = metrics_by_ticker.get(fc.ticker)
        ann_vol = max((m.vol_20d_ann_pct / 100.0) if m else 0.25, 0.08)
        ann_vols[fc.ticker] = ann_vol
        betas[fc.ticker] = m.beta_6m if m else 1.0

        if fc.final_p < config.OUTPERFORM_THRESHOLD:
            raw_weights[fc.ticker] = 0.0
            limit_logs.append(
                f"{fc.ticker}: skipped (final_p={fc.final_p*100:.1f}% < {config.OUTPERFORM_THRESHOLD*100:.0f}% threshold)."
            )
            continue

        rw = config.SIZING_K * (fc.final_p - 0.5) / ann_vol
        rw = max(0.0, rw)
        raw_weights[fc.ticker] = rw
        working[fc.ticker] = rw

    # 2. Max position limit (10%)
    for tk, w in list(working.items()):
        if w > config.MAX_POSITION_WEIGHT:
            limit_logs.append(
                f"{tk}: clipped from {w*100:.2f}% to {config.MAX_POSITION_WEIGHT*100:.0f}% max position limit."
            )
            working[tk] = config.MAX_POSITION_WEIGHT

    # 3. Max sector limit (30%)
    sector_groups: dict[str, list[str]] = {}
    for tk in working:
        sec = config.SECTORS.get(tk, "Other")
        sector_groups.setdefault(sec, []).append(tk)

    for sec, tks in sector_groups.items():
        sec_total = sum(working[tk] for tk in tks)
        if sec_total > config.MAX_SECTOR_WEIGHT and sec_total > 0:
            scale = config.MAX_SECTOR_WEIGHT / sec_total
            for tk in tks:
                working[tk] = working[tk] * scale
            limit_logs.append(
                f"Sector '{sec}': scaled from {sec_total*100:.2f}% to {config.MAX_SECTOR_WEIGHT*100:.0f}% max sector limit."
            )

    # 4. Max invested limit (85% -> >=15% cash)
    total_inv = sum(working.values())
    if total_inv > config.MAX_INVESTED_WEIGHT and total_inv > 0:
        scale = config.MAX_INVESTED_WEIGHT / total_inv
        for tk in working:
            working[tk] = working[tk] * scale
        limit_logs.append(
            f"Total invested scaled from {total_inv*100:.2f}% to {config.MAX_INVESTED_WEIGHT*100:.0f}% (>=15% cash reserve)."
        )

    # 5. Min position limit (2%, smaller -> 0)
    for tk, w in list(working.items()):
        if 0.0 < w < config.MIN_POSITION_WEIGHT:
            limit_logs.append(
                f"{tk}: dropped ({w*100:.2f}% < {config.MIN_POSITION_WEIGHT*100:.0f}% minimum position)."
            )
            working[tk] = 0.0

    # 6. Drawdown control (>15% drawdown halves all weights)
    drawdown_halved = False
    if drawdown > config.DRAWDOWN_LIMIT and any(w > 0 for w in working.values()):
        drawdown_halved = True
        for tk in working:
            working[tk] = working[tk] * 0.5
        limit_logs.append(
            f"DRAWDOWN CONTROL: Portfolio drawdown {drawdown*100:.2f}% > {config.DRAWDOWN_LIMIT*100:.0f}% — halved all target weights."
        )

    def _build_positions(weights_dict: dict[str, float]) -> list[Position]:
        pos_list: list[Position] = []
        for tk, w in sorted(weights_dict.items(), key=lambda kv: kv[1], reverse=True):
            if w <= 0:
                continue
            fc = fc_map[tk]
            price = max(fc.price_at_forecast, 1.0)
            val = curr_eq * w
            pos_list.append(
                Position(
                    ticker=tk,
                    company_name=config.COMPANY_NAMES.get(tk, tk),
                    sector=config.SECTORS.get(tk, "Other"),
                    final_p=fc.final_p,
                    ann_vol=round(ann_vols[tk] * 100.0, 2),
                    raw_weight=round(raw_weights.get(tk, 0.0), 4),
                    target_weight=round(w, 4),
                    value_inr=round(val, 2),
                    shares_est=round(val / price, 2),
                    last_price=price,
                )
            )
        return pos_list

    positions = _build_positions(working)
    stress_tests = _compute_stress_tests(positions, betas, curr_eq)
    worst_stress_pct = min((st.portfolio_pnl_pct for st in stress_tests), default=0.0)

    # 7. Worst-case stress guard (>12% loss scales the book down)
    stress_scaled = False
    max_loss_pct = config.STRESS_WORST_CASE_LIMIT * 100.0
    if worst_stress_pct < -max_loss_pct and worst_stress_pct < 0:
        scale = max_loss_pct / abs(worst_stress_pct)
        stress_scaled = True
        for tk in working:
            working[tk] = working[tk] * scale
        limit_logs.append(
            f"STRESS GUARD: Worst-case scenario ({worst_stress_pct:.2f}%) exceeded -{max_loss_pct:.0f}% limit — scaled book by {scale:.2f}x."
        )
        positions = _build_positions(working)
        stress_tests = _compute_stress_tests(positions, betas, curr_eq)
        worst_stress_pct = min((st.portfolio_pnl_pct for st in stress_tests), default=0.0)

    invested_w = round(sum(p.target_weight for p in positions), 4)
    cash_w = round(max(0.0, 1.0 - invested_w), 4)
    cash_inr = round(curr_eq * cash_w, 2)

    sector_weights: dict[str, float] = {}
    for p in positions:
        sector_weights[p.sector] = round(sector_weights.get(p.sector, 0.0) + p.target_weight, 4)

    port_vol_ann, var_1d_95_pct = _compute_portfolio_vol_and_var(positions, returns_map=returns_map)
    var_1d_95_inr = round(curr_eq * (var_1d_95_pct / 100.0), 2)
    port_beta = round(sum(p.target_weight * betas.get(p.ticker, 1.0) for p in positions), 2)

    # Paper ledger entries
    prev = prev_weights or {}
    all_tickers = sorted(set(prev.keys()) | {p.ticker for p in positions})
    new_w_map = {p.ticker: p.target_weight for p in positions}
    ts_ist = _now_ist_str()
    ledger: list[LedgerEntry] = []
    for tk in all_tickers:
        pw = round(prev.get(tk, 0.0) * 100.0, 2)
        nw = round(new_w_map.get(tk, 0.0) * 100.0, 2)
        if abs(nw - pw) < 0.05:
            continue
        if pw == 0.0 and nw > 0.0:
            action = "BUY (PAPER)"
            reason = f"Outperform forecast ({fc_map[tk].final_p*100:.1f}%)"
        elif nw == 0.0 and pw > 0.0:
            action = "EXIT (PAPER)"
            reason = "Below threshold or limit clipped"
        else:
            action = "REBALANCE (PAPER)"
            reason = "Updated forecast / risk scaling"
        ledger.append(
            LedgerEntry(
                timestamp_ist=ts_ist,
                ticker=tk,
                action=action,
                prev_weight_pct=pw,
                new_weight_pct=nw,
                reason=reason,
            )
        )

    snapshot = PortfolioSnapshot(
        capital_inr=round(curr_eq, 2),
        invested_weight=invested_w,
        cash_weight=cash_w,
        cash_inr=cash_inr,
        positions=positions,
        sector_weights=sector_weights,
        portfolio_vol_ann_pct=port_vol_ann,
        var_1d_95_pct=var_1d_95_pct,
        var_1d_95_inr=var_1d_95_inr,
        portfolio_beta=port_beta,
        peak_equity_inr=round(peak_eq, 2),
        current_equity_inr=round(curr_eq, 2),
        drawdown_pct=round(drawdown * 100.0, 2),
        drawdown_halved=drawdown_halved,
        stress_scaled=stress_scaled,
        limit_logs=limit_logs,
        stress_tests=stress_tests,
        worst_stress_pct=round(worst_stress_pct, 2),
    )
    return (snapshot, ledger)
