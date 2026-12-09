"""Phase 4 verification: live market portfolio build across the 8 NIFTY universe tickers."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.forecast import compute_momentum_prior
from core.risk import build_portfolio
from data.market import compute_metrics, get_live_quote
from models import Forecast


def main() -> None:
    forecasts: list[Forecast] = []
    metrics_map = {}
    bench_q = get_live_quote(config.BENCHMARK_TICKER)

    for tk in config.TICKERS:
        q = get_live_quote(tk)
        m, _, _ = compute_metrics(tk)
        metrics_map[tk] = m
        prior = compute_momentum_prior(m)
        forecasts.append(
            Forecast(
                ticker=tk,
                prior_p=prior,
                adjustment_pp=0.0,
                final_p=prior,
                direction="outperform" if prior >= 0.55 else ("underperform" if prior <= 0.45 else "neutral"),
                thesis="Momentum prior check",
                created_at=datetime.now(timezone.utc),
                price_at_forecast=q.last_price,
                benchmark_at_forecast=bench_q.last_price,
            )
        )

    snap, ledger = build_portfolio(forecasts, metrics_map)
    print(f"Invested: {snap.invested_weight*100:.2f}% | Cash: {snap.cash_weight*100:.2f}% (INR {snap.cash_inr:,.0f})")
    print(f"Portfolio Vol: {snap.portfolio_vol_ann_pct:.2f}% | 1D 95% VaR: {snap.var_1d_95_pct:.2f}% (INR {snap.var_1d_95_inr:,.0f}) | Beta: {snap.portfolio_beta:.2f}")
    print("Positions:")
    for p in snap.positions:
        print(f"  {p.ticker} ({p.sector}): prob={p.final_p*100:.1f}%, wt={p.target_weight*100:.2f}%, val=INR {p.value_inr:,.0f}")
    print("Stress Tests:")
    for st_res in snap.stress_tests:
        print(f"  {st_res.scenario}: {st_res.portfolio_pnl_pct:+.2f}% (INR {st_res.portfolio_pnl_inr:+,.0f})")
    print(f"Ledger entries: {len(ledger)}")


if __name__ == "__main__":
    main()
