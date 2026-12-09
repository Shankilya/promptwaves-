"""Zenith-styled live Altair charts built strictly from runtime market windows."""

from __future__ import annotations

import altair as alt
import pandas as pd

from config import BENCHMARK_NAME, BENCHMARK_TICKER
from data.market import get_window


def build_relative_performance_chart(ticker: str) -> alt.Chart | None:
    """6-month normalized performance spline/area chart (Stock vs NIFTY 50) in Zenith carbon + chartreuse."""
    try:
        s_df, _, _ = get_window(ticker, period="6mo", interval="1d")
        b_df, _, _ = get_window(BENCHMARK_TICKER, period="6mo", interval="1d")
        joined = pd.concat(
            [s_df["Close"].rename(ticker), b_df["Close"].rename(BENCHMARK_NAME)],
            axis=1,
        ).dropna()
        if len(joined) < 5:
            return None

        norm = (joined / joined.iloc[0] - 1.0) * 100.0
        norm = norm.reset_index()
        date_col = norm.columns[0]
        melted = norm.melt(id_vars=[date_col], var_name="Series", value_name="ReturnPct")
        melted["ReturnPct"] = melted["ReturnPct"].round(2)

        stock_only = norm[[date_col, ticker]].rename(columns={ticker: "ReturnPct"})
        area = (
            alt.Chart(stock_only)
            .mark_area(
                interpolate="monotone",
                line={"color": "#D2EC43", "strokeWidth": 2.2},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(210, 236, 67, 0.28)", offset=0),
                        alt.GradientStop(color="rgba(210, 236, 67, 0.01)", offset=1),
                    ],
                    x1=1,
                    x2=1,
                    y1=0,
                    y2=1,
                ),
            )
            .encode(
                x=alt.X(f"{date_col}:T", title=None, axis=alt.Axis(grid=False, labelColor="#6D6F6A", format="%b %d")),
                y=alt.Y("ReturnPct:Q", title="6M Return (%)", axis=alt.Axis(gridColor="#222222", labelColor="#8A8C87", titleColor="#8A8C87")),
                tooltip=[
                    alt.Tooltip(f"{date_col}:T", title="Date"),
                    alt.Tooltip("ReturnPct:Q", title=f"{ticker} (%)", format="+.2f"),
                ],
            )
        )

        bench_df = norm[[date_col, BENCHMARK_NAME]].rename(columns={BENCHMARK_NAME: "BenchPct"})
        bench_line = (
            alt.Chart(bench_df)
            .mark_line(strokeDash=[4, 4], color="#6D6F6A", strokeWidth=1.5)
            .encode(
                x=alt.X(f"{date_col}:T"),
                y=alt.Y("BenchPct:Q"),
                tooltip=[
                    alt.Tooltip(f"{date_col}:T", title="Date"),
                    alt.Tooltip("BenchPct:Q", title=f"{BENCHMARK_NAME} (%)", format="+.2f"),
                ],
            )
        )

        # Highlight peak dot on stock curve (matches Zenith reference chart highlight)
        peak_idx = stock_only["ReturnPct"].idxmax()
        peak_df = stock_only.loc[[peak_idx]]
        peak_dot = (
            alt.Chart(peak_df)
            .mark_point(size=85, color="#EBFF60", filled=True)
            .encode(x=f"{date_col}:T", y="ReturnPct:Q")
        )

        return (
            (area + bench_line + peak_dot)
            .properties(height=230)
            .configure_view(strokeWidth=0, fill="#181818")
            .configure(background="#181818")
        )
    except Exception:
        return None


def build_daily_returns_bar_chart(ticker: str) -> alt.Chart | None:
    """Last 20 trading days daily return bars styled like Zenith capsule bars."""
    try:
        s_df, _, _ = get_window(ticker, period="6mo", interval="1d")
        rets = (s_df["Close"].pct_change().dropna().tail(20) * 100.0).round(2)
        if rets.empty:
            return None
        df = rets.reset_index()
        date_col = df.columns[0]
        df = df.rename(columns={"Close": "DailyPct"})
        df["Sign"] = df["DailyPct"].apply(lambda v: "Positive" if v >= 0 else "Negative")

        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=10)
            .encode(
                x=alt.X(f"{date_col}:T", title=None, axis=alt.Axis(grid=False, labelColor="#6D6F6A", format="%d %b")),
                y=alt.Y("DailyPct:Q", title="1D %", axis=alt.Axis(gridColor="#222222", labelColor="#8A8C87", titleColor="#8A8C87")),
                color=alt.Color(
                    "Sign:N",
                    scale=alt.Scale(domain=["Positive", "Negative"], range=["#D2EC43", "#40423E"]),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip(f"{date_col}:T", title="Date"),
                    alt.Tooltip("DailyPct:Q", title="Daily Return (%)", format="+.2f"),
                ],
            )
            .properties(height=230)
            .configure_view(strokeWidth=0, fill="#181818")
            .configure(background="#181818")
        )
        return chart
    except Exception:
        return None


def build_sector_exposure_chart(sector_weights: dict[str, float], cash_weight: float) -> alt.Chart:
    """Sector & Cash allocation bar chart in Zenith chartreuse + neutral carbon."""
    rows = [
        {"Bucket": sec, "WeightPct": round(w * 100.0, 2), "Kind": "Equity"}
        for sec, w in sector_weights.items()
    ]
    rows.append({"Bucket": "Cash Reserve", "WeightPct": round(cash_weight * 100.0, 2), "Kind": "Cash"})
    df = pd.DataFrame(rows)

    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Bucket:N", title=None, sort="-y", axis=alt.Axis(labelColor="#9A9C97", labelAngle=-20)),
            y=alt.Y("WeightPct:Q", title="Allocation (%)", axis=alt.Axis(gridColor="#222222", labelColor="#8A8C87", titleColor="#8A8C87")),
            color=alt.Color(
                "Kind:N",
                scale=alt.Scale(domain=["Equity", "Cash"], range=["#D2EC43", "#4A4D45"]),
                legend=None,
            ),
            tooltip=["Bucket", alt.Tooltip("WeightPct:Q", format=".2f")],
        )
        .properties(height=250)
        .configure_view(strokeWidth=0, fill="#181818")
        .configure(background="#181818")
    )
