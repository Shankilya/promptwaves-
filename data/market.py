"""Live NSE market data fetching, deterministic metrics, and disk fallback cache."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from config import (
    BENCHMARK_NAME,
    BENCHMARK_TICKER,
    COMPANY_NAMES,
    DATA_CACHE_DIR,
    IST,
    QUOTE_TTL_SECONDS,
    WINDOW_TTL_SECONDS,
)
from core.feed import FeedStore
from models import Document, MarketMetrics, Quote


def _ensure_cache_dir() -> Path:
    DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_CACHE_DIR


def _safe_filename(ticker: str) -> str:
    return ticker.replace("^", "_IDX_").replace("/", "_")


def _now_ist() -> datetime:
    return datetime.now(IST)


def _format_ist(dt: datetime) -> str:
    return dt.astimezone(IST).strftime("%d %b %Y %H:%M IST")


def _retry_call(fn, retries: int = 2, delay: float = 0.7):
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unexpected retry exit")


def _save_snapshot(name: str, payload: dict[str, Any]) -> None:
    try:
        cache_dir = _ensure_cache_dir()
        path = cache_dir / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass


def _load_snapshot(name: str) -> dict[str, Any] | None:
    try:
        path = DATA_CACHE_DIR / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def _fetch_history_raw(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    """Fetch OHLCV history from yfinance with retries."""

    def _call() -> pd.DataFrame:
        t = yf.Ticker(ticker)
        df = t.history(period=period, interval=interval, auto_adjust=True, timeout=6)
        if df is None or df.empty or "Close" not in df.columns:
            raise ValueError(f"Empty price history returned for {ticker}")
        df = df.dropna(subset=["Close"]).copy()
        if df.empty:
            raise ValueError(f"No valid Close prices for {ticker}")
        return df

    return _retry_call(_call, retries=2, delay=0.3)


def _fetch_fundamentals_safe(ticker: str) -> tuple[float | None, float | None]:
    """Fetch optional P/E ratio and market cap (INR Cr) safely."""
    try:
        info = yf.Ticker(ticker).info or {}
        pe = info.get("trailingPE") or info.get("forwardPE")
        pe_val = float(pe) if pe is not None and math.isfinite(float(pe)) else None
        mcap = info.get("marketCap")
        mcap_cr = (
            round(float(mcap) / 1e7, 2)
            if mcap is not None and math.isfinite(float(mcap)) and float(mcap) > 0
            else None
        )
        return pe_val, mcap_cr
    except Exception:
        return None, None


def _is_streamlit_runtime() -> bool:
    import sys

    if "streamlit" not in sys.modules:
        return False
    try:
        import streamlit as st

        return bool(st.runtime.exists())
    except Exception:
        return False


def _get_live_quote_impl(ticker: str) -> dict[str, Any]:
    now_str = _format_ist(_now_ist())
    snap_name = f"quote_{_safe_filename(ticker)}"
    try:
        df = _fetch_history_raw(ticker, period="5d", interval="1d")
        closes = df["Close"].astype(float)
        last_price = float(closes.iloc[-1])
        prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else last_price
        # Check fast_info for fresher intraday price if available
        try:
            fi = yf.Ticker(ticker).fast_info
            fi_last = fi.get("lastPrice") or fi.get("last_price")
            fi_prev = fi.get("previousClose") or fi.get("previous_close")
            if fi_last and math.isfinite(float(fi_last)) and float(fi_last) > 0:
                last_price = float(fi_last)
            if fi_prev and math.isfinite(float(fi_prev)) and float(fi_prev) > 0:
                prev_close = float(fi_prev)
        except Exception:
            pass

        change_pct = ((last_price / prev_close) - 1.0) * 100.0 if prev_close else 0.0
        payload = {
            "ticker": ticker,
            "price": round(last_price, 2),
            "prev_close": round(prev_close, 2),
            "change_pct": round(change_pct, 2),
            "currency": "INR",
            "timestamp_ist": now_str,
            "source": "yfinance (Yahoo Finance)",
            "is_stale_fallback": False,
            "stale_note": None,
        }
        _save_snapshot(snap_name, payload)
        return payload
    except Exception as exc:
        cached = _load_snapshot(snap_name)
        if cached:
            cached["is_stale_fallback"] = True
            cached["stale_note"] = f"⚠ data as of {cached.get('timestamp_ist', 'unknown')} (live fetch failed: {exc})"
            return cached
        return {
            "ticker": ticker,
            "price": 0.0,
            "prev_close": None,
            "change_pct": 0.0,
            "currency": "INR",
            "timestamp_ist": now_str,
            "source": "unavailable",
            "is_stale_fallback": True,
            "stale_note": f"⚠ Market data unavailable ({exc})",
        }


def get_live_quote(ticker: str) -> Quote:
    """Fetch live quote with Streamlit TTL cache and disk snapshot fallback."""
    if _is_streamlit_runtime():
        try:
            import streamlit as st

            cached_fn = st.cache_data(ttl=QUOTE_TTL_SECONDS, show_spinner=False)(
                _get_live_quote_impl
            )
            return Quote(**cached_fn(ticker))
        except Exception:
            pass
    return Quote(**_get_live_quote_impl(ticker))


def _get_window_records(ticker: str, period: str = "6mo", interval: str = "1d") -> tuple[list[dict[str, Any]], bool, str | None]:
    snap_name = f"window_{_safe_filename(ticker)}_{period}_{interval}"
    try:
        df = _fetch_history_raw(ticker, period=period, interval=interval)
        df_reset = df[["Close"]].reset_index()
        date_col = df_reset.columns[0]
        records = [
            {
                "date": str(row[date_col])[:10],
                "close": float(row["Close"]),
            }
            for _, row in df_reset.iterrows()
        ]
        _save_snapshot(
            snap_name,
            {
                "timestamp_ist": _format_ist(_now_ist()),
                "records": records,
            },
        )
        return records, False, None
    except Exception as exc:
        cached = _load_snapshot(snap_name)
        if cached and cached.get("records"):
            ts = cached.get("timestamp_ist", "unknown")
            return (
                cached["records"],
                True,
                f"⚠ data as of {ts} (live history fetch failed: {exc})",
            )
        raise RuntimeError(f"Unable to fetch 6-month history for {ticker}: {exc}") from exc


def get_window(ticker: str, period: str = "6mo", interval: str = "1d") -> tuple[pd.DataFrame, bool, str | None]:
    """Fetch price window DataFrame (indexed by Date with 'Close'), plus fallback flags."""
    if _is_streamlit_runtime():
        try:
            import streamlit as st

            cached_fn = st.cache_data(ttl=WINDOW_TTL_SECONDS, show_spinner=False)(
                _get_window_records
            )
            records, is_stale, note = cached_fn(ticker, period, interval)
        except Exception:
            records, is_stale, note = _get_window_records(ticker, period, interval)
    else:
        records, is_stale, note = _get_window_records(ticker, period, interval)

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["date"])
    df = df.set_index("Date")[["close"]].rename(columns={"close": "Close"}).sort_index()
    return df, is_stale, note


def _trailing_return_pct(closes: pd.Series, trading_days: int) -> float:
    if len(closes) < 2:
        return 0.0
    idx = max(0, len(closes) - 1 - trading_days)
    start = float(closes.iloc[idx])
    end = float(closes.iloc[-1])
    if start <= 0:
        return 0.0
    return ((end / start) - 1.0) * 100.0


def _compute_max_drawdown_pct(closes: pd.Series) -> float:
    if len(closes) < 2:
        return 0.0
    running_max = closes.cummax()
    dd = (closes / running_max) - 1.0
    return float(dd.min()) * 100.0


def compute_metrics(ticker: str) -> MarketMetrics:
    """Compute quantitative metrics for ticker vs NIFTY 50 from live 6m windows."""
    as_of = _format_ist(_now_ist())
    snap_name = f"metrics_{_safe_filename(ticker)}"
    try:
        stock_df, s_stale, s_note = get_window(ticker, period="6mo", interval="1d")
        bench_df, b_stale, b_note = get_window(BENCHMARK_TICKER, period="6mo", interval="1d")

        aligned = pd.concat(
            [stock_df["Close"].rename("stock"), bench_df["Close"].rename("bench")],
            axis=1,
        ).dropna()

        if len(aligned) < 5:
            raise ValueError(f"Insufficient aligned trading days for {ticker}")

        s_close = aligned["stock"]
        b_close = aligned["bench"]
        s_ret = s_close.pct_change().dropna()
        b_ret = b_close.pct_change().dropna()

        ret_4w = _trailing_return_pct(s_close, 20)
        b_ret_4w = _trailing_return_pct(b_close, 20)
        ret_3m = _trailing_return_pct(s_close, 60)
        b_ret_3m = _trailing_return_pct(b_close, 60)

        vol_daily = float(s_ret.tail(60).std(ddof=1)) if len(s_ret) >= 5 else 0.015
        vol_20d_ann = (
            float(s_ret.tail(20).std(ddof=1)) * math.sqrt(252) * 100.0
            if len(s_ret) >= 5
            else 0.0
        )
        vol_60d_ann = (
            float(s_ret.tail(60).std(ddof=1)) * math.sqrt(252) * 100.0
            if len(s_ret) >= 5
            else 0.0
        )

        var_b = float(b_ret.var(ddof=1))
        beta_6m = float(s_ret.cov(b_ret) / var_b) if var_b > 1e-12 else 1.0

        max_dd = _compute_max_drawdown_pct(s_close)
        high_6m = float(s_close.max())
        last_price = float(s_close.iloc[-1])
        dist_high = ((last_price / high_6m) - 1.0) * 100.0 if high_6m > 0 else 0.0

        pe_ratio, market_cap_cr = _fetch_fundamentals_safe(ticker)
        is_stale = s_stale or b_stale
        stale_note = s_note or b_note

        metrics = MarketMetrics(
            ticker=ticker,
            as_of_ist=as_of,
            last_price=round(last_price, 2),
            benchmark_price=round(float(b_close.iloc[-1]), 2),
            ret_4w_pct=round(ret_4w, 2),
            benchmark_ret_4w_pct=round(b_ret_4w, 2),
            rel_ret_4w_pct=round(ret_4w - b_ret_4w, 2),
            ret_3m_pct=round(ret_3m, 2),
            benchmark_ret_3m_pct=round(b_ret_3m, 2),
            rel_ret_3m_pct=round(ret_3m - b_ret_3m, 2),
            vol_20d_ann_pct=round(vol_20d_ann, 2),
            vol_60d_ann_pct=round(vol_60d_ann, 2),
            vol_daily_pct=round(vol_daily * 100.0, 3),
            beta_6m=round(beta_6m, 2),
            max_drawdown_6m_pct=round(max_dd, 2),
            dist_from_6m_high_pct=round(dist_high, 2),
            pe_ratio=round(pe_ratio, 2) if pe_ratio is not None else None,
            market_cap_inr_cr=market_cap_cr,
            is_stale_fallback=is_stale,
            stale_note=stale_note,
        )
        _save_snapshot(snap_name, metrics.model_dump())
        return metrics
    except Exception as exc:
        cached = _load_snapshot(snap_name)
        if cached:
            cached["is_stale_fallback"] = True
            cached["stale_note"] = (
                f"⚠ data as of {cached.get('as_of_ist', 'unknown')} (live metrics fallback: {exc})"
            )
            return MarketMetrics(**cached)
        # Minimal safe placeholder so UI never crashes
        return MarketMetrics(
            ticker=ticker,
            as_of_ist=as_of,
            last_price=0.0,
            benchmark_price=0.0,
            ret_4w_pct=0.0,
            benchmark_ret_4w_pct=0.0,
            rel_ret_4w_pct=0.0,
            ret_3m_pct=0.0,
            benchmark_ret_3m_pct=0.0,
            rel_ret_3m_pct=0.0,
            vol_20d_ann_pct=20.0,
            vol_60d_ann_pct=20.0,
            vol_daily_pct=1.26,
            beta_6m=1.0,
            max_drawdown_6m_pct=0.0,
            dist_from_6m_high_pct=0.0,
            is_stale_fallback=True,
            stale_note=f"⚠ Market metrics unavailable ({exc})",
        )


def build_metric_document(metrics: MarketMetrics, feed: FeedStore) -> Document:
    """Convert MarketMetrics into a tier-1 verified market_data Document with one passage per metric."""
    company = COMPANY_NAMES.get(metrics.ticker, metrics.ticker)
    tag = f"(yfinance, fetched {metrics.as_of_ist})"
    lines = [
        f"{metrics.ticker} ({company}) last closing price is ₹{metrics.last_price:,.2f} while {BENCHMARK_NAME} is {metrics.benchmark_price:,.2f} {tag}.",
        f"4-week return: {metrics.ret_4w_pct:+.2f}% vs {BENCHMARK_NAME} {metrics.benchmark_ret_4w_pct:+.2f}% (excess {metrics.rel_ret_4w_pct:+.2f}%) {tag}.",
        f"3-month return: {metrics.ret_3m_pct:+.2f}% vs {BENCHMARK_NAME} {metrics.benchmark_ret_3m_pct:+.2f}% (excess {metrics.rel_ret_3m_pct:+.2f}%) {tag}.",
        f"Annualised volatility: {metrics.vol_20d_ann_pct:.2f}% (20-day) and {metrics.vol_60d_ann_pct:.2f}% (60-day), daily volatility {metrics.vol_daily_pct:.3f}% {tag}.",
        f"6-month beta vs {BENCHMARK_NAME}: {metrics.beta_6m:.2f} {tag}.",
        f"6-month max drawdown: {metrics.max_drawdown_6m_pct:.2f}%, distance from 6-month high: {metrics.dist_from_6m_high_pct:.2f}% {tag}.",
    ]
    if metrics.pe_ratio is not None or metrics.market_cap_inr_cr is not None:
        parts = []
        if metrics.pe_ratio is not None:
            parts.append(f"trailing P/E ratio {metrics.pe_ratio:.2f}x")
        if metrics.market_cap_inr_cr is not None:
            parts.append(f"market capitalisation ₹{metrics.market_cap_inr_cr:,.0f} crore")
        lines.append(f"Valuation snapshot: {', '.join(parts)} {tag}.")

    text = "\n".join(lines)
    return feed.add_document(
        title=f"Live Quantitative Metrics — {metrics.ticker}",
        text=text,
        source_name="yfinance (Yahoo Finance)",
        source_type="market_data",
        ticker=metrics.ticker,
        url=f"https://finance.yahoo.com/quote/{metrics.ticker}",
        published_at=_now_ist(),
        fetched_at=_now_ist(),
        trust_tier=1,
        status="verified",
        explicit_line_passages=True,
    )
