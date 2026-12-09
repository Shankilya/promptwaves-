"""Live market data fetcher (yfinance) with disk snapshot fallback."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

import config
from core.feed import split_into_passages
from models import Document, MarketMetrics, MarketQuote

IST = timezone(timedelta(hours=5, minutes=30))

# Simple in-process TTL cache so both CLI and Streamlit benefit without side effects
_MEM_CACHE: dict[str, tuple[float, Any]] = {}
_INFO_CACHE: dict[str, tuple[float, tuple[float | None, float | None]]] = {}


def _now_ist() -> datetime:
    return datetime.now(IST)


def _format_ist(dt: datetime | None = None) -> str:
    d = dt or _now_ist()
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(IST).strftime("%d %b %Y %H:%M IST")


def _safe_filename(ticker: str) -> str:
    return ticker.replace("^", "IDX_").replace(".", "_")


def _save_snapshot(name: str, payload: dict[str, Any]) -> None:
    config.DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.DATA_CACHE_DIR / f"{name}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _load_snapshot(name: str) -> dict[str, Any] | None:
    path = config.DATA_CACHE_DIR / f"{name}.json"
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_live_quote(ticker: str, force_refresh: bool = False) -> MarketQuote:
    """Fetch live quote from yfinance with 60s cache and disk fallback."""
    cache_key = f"quote:{ticker}"
    now_ts = time.time()
    if not force_refresh and cache_key in _MEM_CACHE:
        ts, cached = _MEM_CACHE[cache_key]
        if now_ts - ts < config.QUOTE_TTL_SECONDS:
            return cached

    company_name = config.COMPANY_NAMES.get(ticker, ticker)
    last_err: Exception | None = None

    for attempt in range(2):
        try:
            tk = yf.Ticker(ticker)
            last_price: float | None = None
            prev_close: float | None = None

            # Try fast_info first
            try:
                fi = tk.fast_info
                lp = fi.get("lastPrice") if hasattr(fi, "get") else getattr(fi, "last_price", None)
                pc = fi.get("previousClose") if hasattr(fi, "get") else getattr(fi, "previous_close", None)
                if lp is not None and float(lp) > 0:
                    last_price = float(lp)
                if pc is not None and float(pc) > 0:
                    prev_close = float(pc)
            except Exception:
                pass

            # Fallback/verify via recent history
            if last_price is None or prev_close is None:
                hist = tk.history(period="5d", interval="1d", auto_adjust=True)
                if hist is not None and not hist.empty:
                    closes = hist["Close"].dropna()
                    if len(closes) >= 1 and last_price is None:
                        last_price = float(closes.iloc[-1])
                    if len(closes) >= 2 and prev_close is None:
                        prev_close = float(closes.iloc[-2])
                    elif len(closes) == 1 and prev_close is None:
                        prev_close = last_price

            if last_price is None or prev_close is None or prev_close == 0:
                raise ValueError(f"Incomplete quote data for {ticker}")

            change_pct = ((last_price - prev_close) / prev_close) * 100.0
            ts_str = _format_ist()
            quote = MarketQuote(
                ticker=ticker,
                company_name=company_name,
                last_price=round(last_price, 2),
                prev_close=round(prev_close, 2),
                change_pct=round(change_pct, 2),
                timestamp_ist=ts_str,
                source="yfinance (Yahoo Finance)",
                is_stale_fallback=False,
            )
            _MEM_CACHE[cache_key] = (now_ts, quote)
            _save_snapshot(f"{_safe_filename(ticker)}_quote", quote.model_dump())
            return quote
        except Exception as exc:
            last_err = exc
            time.sleep(0.4 * (attempt + 1))

    # Fallback to last-good disk snapshot
    snap = _load_snapshot(f"{_safe_filename(ticker)}_quote")
    if snap:
        snap["is_stale_fallback"] = True
        snap["stale_note"] = f"⚠ data as of {snap.get('timestamp_ist', 'unknown')} (live fetch failed: {last_err})"
        return MarketQuote(**snap)

    raise RuntimeError(f"Failed to fetch live quote for {ticker} and no cached snapshot exists: {last_err}")


def get_window(
    ticker: str,
    period: str = "6mo",
    interval: str = "1d",
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, bool, str | None]:
    """Fetch OHLCV window from yfinance with 15-min cache and disk fallback."""
    cache_key = f"window:{ticker}:{period}:{interval}"
    now_ts = time.time()
    if not force_refresh and cache_key in _MEM_CACHE:
        ts, cached = _MEM_CACHE[cache_key]
        if now_ts - ts < config.WINDOW_TTL_SECONDS:
            return cached

    last_err: Exception | None = None
    for attempt in range(2):
        try:
            tk = yf.Ticker(ticker)
            df = tk.history(period=period, interval=interval, auto_adjust=True)
            if df is None or df.empty or "Close" not in df.columns:
                raise ValueError(f"Empty history for {ticker}")
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()
            if len(df) < 15:
                raise ValueError(f"Insufficient history rows ({len(df)}) for {ticker}")

            fetched_str = _format_ist()
            records = [
                {
                    "date": idx.isoformat(),
                    "Open": float(row["Open"]),
                    "High": float(row["High"]),
                    "Low": float(row["Low"]),
                    "Close": float(row["Close"]),
                    "Volume": float(row["Volume"]),
                }
                for idx, row in df.iterrows()
            ]
            _save_snapshot(
                f"{_safe_filename(ticker)}_window",
                {"fetched_at_ist": fetched_str, "records": records},
            )
            result = (df, False, None)
            _MEM_CACHE[cache_key] = (now_ts, result)
            return result
        except Exception as exc:
            last_err = exc
            time.sleep(0.4 * (attempt + 1))

    snap = _load_snapshot(f"{_safe_filename(ticker)}_window")
    if snap and snap.get("records"):
        df = pd.DataFrame(snap["records"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        note = f"⚠ data as of {snap.get('fetched_at_ist', 'unknown')} (live fetch failed: {last_err})"
        return (df, True, note)

    raise RuntimeError(f"Failed to fetch window for {ticker} and no cached snapshot exists: {last_err}")


def _period_return_pct(closes: pd.Series, trading_days: int) -> float:
    if len(closes) <= trading_days:
        start = float(closes.iloc[0])
    else:
        start = float(closes.iloc[-(trading_days + 1)])
    end = float(closes.iloc[-1])
    if start == 0:
        return 0.0
    return ((end / start) - 1.0) * 100.0


def _fetch_optional_info(ticker: str) -> tuple[float | None, float | None]:
    now_ts = time.time()
    cached = _INFO_CACHE.get(ticker)
    if cached and (now_ts - cached[0] < 3600):
        return cached[1]
    pe_ratio: float | None = None
    market_cap_cr: float | None = None
    try:
        info = yf.Ticker(ticker).info or {}
        pe = info.get("trailingPE") or info.get("forwardPE")
        if pe is not None and float(pe) > 0:
            pe_ratio = round(float(pe), 2)
        mcap = info.get("marketCap")
        if mcap is not None and float(mcap) > 0:
            market_cap_cr = round(float(mcap) / 1e7, 0)
    except Exception:
        pass
    _INFO_CACHE[ticker] = (now_ts, (pe_ratio, market_cap_cr))
    return (pe_ratio, market_cap_cr)


def compute_metrics(
    ticker: str,
    force_refresh: bool = False,
) -> tuple[MarketMetrics, pd.DataFrame, pd.DataFrame]:
    """Compute live risk/return metrics for ticker vs NIFTY 50 (parallel fetches)."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_stock = pool.submit(get_window, ticker, force_refresh=force_refresh)
        f_nifty = pool.submit(get_window, config.BENCHMARK_TICKER, force_refresh=False)
        f_info = pool.submit(_fetch_optional_info, ticker)
        stock_df, stock_stale, stock_note = f_stock.result()
        nifty_df, nifty_stale, nifty_note = f_nifty.result()
        try:
            pe_ratio, market_cap_cr = f_info.result(timeout=3.0)
        except Exception:
            pe_ratio, market_cap_cr = (None, None)

    stock_close = stock_df["Close"].astype(float)
    nifty_close = nifty_df["Close"].astype(float)

    ret_4w = _period_return_pct(stock_close, 20)
    nifty_ret_4w = _period_return_pct(nifty_close, 20)
    rel_ret_4w = ret_4w - nifty_ret_4w

    ret_3m = _period_return_pct(stock_close, 63)
    nifty_ret_3m = _period_return_pct(nifty_close, 63)
    rel_ret_3m = ret_3m - nifty_ret_3m

    stock_rets = stock_close.pct_change().dropna()
    nifty_rets = nifty_close.pct_change().dropna()

    vol_20d_daily = float(stock_rets.tail(20).std(ddof=1)) if len(stock_rets) >= 5 else 0.015
    vol_60d_daily = float(stock_rets.tail(60).std(ddof=1)) if len(stock_rets) >= 5 else vol_20d_daily
    vol_20d_ann = vol_20d_daily * np.sqrt(252) * 100.0
    vol_60d_ann = vol_60d_daily * np.sqrt(252) * 100.0

    # Align dates for beta
    aligned = pd.concat(
        [stock_rets.rename("stock"), nifty_rets.rename("nifty")],
        axis=1,
        join="inner",
    ).dropna()
    if len(aligned) >= 15 and aligned["nifty"].var(ddof=1) > 0:
        beta_6m = float(aligned["stock"].cov(aligned["nifty"]) / aligned["nifty"].var(ddof=1))
    else:
        beta_6m = 1.0

    # 6-month max drawdown & distance from 6-month high
    running_max = stock_close.cummax()
    drawdowns = (stock_close / running_max) - 1.0
    max_dd_pct = float(drawdowns.min()) * 100.0
    peak_6m = float(stock_close.max())
    dist_high_pct = ((float(stock_close.iloc[-1]) / peak_6m) - 1.0) * 100.0 if peak_6m > 0 else 0.0

    # Optional P/E and Market Cap already fetched in parallel above
    is_stale = stock_stale or nifty_stale
    stale_note = stock_note or nifty_note
    metrics = MarketMetrics(
        ticker=ticker,
        ret_4w_pct=round(ret_4w, 2),
        nifty_ret_4w_pct=round(nifty_ret_4w, 2),
        rel_ret_4w_pct=round(rel_ret_4w, 2),
        ret_3m_pct=round(ret_3m, 2),
        nifty_ret_3m_pct=round(nifty_ret_3m, 2),
        rel_ret_3m_pct=round(rel_ret_3m, 2),
        vol_20d_ann_pct=round(vol_20d_ann, 2),
        vol_60d_ann_pct=round(vol_60d_ann, 2),
        vol_daily_pct=round(vol_20d_daily * 100.0, 3),
        beta_6m=round(beta_6m, 2),
        max_drawdown_6m_pct=round(max_dd_pct, 2),
        dist_from_6m_high_pct=round(dist_high_pct, 2),
        pe_ratio=pe_ratio,
        market_cap_cr=market_cap_cr,
        fetched_at_ist=_format_ist(),
        is_stale_fallback=is_stale,
        stale_note=stale_note,
    )
    return metrics, stock_df, nifty_df


def build_metric_document(
    quote: MarketQuote,
    metrics: MarketMetrics,
    doc_id: str = "D1",
) -> Document:
    """Turn live quote and computed metrics into a verified Tier-1 market_data Document."""
    ts = metrics.fetched_at_ist
    lines = [
        f"Live price for {quote.company_name} ({quote.ticker}): INR {quote.last_price:,.2f} ({quote.change_pct:+.2f}% today, yfinance, fetched {quote.timestamp_ist}).",
        f"4-week return: {metrics.ret_4w_pct:+.2f}% vs NIFTY 50 {metrics.nifty_ret_4w_pct:+.2f}% (relative {metrics.rel_ret_4w_pct:+.2f}%, yfinance, fetched {ts}).",
        f"3-month return: {metrics.ret_3m_pct:+.2f}% vs NIFTY 50 {metrics.nifty_ret_3m_pct:+.2f}% (relative {metrics.rel_ret_3m_pct:+.2f}%, yfinance, fetched {ts}).",
        f"Annualised volatility: 20-day {metrics.vol_20d_ann_pct:.2f}% and 60-day {metrics.vol_60d_ann_pct:.2f}% (daily vol {metrics.vol_daily_pct:.3f}%, yfinance, fetched {ts}).",
        f"6-month beta vs NIFTY 50: {metrics.beta_6m:.2f}; 6-month max drawdown: {metrics.max_drawdown_6m_pct:.2f}%; distance from 6-month high: {metrics.dist_from_6m_high_pct:+.2f}% (yfinance, fetched {ts}).",
    ]
    if metrics.pe_ratio is not None or metrics.market_cap_cr is not None:
        parts = []
        if metrics.pe_ratio is not None:
            parts.append(f"trailing P/E {metrics.pe_ratio:.2f}x")
        if metrics.market_cap_cr is not None:
            parts.append(f"market cap INR {metrics.market_cap_cr:,.0f} Cr")
        lines.append(f"Valuation snapshot: {', '.join(parts)} (yfinance, fetched {ts}).")

    full_text = "\n".join(lines)
    passages = split_into_passages(doc_id, full_text, lines_as_passages=True)
    return Document(
        id=doc_id,
        ticker=quote.ticker,
        title=f"Live Market Metrics — {quote.company_name} ({quote.ticker})",
        source_name="yfinance (Yahoo Finance)",
        source_type="market_data",
        url=f"https://finance.yahoo.com/quote/{quote.ticker}",
        published_at=datetime.now(timezone.utc),
        fetched_at=datetime.now(timezone.utc),
        text=full_text,
        trust_tier=1,
        status="verified",
        flags=[],
        passages=passages,
        domain="finance.yahoo.com",
    )
