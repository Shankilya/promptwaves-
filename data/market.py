"""Live market data from yfinance, with TTL caching and last-good snapshots.

Nothing here is a static dataset: every window is fetched at runtime. Snapshots
in data_cache/ are only a fallback when Yahoo is unreachable, and are labelled.
"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yfinance as yf

import config
from models import Document, Metrics, Quote

log = logging.getLogger(__name__)
SOURCE = "yfinance (Yahoo Finance)"
_CACHE: dict[str, tuple[float, Any]] = {}


def _ttl_cached(key: str, ttl: int, fn: Callable[[], Any]) -> Any:
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = fn()
    _CACHE[key] = (time.time(), val)
    return val


def _snap_path(name: str) -> Path:
    safe = name.replace("^", "IDX_").replace(".", "_")
    p = Path(config.DATA_CACHE_DIR)
    p.mkdir(exist_ok=True)
    return p / f"{safe}.json"


def _retry(fn: Callable[[], Any], tries: int = 2) -> Any:
    err: Exception | None = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network libs raise anything
            err = e
            time.sleep(0.5 * (i + 1))
    raise err  # type: ignore[misc]


def now_ist() -> datetime:
    return datetime.now(config.IST)


def fmt_ist(dt: datetime) -> str:
    return dt.astimezone(config.IST).strftime("%d %b %Y %H:%M IST")


# ---------------------------------------------------------------- quote
def _fetch_quote(ticker: str) -> Quote:
    t = yf.Ticker(ticker)
    intraday = t.history(period="5d", interval="1m")
    daily = t.history(period="10d", interval="1d")
    if daily.empty:
        raise RuntimeError(f"no data for {ticker}")
    if not intraday.empty:
        price = float(intraday["Close"].iloc[-1])
        ts = intraday.index[-1].to_pydatetime()
    else:
        price = float(daily["Close"].iloc[-1])
        ts = daily.index[-1].to_pydatetime()
    # previous close = last daily close strictly before the latest bar's date
    last_day = ts.astimezone(config.IST).date()
    prev = daily[[d.astimezone(config.IST).date() < last_day for d in daily.index.to_pydatetime()]]
    prev_close = float(prev["Close"].iloc[-1]) if not prev.empty else price
    return Quote(ticker=ticker, price=price,
                 change_pct=(price / prev_close - 1) * 100 if prev_close else 0.0,
                 as_of=ts.astimezone(config.IST), source=SOURCE)


def get_live_quote(ticker: str) -> Quote:
    def load() -> Quote:
        try:
            q = _retry(lambda: _fetch_quote(ticker))
            _snap_path(f"quote_{ticker}").write_text(q.model_dump_json())
            return q
        except Exception as e:  # noqa: BLE001
            log.warning("quote fetch failed for %s: %s", ticker, e)
            p = _snap_path(f"quote_{ticker}")
            if p.exists():
                q = Quote.model_validate_json(p.read_text())
                q.stale = True
                return q
            raise
    return _ttl_cached(f"quote:{ticker}", config.QUOTE_TTL_S, load)


# ---------------------------------------------------------------- window
def _fetch_window(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
    if df.empty or len(df) < 30:
        raise RuntimeError(f"window too short for {ticker}: {len(df)} rows")
    return df[["Open", "High", "Low", "Close", "Volume"]]


def get_window(ticker: str, period: str = config.WINDOW_PERIOD,
               interval: str = config.WINDOW_INTERVAL) -> tuple[pd.DataFrame, bool, datetime]:
    """Return (ohlcv, stale, fetched_at)."""
    def load() -> tuple[pd.DataFrame, bool, datetime]:
        path = _snap_path(f"window_{ticker}_{period}_{interval}")
        try:
            df = _retry(lambda: _fetch_window(ticker, period, interval))
            fetched = now_ist()
            path.write_text(json.dumps({
                "fetched_at": fetched.isoformat(),
                "data": json.loads(df.reset_index().to_json(orient="records", date_format="iso")),
            }))
            return df, False, fetched
        except Exception as e:  # noqa: BLE001
            log.warning("window fetch failed for %s: %s", ticker, e)
            if not path.exists():
                raise
            raw = json.loads(path.read_text())
            df = pd.DataFrame(raw["data"])
            df["Date"] = pd.to_datetime(df["Date"], utc=True)
            return df.set_index("Date"), True, datetime.fromisoformat(raw["fetched_at"])
    return _ttl_cached(f"win:{ticker}:{period}:{interval}", config.WINDOW_TTL_S, load)


# ---------------------------------------------------------------- metrics
def _ret(close: pd.Series, n: int) -> float:
    n = min(n, len(close) - 1)
    return float(close.iloc[-1] / close.iloc[-1 - n] - 1)


def _info(ticker: str) -> tuple[float | None, float | None]:
    try:
        info = yf.Ticker(ticker).info or {}
        pe = info.get("trailingPE")
        mc = info.get("marketCap")
        return (float(pe) if pe else None, float(mc) if mc else None)
    except Exception:  # noqa: BLE001
        return None, None


def compute_metrics(ticker: str, with_info: bool = True) -> Metrics:
    df, stale_t, fetched = get_window(ticker)
    bdf, stale_b, _ = get_window(config.BENCHMARK)
    close = df["Close"].dropna()
    bclose = bdf["Close"].dropna()
    # align on calendar date (index timezones can differ)
    s = close.copy(); s.index = s.index.date
    b = bclose.copy(); b.index = b.index.date
    joined = pd.concat([s.rename("s"), b.rename("b")], axis=1, join="inner").dropna()
    rets = joined.pct_change().dropna()

    r4, r3 = _ret(close, 20), _ret(close, 60)
    b4, b3 = _ret(bclose, 20), _ret(bclose, 60)
    d = close.pct_change().dropna()
    vol_d20 = float(d.tail(20).std())
    vol_d60 = float(d.tail(60).std())
    cov = np.cov(rets["s"], rets["b"])
    beta = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 0 else 1.0
    peak = close.cummax()
    mdd = float((close / peak - 1).min())
    dist_high = float(close.iloc[-1] / close.max() - 1)
    pe, mc = _info(ticker) if with_info else (None, None)
    return Metrics(
        ticker=ticker, ret_4w=r4, ret_3m=r3, bench_ret_4w=b4, bench_ret_3m=b3,
        rel_ret_4w=r4 - b4, rel_ret_3m=r3 - b3,
        vol_20d=vol_d20 * math.sqrt(252), vol_60d=vol_d60 * math.sqrt(252), vol_daily=vol_d60,
        beta_6m=beta, max_drawdown_6m=mdd, dist_from_high_6m=dist_high,
        pe=pe, market_cap=mc, fetched_at=fetched, stale=stale_t or stale_b,
    )


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def metrics_to_document(m: Metrics) -> Document:
    """One passage per metric, so Quant claims are citable like any other source."""
    stamp = f"({SOURCE}, fetched {fmt_ist(m.fetched_at)})"
    bn = config.BENCHMARK_NAME
    lines = [
        f"4-week return: {_pct(m.ret_4w)} vs {bn} {_pct(m.bench_ret_4w)}; relative {_pct(m.rel_ret_4w)} {stamp}.",
        f"3-month return: {_pct(m.ret_3m)} vs {bn} {_pct(m.bench_ret_3m)}; relative {_pct(m.rel_ret_3m)} {stamp}.",
        f"20-day annualised volatility: {m.vol_20d * 100:.1f}% {stamp}.",
        f"60-day annualised volatility: {m.vol_60d * 100:.1f}% {stamp}.",
        f"6-month beta vs {bn}: {m.beta_6m:.2f} {stamp}.",
        f"6-month maximum drawdown: {m.max_drawdown_6m * 100:.1f}% {stamp}.",
        f"Distance from 6-month high: {m.dist_from_high_6m * 100:.1f}% {stamp}.",
    ]
    if m.pe:
        lines.append(f"Trailing P/E: {m.pe:.1f} {stamp}.")
    if m.market_cap:
        lines.append(f"Market capitalisation: ₹{m.market_cap / 1e7:,.0f} crore {stamp}.")
    return Document(
        ticker=m.ticker, title=f"Market metrics for {m.ticker}", source_name=SOURCE,
        source_type="market_data", url=f"https://finance.yahoo.com/quote/{m.ticker}",
        published_at=m.fetched_at, fetched_at=m.fetched_at, text="\n".join(lines),
        trust_tier=1, status="verified",
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
