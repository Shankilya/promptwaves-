"""Signal Desk — Streamlit entry point: disclaimer banner + 6 tabs."""
from __future__ import annotations

import logging

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

import config
from core.feed import FeedStore
from data import market, news
from models import Document

load_dotenv()
logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title=config.APP_NAME, page_icon="📡", layout="wide")

STATUS_BADGE = {"verified": "✅ Verified", "unverified": "⏳ Unverified", "quarantined": "⛔ Quarantined"}


# ---------------------------------------------------------------- state
def feed() -> FeedStore:
    if "feed" not in st.session_state:
        st.session_state.feed = FeedStore()
        st.session_state.loaded = set()
    return st.session_state.feed


def load_live(ticker: str) -> None:
    """Pull live metrics + news for a ticker into the feed once per session (or on refresh)."""
    fs = feed()
    if ticker in st.session_state.loaded:
        return
    try:
        m = market.compute_metrics(ticker)
        fs.add(market.metrics_to_document(m))
        st.session_state[f"metrics:{ticker}"] = m
    except Exception as e:  # noqa: BLE001
        st.session_state[f"metrics_err:{ticker}"] = str(e)
    fs.add_many(news.get_company_news(ticker))
    if "__macro__" not in st.session_state.loaded:
        fs.add_many(news.get_macro_news())
        st.session_state.loaded.add("__macro__")
    st.session_state.loaded.add(ticker)


# ---------------------------------------------------------------- UI bits
def doc_card(d: Document) -> None:
    when = d.published_at.astimezone(config.IST).strftime("%d %b %Y %H:%M IST") if d.published_at else "time unknown"
    flags = " ".join(f"`{f.code}`" for f in d.flags)
    with st.container(border=True):
        st.markdown(f"**[{d.id}] {d.title}**  \n{STATUS_BADGE[d.status]} · tier {d.trust_tier} · "
                    f"{d.source_name} · {when} {flags}")
        if d.url:
            st.caption(f"[source link]({d.url})")


def analyze_tab() -> None:
    names = {t: f"{config.COMPANY_NAMES[t]} ({t})" for t in config.UNIVERSE}
    c1, c2 = st.columns([3, 1])
    ticker = c1.selectbox("Stock", list(config.UNIVERSE), format_func=names.get)
    if c2.button("↻ Refresh live data", use_container_width=True):
        market._CACHE.clear(); news._CACHE.clear()
        st.session_state.feed.reset(); st.session_state.loaded = set()

    try:
        q = market.get_live_quote(ticker)
        with st.container(border=True):
            a, b, c = st.columns([2, 2, 3])
            a.metric(config.COMPANY_NAMES[ticker], f"₹{q.price:,.2f}", f"{q.change_pct:+.2f}%")
            label = "⚠ data as of" if q.stale else "live as of"
            b.markdown(f"**{label} {q.as_of.strftime('%d %b %Y %H:%M IST')}**  \nsource: {q.source}")
            c.caption("Yahoo Finance quotes for NSE can be delayed by up to ~15 minutes. "
                      "Outside market hours the last traded price is shown.")
    except Exception as e:  # noqa: BLE001
        st.error(f"Live quote unavailable right now ({e}). Try refresh in a moment.")

    with st.spinner("Fetching live metrics and news…"):
        load_live(ticker)

    st.subheader(f"Metrics vs {config.BENCHMARK_NAME}")
    m = st.session_state.get(f"metrics:{ticker}")
    if m is None:
        st.warning(f"Metrics unavailable: {st.session_state.get(f'metrics_err:{ticker}', 'unknown error')}")
    else:
        if m.stale:
            st.warning(f"⚠ data as of {market.fmt_ist(m.fetched_at)} (live fetch failed; showing last good snapshot)")
        cols = st.columns(4)
        cols[0].metric("4-week return", f"{m.ret_4w*100:+.1f}%", f"{m.rel_ret_4w*100:+.1f}% vs NIFTY")
        cols[1].metric("3-month return", f"{m.ret_3m*100:+.1f}%", f"{m.rel_ret_3m*100:+.1f}% vs NIFTY")
        cols[2].metric("Volatility 20d (ann.)", f"{m.vol_20d*100:.1f}%", f"60d: {m.vol_60d*100:.1f}%",
                       delta_color="off")
        cols[3].metric("Beta (6m)", f"{m.beta_6m:.2f}")
        cols = st.columns(4)
        cols[0].metric("Max drawdown (6m)", f"{m.max_drawdown_6m*100:.1f}%")
        cols[1].metric("From 6m high", f"{m.dist_from_high_6m*100:.1f}%")
        cols[2].metric("Trailing P/E", f"{m.pe:.1f}" if m.pe else "n/a")
        cols[3].metric("Market cap", f"₹{m.market_cap/1e7:,.0f} cr" if m.market_cap else "n/a")
        try:
            df, _, _ = market.get_window(ticker)
            bdf, _, _ = market.get_window(config.BENCHMARK)
            s = df["Close"]; s.index = s.index.date
            b = bdf["Close"]; b.index = b.index.date
            j = pd.concat([s.rename(config.COMPANY_NAMES[ticker]), b.rename(config.BENCHMARK_NAME)], axis=1).dropna()
            reb = (j / j.iloc[0] * 100)
            reb.index = pd.to_datetime(reb.index)
            fig = px.line(reb, labels={"value": "rebased (100 = start)", "index": "", "variable": ""})
            fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, use_container_width=True, config={"staticPlot": True})
            st.caption("6-month performance, rebased to 100. Fetched live from yfinance.")
        except Exception:  # noqa: BLE001
            pass
        metric_docs = [d for d in feed().list(ticker, include_macro=False, source_type="market_data")]
        if metric_docs:
            with st.expander(f"Citable metric passages ({metric_docs[-1].id})"):
                for p in metric_docs[-1].passages:
                    st.markdown(f"`[{p.id}]` {p.text}")

    st.subheader("Live news feed")
    st.caption("Headlines + snippets from Google News RSS. Gatekeeper screening arrives in Phase 2; "
               "until then every item shows as unverified.")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{config.COMPANY_NAMES[ticker]}**")
        docs = feed().list(ticker, include_macro=False)
        news_docs = [d for d in docs if d.source_type != "market_data"]
        if not news_docs:
            st.info("No company news fetched (RSS unreachable or empty).")
        for d in news_docs:
            doc_card(d)
    with right:
        st.markdown("**Macro / market-wide**")
        for d in (x for x in feed().docs.values() if x.ticker is None):
            doc_card(d)


def placeholder(phase: int) -> None:
    st.info(f"Coming in Phase {phase}.")


# ---------------------------------------------------------------- layout
st.warning(config.DISCLAIMER)
st.title("📡 Signal Desk")
st.caption("Autonomous multi-agent research desk for Indian equities · live data · paper trading only")

tabs = st.tabs(["🔍 Analyze", "💼 Portfolio", "⚡ Shock Console", "📄 Sources", "🛡️ Trust & Evals", "ℹ️ Method"])
with tabs[0]:
    analyze_tab()
with tabs[1]:
    placeholder(4)
with tabs[2]:
    placeholder(5)
with tabs[3]:
    placeholder(2)
with tabs[4]:
    placeholder(6)
with tabs[5]:
    placeholder(6)
