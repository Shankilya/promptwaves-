"""Signal Desk — Streamlit entry point: disclaimer banner + 6 tabs."""
from __future__ import annotations

import html
import logging
import re

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

import config
from agents.classifier import get_classifier
from core.feed import FeedStore
from core.gatekeeper import screen_all, summary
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


def rescreen() -> None:
    """Gatekeeper runs over the whole feed whenever it changes (corroboration is cross-document)."""
    docs = list(feed().docs.values())
    try:
        screen_all(docs, classifier=get_classifier())
    except Exception as e:  # noqa: BLE001 - fail closed, never crash
        logging.exception("gatekeeper failed")
        for d in docs:
            if d.source_type != "market_data":
                d.downgrade("unverified")
        st.session_state["gatekeeper_error"] = str(e)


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
    rescreen()


# ---------------------------------------------------------------- safe rendering
_MD = re.compile(r"([\\`*_{}\[\]()#+\-!|<>~$])")


def md_safe(s: str) -> str:
    """Untrusted feed text must never render as markdown, links or images."""
    return _MD.sub(r"\\\1", s.replace("\n", " "))


def when(d: Document) -> str:
    return d.published_at.astimezone(config.IST).strftime("%d %b %Y %H:%M IST") if d.published_at else "time unknown"


def flag_chips(d: Document) -> str:
    return " ".join(f"`{f.code}`" for f in d.flags if f.code != "LOW_TRUST_SOURCE")


def safe_link(url: str | None) -> bool:
    return bool(url) and url.startswith(("http://", "https://"))  # type: ignore[union-attr]


def doc_card(d: Document) -> None:
    with st.container(border=True):
        st.markdown(f"**[{d.id}] {md_safe(d.title)}**  \n{STATUS_BADGE[d.status]} · tier {d.trust_tier} · "
                    f"{md_safe(d.source_name)} · {when(d)} {flag_chips(d)}")
        if safe_link(d.url):
            st.caption(f"[source link]({d.url})")


# ---------------------------------------------------------------- tabs
def analyze_tab() -> None:
    names = {t: f"{config.COMPANY_NAMES[t]} ({t})" for t in config.UNIVERSE}
    c1, c2 = st.columns([3, 1])
    ticker = c1.selectbox("Stock", list(config.UNIVERSE), format_func=names.get)
    if c2.button("↻ Refresh live data", use_container_width=True):
        market._CACHE.clear()
        news._CACHE.clear()
        feed().reset()
        st.session_state.loaded = set()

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
            s = df["Close"].copy()
            s.index = s.index.date
            b = bdf["Close"].copy()
            b.index = b.index.date
            j = pd.concat([s.rename(config.COMPANY_NAMES[ticker]), b.rename(config.BENCHMARK_NAME)], axis=1).dropna()
            reb = j / j.iloc[0] * 100
            reb.index = pd.to_datetime(reb.index)
            fig = px.line(reb, labels={"value": "rebased (100 = start)", "index": "", "variable": ""})
            fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, use_container_width=True, config={"staticPlot": True})
            st.caption("6-month performance, rebased to 100. Fetched live from yfinance.")
        except Exception:  # noqa: BLE001
            pass
        metric_docs = feed().list(ticker, include_macro=False, source_type="market_data")
        if metric_docs:
            with st.expander(f"Citable metric passages ({metric_docs[-1].id})"):
                for p in metric_docs[-1].passages:
                    st.markdown(f"`[{p.id}]` {md_safe(p.text)}")

    st.subheader("Live news feed")
    counts = summary(feed().list(ticker))
    st.caption(f"Headlines + snippets from Google News RSS, screened by the Gatekeeper: "
               f"✅ {counts['verified']} verified · ⏳ {counts['unverified']} unverified · "
               f"⛔ {counts['quarantined']} quarantined. Only verified passages reach the agents. "
               f"Details in the 📄 Sources tab.")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{config.COMPANY_NAMES[ticker]}**")
        news_docs = [d for d in feed().list(ticker, include_macro=False) if d.source_type != "market_data"]
        if not news_docs:
            st.info("No company news fetched (RSS unreachable or empty).")
        for d in news_docs:
            doc_card(d)
    with right:
        st.markdown("**Macro / market-wide**")
        for d in (x for x in feed().docs.values() if x.ticker is None):
            doc_card(d)


def sources_tab() -> None:
    docs = list(feed().docs.values())
    if not docs:
        st.info("Feed is empty — open the Analyze tab to load live data.")
        return
    c = summary(docs)
    a, b, cc, dd = st.columns(4)
    a.metric("Documents", len(docs))
    b.metric("✅ Verified", c["verified"])
    cc.metric("⏳ Unverified", c["unverified"])
    dd.metric("⛔ Quarantined", c["quarantined"])

    f1, f2, f3, f4 = st.columns(4)
    statuses = f1.multiselect("Status", list(STATUS_BADGE), default=list(STATUS_BADGE), format_func=STATUS_BADGE.get)
    tick_opts = ["All", "Market-wide"] + sorted({d.ticker for d in docs if d.ticker})
    tsel = f2.selectbox("Ticker", tick_opts)
    types = sorted({d.source_type for d in docs})
    type_sel = f3.multiselect("Source type", types, default=types)
    jump = f4.text_input("Jump to passage", placeholder="e.g. D7:P2").strip().upper()

    shown = [d for d in docs if d.status in statuses and d.source_type in type_sel
             and (tsel == "All" or (tsel == "Market-wide" and d.ticker is None) or d.ticker == tsel)]
    if jump:
        hit = feed().get_passage(jump)
        if not hit:
            st.warning(f"No passage {md_safe(jump)} in the current feed.")
        else:
            shown = [hit[0]]
    order = {"quarantined": 0, "unverified": 1, "verified": 2}
    shown.sort(key=lambda d: (order[d.status], int(d.id[1:])))
    st.caption(f"Showing {len(shown)} of {len(docs)}")
    for d in shown:
        with st.expander(f"{STATUS_BADGE[d.status]} · \\[{d.id}\\] {md_safe(d.title[:110])}",
                         expanded=bool(jump) or d.status == "quarantined"):
            fetched = d.fetched_at.astimezone(config.IST).strftime("%d %b %Y %H:%M IST")
            st.markdown(f"**Source:** {md_safe(d.source_name)} · **type:** {d.source_type} · "
                        f"**tier:** {d.trust_tier} · **ticker:** {d.ticker or 'market-wide'}  \n"
                        f"**Published:** {when(d)} · **Fetched:** {fetched}")
            if safe_link(d.url):
                st.markdown(f"[Open source]({d.url})")
            icon = {"quarantined": "⛔", "unverified": "⏳"}.get(d.status, "ℹ️")
            for f in d.flags:
                st.markdown(f"{icon} **{f.code}** — {md_safe(f.detail)}")
                if f.evidence:
                    st.code(html.unescape(f.evidence), language=None, wrap_lines=True)
            if d.status == "quarantined":
                st.caption("Quarantined content is never shown to any agent. The raw text is withheld here; "
                           "the caught snippet is shown above.")
                continue
            for p in d.passages:
                txt = md_safe(p.text)
                st.markdown(f":orange-background[`[{p.id}]` {txt}]" if p.id == jump else f"`[{p.id}]` {txt}")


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
    sources_tab()
with tabs[4]:
    placeholder(6)
with tabs[5]:
    placeholder(6)
