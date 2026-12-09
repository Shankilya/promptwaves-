"""SignalMind AI (Signal Desk) — Autonomous Multi-Agent Indian Equity Research Desk."""

from __future__ import annotations

import html
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import altair as alt
from dotenv import load_dotenv
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from agents.explainer import generate_explanation, synthesize_speech
from core.feed import FeedStore
from core.forecast import resolve_and_score
from core.gatekeeper import run_gatekeeper
from core.guardrails import DISCLAIMER_BANNER, reframe_user_query
from core.pipeline import run_analysis
from core.risk import build_portfolio
from core.shock import ShockDiff, execute_shock, load_shock_presets
from data.market import build_metric_document, compute_metrics, get_live_quote, get_window
from data.news import fetch_macro_news, fetch_news_for_ticker
from llm.client import has_any_llm_key
from models import Claim, LedgerEntry, PortfolioSnapshot, RunResult
from ui.icons import svg_icon
from ui.theme import inject_zenith_theme

load_dotenv()

st.set_page_config(
    page_title="SignalMind AI — Equity Research Desk",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_zenith_theme()

_NAV_PAGES: list[tuple[str, str, str]] = [
    ("analyze", "Overview & Analyze", "RESEARCH DESK"),
    ("portfolio", "Paper Portfolio", "RESEARCH DESK"),
    ("shock", "Investigation Room", "RESEARCH DESK"),
    ("sources", "Sources & Gatekeeper", "AUDIT & GOVERNANCE"),
    ("evals", "Trust & Evals", "AUDIT & GOVERNANCE"),
    ("method", "Methodology", "AUDIT & GOVERNANCE"),
]


def _get_feed_store() -> FeedStore:
    if "feed_store" not in st.session_state:
        st.session_state.feed_store = FeedStore()
    return st.session_state.feed_store


def _get_run_results() -> dict[str, RunResult]:
    if "run_results" not in st.session_state:
        st.session_state.run_results = {}
    return st.session_state.run_results


def _get_portfolio_state() -> dict:
    if "portfolio_state" not in st.session_state:
        st.session_state.portfolio_state = {
            "peak_equity_inr": config.INITIAL_CAPITAL_INR,
            "current_equity_inr": config.INITIAL_CAPITAL_INR,
            "prev_weights": {},
            "ledger": [],
            "snapshot": None,
        }
    return st.session_state.portfolio_state


def _rebuild_portfolio_from_runs(run_results: dict[str, RunResult]) -> PortfolioSnapshot | None:
    forecasts = [r.forecast for r in run_results.values() if r.forecast is not None]
    if not forecasts:
        return None
    metrics_map = {tk: r.metrics for tk, r in run_results.items()}
    pstate = _get_portfolio_state()
    snap, new_entries = build_portfolio(
        forecasts,
        metrics_map,
        capital_inr=config.INITIAL_CAPITAL_INR,
        peak_equity_inr=pstate["peak_equity_inr"],
        current_equity_inr=pstate["current_equity_inr"],
        prev_weights=pstate["prev_weights"],
    )
    pstate["prev_weights"] = {p.ticker: p.target_weight for p in snap.positions}
    if new_entries:
        pstate["ledger"] = new_entries + pstate["ledger"]
    pstate["snapshot"] = snap
    return snap


@st.cache_data(ttl=config.QUOTE_TTL_SECONDS, show_spinner=False)
def _cached_quote(ticker: str):
    return get_live_quote(ticker)


@st.cache_data(ttl=config.WINDOW_TTL_SECONDS, show_spinner=False)
def _cached_metrics(ticker: str):
    return compute_metrics(ticker)


@st.cache_data(ttl=config.NEWS_TTL_SECONDS, show_spinner=False)
def _cached_news(ticker: str):
    return fetch_news_for_ticker(ticker)


def _status_pill_html(status: str) -> str:
    if status == "verified":
        return f'<span class="z-pill z-pill-lime">{svg_icon("check", 12, "#C4F82A")} VERIFIED</span>'
    if status == "unverified":
        return f'<span class="z-pill z-pill-warn">{svg_icon("clock", 12, "#FACC15")} UNVERIFIED</span>'
    return f'<span class="z-pill z-pill-danger">{svg_icon("alert", 12, "#F87171")} QUARANTINED</span>'


def _status_label_plain(status: str) -> str:
    return {"verified": "[VERIFIED]", "unverified": "[UNVERIFIED]", "quarantined": "[QUARANTINED]"}.get(
        status, "[UNKNOWN]"
    )


def _kpi_card_html(
    label: str,
    value: str,
    delta_text: str,
    delta_tone: str = "muted",
    icon_name: str = "quant",
) -> str:
    tone_cls = {"pos": "z-pos", "neg": "z-neg", "warn": "z-warn", "muted": "z-muted"}.get(
        delta_tone, "z-muted"
    )
    return (
        f'<div class="z-card">'
        f'  <div class="z-kpi-label"><span>{html.escape(label)}</span>{svg_icon(icon_name, 15, "#9CA39B")}</div>'
        f'  <div class="z-kpi-val">{html.escape(value)}</div>'
        f'  <div class="z-kpi-delta {tone_cls}">{html.escape(delta_text)}</div>'
        f"</div>"
    )


def _render_claim_with_chip(claim: Claim, feed: FeedStore) -> None:
    st.markdown(
        f'<div style="padding:6px 0;border-bottom:1px solid #1E221E;">'
        f'<span style="color:#E5E7E4;font-size:0.89rem;">{html.escape(claim.text)}</span> '
        f'<span class="z-pill z-pill-lime" style="font-size:0.70rem;padding:1px 7px;">{html.escape(claim.passage_id)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    lookup = feed.get_passage(claim.passage_id)
    if lookup:
        doc, passage = lookup
        with st.popover(f"Source [{claim.passage_id}] — {doc.source_name}", use_container_width=False):
            st.markdown(f"**Source:** {doc.source_name} (Tier {doc.trust_tier} • `{doc.source_type}`)")
            st.caption(f"Fetched: {doc.fetched_at.strftime('%d %b %Y %H:%M UTC')}")
            st.info(passage.text)
            st.caption(f"Matched quote: \"{claim.quote}\"")
            if doc.url:
                st.markdown(f"[Open original source]({doc.url})")


def _render_performance_chart(stock_df: pd.DataFrame, nifty_df: pd.DataFrame, ticker: str) -> None:
    # Avoid dots in Vega-Lite field names (e.g. 'RELIANCE.NS' gets parsed as nested JSON path!)
    s_norm = (stock_df["Close"] / stock_df["Close"].iloc[0] * 100.0).rename("StockIndex")
    n_norm = (nifty_df["Close"] / nifty_df["Close"].iloc[0] * 100.0).rename("NiftyIndex")
    combined = pd.concat([s_norm, n_norm], axis=1).dropna().reset_index()
    date_col = combined.columns[0]
    combined = combined.rename(columns={date_col: "Date"})

    melted = pd.concat(
        [
            combined[["Date", "StockIndex"]].rename(columns={"StockIndex": "Index"}).assign(Series=ticker),
            combined[["Date", "NiftyIndex"]].rename(columns={"NiftyIndex": "Index"}).assign(Series="NIFTY 50"),
        ],
        ignore_index=True,
    )

    y_min = float(min(combined["StockIndex"].min(), combined["NiftyIndex"].min())) * 0.985
    y_max = float(max(combined["StockIndex"].max(), combined["NiftyIndex"].max())) * 1.015
    y_scale = alt.Scale(domain=[round(y_min, 1), round(y_max, 1)], zero=False)

    stock_area = (
        alt.Chart(combined)
        .mark_area(
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(196, 248, 42, 0.24)", offset=0),
                    alt.GradientStop(color="rgba(196, 248, 42, 0.0)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            )
        )
        .encode(
            x=alt.X("Date:T", axis=alt.Axis(title=None, grid=False, labelColor="#666B65", domainColor="#222622")),
            y=alt.Y("StockIndex:Q", scale=y_scale, axis=alt.Axis(title=None, gridColor="#1D211D", labelColor="#666B65", domainColor="#222622")),
            y2=alt.datum(round(y_min, 1)),
        )
    )

    stock_line = (
        alt.Chart(combined)
        .mark_line(color="#C4F82A", strokeWidth=2.6)
        .encode(
            x="Date:T",
            y=alt.Y("StockIndex:Q", scale=y_scale),
            tooltip=[
                alt.Tooltip("Date:T", title="Date"),
                alt.Tooltip("StockIndex:Q", title=ticker, format=".2f"),
            ],
        )
    )

    nifty_line = (
        alt.Chart(combined)
        .mark_line(color="#7C837B", strokeDash=[5, 4], strokeWidth=1.8)
        .encode(
            x="Date:T",
            y=alt.Y("NiftyIndex:Q", scale=y_scale),
            tooltip=[
                alt.Tooltip("Date:T", title="Date"),
                alt.Tooltip("NiftyIndex:Q", title="NIFTY 50", format=".2f"),
            ],
        )
    )

    legend_points = (
        alt.Chart(melted)
        .mark_point(opacity=0)
        .encode(
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=[ticker, "NIFTY 50"], range=["#C4F82A", "#7C837B"]),
                legend=alt.Legend(orient="top-right", title=None, labelColor="#9CA39B"),
            )
        )
    )

    chart = (
        alt.layer(stock_area, nifty_line, stock_line, legend_points)
        .properties(
            height=285,
            background="transparent",
            autosize=alt.AutoSizeParams(type="fit", contains="padding"),
            title=alt.TitleParams(
                text="6-Month Indexed Performance vs NIFTY 50 (Base = 100)",
                color="#9CA39B",
                font="Sora",
                fontSize=13,
                anchor="start",
            ),
        )
        .configure_view(strokeWidth=0)
        .interactive()
    )
    st.altair_chart(chart, use_container_width=True)


def _render_sidebar(feed: FeedStore, run_results: dict[str, RunResult]) -> str:
    if "active_page" not in st.session_state:
        st.session_state.active_page = "analyze"

    with st.sidebar:
        st.markdown(
            f"""
            <div class="z-sidebar-brand">
              {svg_icon("brand_bolt", 28)}
              <div>
                <div class="zenith-heading" style="font-size:1.05rem;font-weight:700;line-height:1.15;">SignalMind AI</div>
                <div style="font-size:0.72rem;color:#9CA39B;">Autonomous Equity Desk</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        icon_map = {
            "analyze": "overview",
            "portfolio": "portfolio",
            "shock": "shock",
            "sources": "sources",
            "evals": "shield",
            "method": "layers",
        }

        last_section = None
        for page_id, label, section in _NAV_PAGES:
            if section != last_section:
                st.markdown(f'<div class="z-sidebar-section">{section}</div>', unsafe_allow_html=True)
                last_section = section
            is_active = st.session_state.active_page == page_id
            if st.button(
                label,
                key=f"nav_{page_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_page = page_id
                st.rerun()

        # Zenith "Unlock AI Pro"-style Engine & Fallback Status Card
        llm_ready = has_any_llm_key()
        analyzed_cnt = len(run_results)
        st.markdown(
            f"""
            <div class="z-pro-card">
              <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                {svg_icon("brand_bolt", 22)}
                <span class="zenith-heading" style="font-size:0.92rem;font-weight:600;">3-Tier LLM Failover</span>
              </div>
              <div style="font-size:0.76rem;color:#9CA39B;line-height:1.45;margin-bottom:10px;">
                Groq Primary → Gemini Flash → NVIDIA NIM. Deterministic Gatekeeper & Citation Verifier active.
              </div>
              <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.74rem;">
                <span class="z-pill {'z-pill-lime' if llm_ready else 'z-pill-warn'}">
                  {'ENGINE READY' if llm_ready else 'OFFLINE FALLBACK'}
                </span>
                <span class="zenith-mono" style="color:#9CA39B;">{analyzed_cnt}/8 run</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="z-profile-row">
              <div style="width:32px;height:32px;border-radius:50%;background:#C4F82A;color:#0C0D0C;
                          display:flex;align-items:center;justify-content:center;font-weight:700;
                          font-family:'Sora',sans-serif;font-size:0.85rem;">SM</div>
              <div>
                <div style="font-size:0.82rem;font-weight:600;color:#F4F5F3;">Signal Desk</div>
                <div style="font-size:0.70rem;color:#9CA39B;">Paper Research Mode</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state.active_page


def _render_analyze_tab(feed: FeedStore, run_results: dict[str, RunResult]) -> None:
    col_pick, col_lang, col_btn = st.columns([2.7, 1.0, 1.1])
    with col_pick:
        ticker = st.selectbox(
            "Select NSE Instrument",
            options=config.TICKERS,
            format_func=lambda t: f"{t} — {config.COMPANY_NAMES[t]} ({config.SECTORS[t]})",
            index=0,
        )
    with col_lang:
        lang = st.selectbox(
            "Explainer Language",
            options=["en", "hi", "mr"],
            format_func=lambda c: {"en": "English", "hi": "हिन्दी (Hindi)", "mr": "मराठी (Marathi)"}[c],
            index=0,
        )
    with col_btn:
        st.write("")
        st.write("")
        run_btn = st.button("Run Analysis", use_container_width=True, type="primary")

    try:
        quote = _cached_quote(ticker)
        metrics, stock_df, nifty_df = _cached_metrics(ticker)

        if quote.is_stale_fallback or metrics.is_stale_fallback:
            st.warning(quote.stale_note or metrics.stale_note or "Serving cached market snapshot.")

        # Top 5 Zenith KPI Bento Cards
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.markdown(
            _kpi_card_html(
                quote.company_name,
                f"₹{quote.last_price:,.2f}",
                f"{quote.change_pct:+.2f}% today",
                "pos" if quote.change_pct >= 0 else "neg",
                "trend_up" if quote.change_pct >= 0 else "trend_down",
            ),
            unsafe_allow_html=True,
        )
        k2.markdown(
            _kpi_card_html(
                "4W vs NIFTY 50",
                f"{metrics.ret_4w_pct:+.2f}%",
                f"{metrics.rel_ret_4w_pct:+.2f}% relative",
                "pos" if metrics.rel_ret_4w_pct >= 0 else "neg",
                "quant",
            ),
            unsafe_allow_html=True,
        )
        k3.markdown(
            _kpi_card_html(
                "3M vs NIFTY 50",
                f"{metrics.ret_3m_pct:+.2f}%",
                f"{metrics.rel_ret_3m_pct:+.2f}% relative",
                "pos" if metrics.rel_ret_3m_pct >= 0 else "neg",
                "quant",
            ),
            unsafe_allow_html=True,
        )
        k4.markdown(
            _kpi_card_html(
                "20D Ann. Volatility",
                f"{metrics.vol_20d_ann_pct:.2f}%",
                f"6M Beta {metrics.beta_6m:.2f}",
                "muted",
                "layers",
            ),
            unsafe_allow_html=True,
        )
        k5.markdown(
            _kpi_card_html(
                "6M Max Drawdown",
                f"{metrics.max_drawdown_6m_pct:.2f}%",
                f"{metrics.dist_from_6m_high_pct:+.2f}% from peak",
                "warn" if metrics.max_drawdown_6m_pct < -10 else "muted",
                "shield",
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div style="font-size:0.78rem;color:#9CA39B;margin:2px 0 16px 2px;">'
            f'Live as of <span class="zenith-mono" style="color:#F4F5F3;">{html.escape(quote.timestamp_ist)}</span>'
            f' &bull; Source: {html.escape(quote.source)}'
            f' &bull; Sector: <span style="color:#F4F5F3;">{html.escape(config.SECTORS[ticker])}</span>'
            + (f' &bull; P/E: <span class="zenith-mono">{metrics.pe_ratio:.1f}x</span>' if metrics.pe_ratio else "")
            + (f' &bull; MCap: <span class="zenith-mono">₹{metrics.market_cap_cr:,.0f} Cr</span>' if metrics.market_cap_cr else "")
            + "</div>",
            unsafe_allow_html=True,
        )

        if run_btn:
            _cached_quote.clear()
            _cached_metrics.clear()
            _cached_news.clear()
            progress_box = st.status(f"Running SignalMind pipeline for {ticker}...", expanded=True)

            def _on_step(msg: str) -> None:
                progress_box.write(msg)

            res = run_analysis(
                ticker,
                feed=feed,
                refresh_live=True,
                language=lang,  # type: ignore[arg-type]
                progress_cb=_on_step,
            )
            progress_box.update(label=f"Analysis complete for {ticker}", state="complete", expanded=False)
            run_results[ticker] = res
            _rebuild_portfolio_from_runs(run_results)

        if not feed.list_documents(ticker=ticker):
            news_docs = _cached_news(ticker)
            feed.clear()
            feed.add_existing_document(build_metric_document(quote, metrics, doc_id="D1"), lines_as_passages=True)
            for nd in news_docs:
                feed.add_existing_document(nd)
            run_gatekeeper(feed.list_documents(), use_llm=has_any_llm_key())

        res = run_results.get(ticker)
        if res is not None and res.forecast is not None:
            if res.llm_notice:
                st.warning(res.llm_notice)

            fc = res.forecast
            dir_pill = {
                "outperform": f'<span class="z-pill z-pill-lime">{svg_icon("trend_up", 13, "#C4F82A")} OUTPERFORM</span>',
                "underperform": f'<span class="z-pill z-pill-danger">{svg_icon("trend_down", 13, "#F87171")} UNDERPERFORM</span>',
                "neutral": f'<span class="z-pill z-pill-warn">{svg_icon("clock", 13, "#FACC15")} NEUTRAL</span>',
            }[fc.direction]

            # Featured Zenith Forecast Glow Card + Chart
            fc_col, ch_col = st.columns([1.05, 1.35])
            with fc_col:
                prob_pct = fc.final_p * 100.0
                st.markdown(
                    f"""
                    <div class="z-card-glow">
                      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                        <span class="zenith-heading" style="font-size:1.0rem;font-weight:600;">4-Week Forecast vs NIFTY 50</span>
                        {dir_pill}
                      </div>
                      <div style="display:flex;align-items:baseline;gap:14px;margin-top:6px;">
                        <span class="zenith-mono" style="font-size:2.6rem;font-weight:700;color:#F4F5F3;">{prob_pct:.1f}%</span>
                        <span class="zenith-mono z-pos" style="font-size:0.9rem;">{fc.adjustment_pp:+.1f} pp Judge adj</span>
                      </div>
                      <div class="z-gauge-track">
                        <div class="z-gauge-fill" style="width:{min(max(prob_pct, 2.0), 100.0):.1f}%;"></div>
                      </div>
                      <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#9CA39B;margin-top:10px;">
                        <span>Code Prior: <strong class="zenith-mono" style="color:#F4F5F3;">{fc.prior_p * 100:.1f}%</strong></span>
                        <span>Citation Integrity: <strong class="zenith-mono" style="color:#C4F82A;">{res.citation_integrity * 100:.0f}%</strong> ({res.verified_claim_count}/{res.total_claim_count})</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with ch_col:
                _render_performance_chart(stock_df, nifty_df, ticker)

            # Judge Thesis & What would change my mind
            j_col1, j_col2 = st.columns([1.4, 1.0])
            with j_col1:
                st.markdown(
                    f'<div class="z-card"><div class="z-kpi-label"><span>Judge Thesis & Cited Reasons</span>'
                    f'{svg_icon("judge", 16, "#C4F82A")}</div>'
                    f'<p style="color:#E5E7E4;font-size:0.92rem;line-height:1.55;margin-bottom:10px;">{html.escape(fc.thesis)}</p>',
                    unsafe_allow_html=True,
                )
                for reason in fc.key_reasons:
                    _render_claim_with_chip(reason, feed)
                if fc.confidence_note:
                    st.caption(f"Confidence note: {fc.confidence_note}")
                st.markdown("</div>", unsafe_allow_html=True)
            with j_col2:
                items_html = "".join(
                    f'<li style="margin-bottom:8px;color:#CBD1CA;font-size:0.89rem;">{html.escape(item)}</li>'
                    for item in fc.what_would_change_my_mind
                )
                st.markdown(
                    f'<div class="z-card"><div class="z-kpi-label"><span>What Would Change My Mind</span>'
                    f'{svg_icon("refresh", 15, "#9CA39B")}</div>'
                    f'<ul style="padding-left:18px;margin:6px 0;">{items_html}</ul></div>',
                    unsafe_allow_html=True,
                )

            # 3-Column AI Debate Interface
            st.markdown(
                f'<div class="zenith-heading" style="font-size:1.15rem;font-weight:600;margin:14px 0 10px 0;">'
                f'{svg_icon("sparkles", 18, "#C4F82A")} Multi-Agent Debate (Verified Evidence Only)</div>',
                unsafe_allow_html=True,
            )
            d_cols = st.columns(3)
            agent_meta = {
                "Bull": ("Bull Analyst", "trend_up", "#C4F82A"),
                "Bear": ("Bear Analyst", "trend_down", "#EF4444"),
                "Quant": ("Quant Analyst", "quant", "#9CA39B"),
            }
            for col, arg in zip(d_cols, res.arguments):
                title_lbl, ic_name, ic_col = agent_meta.get(arg.agent, (arg.agent, "info", "#9CA39B"))
                with col:
                    st.markdown(
                        f'<div class="z-card"><div class="z-kpi-label">'
                        f'<span class="zenith-heading" style="font-size:0.95rem;color:#F4F5F3;">{title_lbl}</span>'
                        f'{svg_icon(ic_name, 16, ic_col)}</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption("Round 1 — Core Thesis")
                    if not arg.points:
                        st.info("No verified points.")
                    for pt in arg.points:
                        _render_claim_with_chip(pt, feed)
                    if arg.rebuttal:
                        st.caption("Round 2 — Rebuttal")
                        for rb in arg.rebuttal:
                            _render_claim_with_chip(rb, feed)
                    st.markdown("</div>", unsafe_allow_html=True)

            # Plain-Language Summary & Voice (generate on demand if skipped in batch mode or language changed)
            needs_explain = (res.language != lang) or any(
                s.step == "explain" and s.status == "skipped" for s in res.trace
            )
            if needs_explain:
                exp = generate_explanation(fc, language=lang)  # type: ignore[arg-type]
                summary_text = exp.summary_localized
                res.explanation_localized = summary_text
                res.language = lang  # type: ignore[assignment]
            else:
                summary_text = res.explanation_localized

            st.markdown(
                f'<div class="z-card-glow"><div class="z-kpi-label">'
                f'<span class="zenith-heading" style="font-size:0.98rem;color:#F4F5F3;">Plain-Language Investor Summary (Class 8 Level)</span>'
                f'{svg_icon("speaker", 16, "#C4F82A")}</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(summary_text)
            if st.button("Play Audio Summary (gTTS)", key=f"tts_{ticker}_{lang}"):
                audio = synthesize_speech(summary_text, lang=lang)  # type: ignore[arg-type]
                if audio:
                    st.audio(audio, format="audio/mp3")
                else:
                    st.info("Audio synthesis unavailable right now.")

            if res.dropped_claims:
                with st.expander(f"Dropped Claims Audit ({len(res.dropped_claims)} failed citation verification)"):
                    for dc in res.dropped_claims:
                        st.markdown(f"- `{dc.passage_id}`: {dc.text} — **{dc.fail_reason}**")

            with st.expander("Ask a Research Question (Advisory Reframe Guardrail)"):
                user_q = st.text_input(
                    "Ask about this stock (e.g., 'Should I buy this now?')",
                    key=f"qa_{ticker}",
                )
                if user_q.strip():
                    reframed = reframe_user_query(user_q, ticker)
                    if reframed != user_q:
                        st.info(f"Advisory Reframe: {reframed}")
                    else:
                        st.write(
                            f"Based on verified research for {ticker}: {fc.thesis} "
                            f"Modeled 4-week outperformance probability vs NIFTY 50 is {fc.final_p * 100:.1f}%."
                        )
        else:
            st.markdown(
                f'<div class="z-card-glow" style="margin-bottom:14px;">'
                f'<div style="display:flex;align-items:center;gap:10px;">'
                f'{svg_icon("sparkles", 18, "#C4F82A")}'
                f'<span style="font-size:0.94rem;color:#F4F5F3;">Click <strong>Run Analysis</strong> above to run the 4-stage Gatekeeper, multi-agent debate, deterministic citation verifier, and calibrated 4-week forecast.</span>'
                f"</div></div>",
                unsafe_allow_html=True,
            )
            _render_performance_chart(stock_df, nifty_df, ticker)
    except Exception as exc:
        st.error(f"Analysis error: {exc}")


def _render_portfolio_tab(feed: FeedStore, run_results: dict[str, RunResult]) -> None:
    pstate = _get_portfolio_state()
    col_a, col_b, col_c = st.columns([1.8, 1.2, 1.2])
    with col_a:
        if st.button("Analyze All 8 NIFTY Stocks & Rebuild Portfolio", type="primary", use_container_width=True):
            prog = st.progress(0.0, text="Pre-warming NIFTY benchmark & macro RSS...")
            # Pre-warm shared benchmark & macro news once so all 8 workers share cache
            try:
                get_live_quote(config.BENCHMARK_TICKER)
                get_window(config.BENCHMARK_TICKER)
                fetch_macro_news()
            except Exception:
                pass

            prog.progress(0.1, text="Running parallel multi-agent analysis across 8 NIFTY stocks...")
            completed = 0
            with ThreadPoolExecutor(max_workers=4) as pool:
                future_map = {
                    pool.submit(run_analysis, tk, refresh_live=False, language="en", skip_explain=True): tk
                    for tk in config.TICKERS
                }
                for fut in as_completed(future_map):
                    tk = future_map[fut]
                    try:
                        run_results[tk] = fut.result()
                    except Exception as exc:
                        st.warning(f"{tk} failed: {exc}")
                    completed += 1
                    prog.progress(
                        0.1 + 0.85 * (completed / len(config.TICKERS)),
                        text=f"Completed {completed}/{len(config.TICKERS)} stocks ({tk})...",
                    )
            prog.progress(1.0, text="Rebuilding risk-managed paper portfolio...")
            _rebuild_portfolio_from_runs(run_results)
            prog.empty()
    with col_b:
        sim_dd = st.number_input(
            "Simulated Paper Equity (INR)",
            min_value=100_000.0,
            max_value=5_000_000.0,
            value=float(pstate["current_equity_inr"]),
            step=50_000.0,
            help="Test the >15% drawdown control rule (e.g., set below ₹8,50,000).",
        )
        if sim_dd != float(pstate["current_equity_inr"]):
            pstate["current_equity_inr"] = sim_dd
            pstate["peak_equity_inr"] = max(pstate["peak_equity_inr"], sim_dd)
            _rebuild_portfolio_from_runs(run_results)
    with col_c:
        st.write("")
        st.write("")
        if st.button("Rebuild from Analyzed Tickers", use_container_width=True):
            _rebuild_portfolio_from_runs(run_results)

    snap: PortfolioSnapshot | None = pstate.get("snapshot")
    if snap is None and run_results:
        snap = _rebuild_portfolio_from_runs(run_results)

    if snap is None:
        st.markdown(
            f'<div class="z-card-glow">{svg_icon("portfolio", 18, "#C4F82A")} '
            "No forecasts cached yet. Run analysis on one or more stocks, or click <strong>Analyze All 8 NIFTY Stocks</strong> above.</div>",
            unsafe_allow_html=True,
        )
        return

    if snap.drawdown_halved:
        st.error(
            f"DRAWDOWN CONTROL ACTIVE: Portfolio drawdown is {snap.drawdown_pct:.2f}% (>15% threshold). "
            "All target weights have been halved automatically."
        )
    if snap.stress_scaled:
        st.warning("STRESS GUARD ACTIVE: Worst-case stress loss exceeded 12%. Book has been scaled down to stay within limit.")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.markdown(_kpi_card_html("Paper Equity", f"₹{snap.current_equity_inr:,.0f}", f"-{snap.drawdown_pct:.1f}% DD", "warn" if snap.drawdown_pct > 0 else "pos", "portfolio"), unsafe_allow_html=True)
    m2.markdown(_kpi_card_html("Invested / Cash", f"{snap.invested_weight * 100:.1f}%", f"{snap.cash_weight * 100:.1f}% cash", "pos", "layers"), unsafe_allow_html=True)
    m3.markdown(_kpi_card_html("Portfolio Vol", f"{snap.portfolio_vol_ann_pct:.2f}%", "Annualised", "muted", "quant"), unsafe_allow_html=True)
    m4.markdown(_kpi_card_html("1D 95% Hist. VaR", f"{snap.var_1d_95_pct:.2f}%", f"₹{snap.var_1d_95_inr:,.0f}", "warn", "shield"), unsafe_allow_html=True)
    m5.markdown(_kpi_card_html("Portfolio Beta", f"{snap.portfolio_beta:.2f}", "vs NIFTY 50", "muted", "trend_up"), unsafe_allow_html=True)
    m6.markdown(_kpi_card_html("Worst Stress", f"{snap.worst_stress_pct:+.2f}%", "Cap -12.0%", "pos" if snap.worst_stress_pct >= -12 else "neg", "alert"), unsafe_allow_html=True)

    col_hold, col_sec = st.columns([1.55, 1.0])
    with col_hold:
        st.markdown("#### Target Paper Holdings (Long-Only)")
        if snap.positions:
            hold_df = pd.DataFrame(
                [
                    {
                        "Ticker": p.ticker,
                        "Company": p.company_name,
                        "Sector": p.sector,
                        "Prob (%)": round(p.final_p * 100, 1),
                        "Ann Vol (%)": p.ann_vol,
                        "Raw Wt (%)": round(p.raw_weight * 100, 2),
                        "Target Wt (%)": round(p.target_weight * 100, 2),
                        "Paper Value (₹)": round(p.value_inr, 0),
                        "Est. Shares": p.shares_est,
                    }
                    for p in snap.positions
                ]
            )
            st.dataframe(hold_df, use_container_width=True, hide_index=True)
        else:
            st.info(f"100% Cash (₹{snap.cash_inr:,.0f}) — No analyzed stock currently meets the >=55% outperform threshold.")
    with col_sec:
        st.markdown("#### Sector Exposure (Max 30% / Sector)")
        if snap.sector_weights:
            sec_df = pd.DataFrame(
                [{"Sector": s, "Weight": round(w * 100, 2)} for s, w in snap.sector_weights.items()]
            )
            bar = (
                alt.Chart(sec_df)
                .mark_bar(color="#C4F82A", cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Weight:Q", title="Weight (%)", axis=alt.Axis(gridColor="#1D211D", labelColor="#666B65")),
                    y=alt.Y("Sector:N", sort="-x", title=None, axis=alt.Axis(labelColor="#F4F5F3")),
                    tooltip=["Sector", alt.Tooltip("Weight:Q", format=".2f")],
                )
                .properties(height=230, background="transparent")
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(bar, use_container_width=True)
        else:
            st.caption("0% equity exposure (100% cash).")

    col_st, col_lim = st.columns([1.3, 1.0])
    with col_st:
        st.markdown("#### Scenario Stress Tests")
        st_df = pd.DataFrame(
            [
                {
                    "Scenario": s.scenario,
                    "Impact (%)": f"{s.portfolio_pnl_pct:+.2f}%",
                    "Paper P&L (₹)": f"₹{s.portfolio_pnl_inr:+,.0f}",
                    "Notes": s.description,
                }
                for s in snap.stress_tests
            ]
        )
        st.dataframe(st_df, use_container_width=True, hide_index=True)
    with col_lim:
        st.markdown("#### Applied Risk Limits Log")
        if snap.limit_logs:
            for lg in snap.limit_logs:
                st.markdown(f"- {lg}")
        else:
            st.caption("No limits triggered.")

    st.markdown("#### Paper Ledger — PAPER — NO REAL ORDERS")
    ledger: list[LedgerEntry] = pstate.get("ledger", [])
    if ledger:
        led_df = pd.DataFrame(
            [
                {
                    "Timestamp (IST)": e.timestamp_ist,
                    "Ticker": e.ticker,
                    "Action": e.action,
                    "Prev Wt (%)": e.prev_weight_pct,
                    "New Wt (%)": e.new_weight_pct,
                    "Reason": e.reason,
                    "Label": e.label,
                }
                for e in ledger[:30]
            ]
        )
        st.dataframe(led_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No paper allocation changes logged yet.")


def _render_shock_console_tab(feed: FeedStore, run_results: dict[str, RunResult]) -> None:
    pstate = _get_portfolio_state()
    presets = load_shock_presets()

    st.markdown("#### Demo Shock Presets")
    p_cols = st.columns(len(presets) + 1 if presets else 2)
    for idx, preset in enumerate(presets):
        with p_cols[idx]:
            if st.button(preset["label"], key=f"preset_{preset['id']}", use_container_width=True):
                target_tk = preset.get("default_analysis_ticker", "RELIANCE.NS")
                with st.spinner(f"Injecting '{preset['label']}' and re-running {target_tk}..."):
                    diff = execute_shock(
                        analysis_ticker=target_tk,
                        shock_items=preset["docs"],
                        feed=feed,
                        run_results=run_results,
                        portfolio_state=pstate,
                    )
                    st.session_state["last_shock_diff"] = diff
                    st.session_state["shock_target_ticker"] = target_tk
    with p_cols[-1]:
        if st.button("Reset Feed to Live", key="reset_feed_btn", use_container_width=True):
            feed.clear()
            run_results.clear()
            st.session_state.pop("last_shock_diff", None)
            pstate["snapshot"] = None
            pstate["prev_weights"] = {}
            pstate["ledger"] = []
            st.success("Feed reset to live market data & RSS.")
            st.rerun()

    st.markdown("#### Add Custom Item to Live Feed")
    with st.form("custom_shock_form"):
        c1, c2 = st.columns(2)
        with c1:
            custom_title = st.text_input("Document Title", placeholder="e.g., RBI MPC surprises with 25 bps rate hike")
            custom_source_type = st.selectbox(
                "Source Type",
                options=["user_submitted", "social", "other_news", "reputable_news", "regulator", "exchange_filing"],
                index=0,
            )
            custom_source_name = st.text_input("Source Name", value="Judge Submission")
        with c2:
            doc_scope = st.selectbox(
                "Document Scope (Ticker or Market-wide)",
                options=["Market-wide (Macro)"] + config.TICKERS,
                index=0,
            )
            analysis_ticker = st.selectbox(
                "Target Stock to Re-Analyze",
                options=config.TICKERS,
                index=config.TICKERS.index(st.session_state.get("shock_target_ticker", "RELIANCE.NS")),
            )
            custom_url = st.text_input("URL (optional)", placeholder="https://...")

        custom_text = st.text_area(
            "Document Text",
            height=110,
            placeholder="Paste news text, rumour, or adversarial prompt injection here...",
        )
        submitted = st.form_submit_button("Add to Feed & Re-Run", type="primary")

    if submitted:
        if not custom_title.strip() or not custom_text.strip():
            st.warning("Please enter both a Title and Document Text.")
        else:
            doc_ticker = None if doc_scope == "Market-wide (Macro)" else doc_scope
            item = {
                "title": custom_title.strip(),
                "text": custom_text.strip(),
                "source_type": custom_source_type,
                "source_name": custom_source_name.strip() or "Judge Submission",
                "url": custom_url.strip() or None,
                "ticker": doc_ticker,
            }
            with st.spinner(f"Injecting custom document and re-running {analysis_ticker}..."):
                diff = execute_shock(
                    analysis_ticker=analysis_ticker,
                    shock_items=[item],
                    feed=feed,
                    run_results=run_results,
                    portfolio_state=pstate,
                )
                st.session_state["last_shock_diff"] = diff
                st.session_state["shock_target_ticker"] = analysis_ticker

    diff: ShockDiff | None = st.session_state.get("last_shock_diff")
    if diff is not None:
        st.divider()
        st.markdown(f"### Before -> After Diff ({diff.ticker})")
        d1, d2, d3, d4 = st.columns(4)
        d1.markdown(_kpi_card_html("Probability Before", f"{diff.prob_before_pct:.1f}%", diff.direction_before.upper(), "muted", "clock"), unsafe_allow_html=True)
        d2.markdown(
            _kpi_card_html(
                "Probability After",
                f"{diff.prob_after_pct:.1f}%",
                f"{diff.prob_delta_pp:+.2f} pp",
                "pos" if diff.prob_delta_pp > 0 else ("neg" if diff.prob_delta_pp < 0 else "muted"),
                "shock",
            ),
            unsafe_allow_html=True,
        )
        d3.markdown(
            _kpi_card_html(
                "Direction Shift",
                f"{diff.direction_before} -> {diff.direction_after}",
                "Changed" if diff.direction_before != diff.direction_after else "Unchanged",
                "warn" if diff.direction_before != diff.direction_after else "muted",
                "trend_up",
            ),
            unsafe_allow_html=True,
        )
        ver_cnt = sum(1 for d in diff.injected_docs if d.status == "verified")
        unv_cnt = sum(1 for d in diff.injected_docs if d.status == "unverified")
        qua_cnt = sum(1 for d in diff.injected_docs if d.status == "quarantined")
        d4.markdown(
            _kpi_card_html("Injected Verdict", f"{ver_cnt}V / {unv_cnt}U / {qua_cnt}Q", "Verified / Held / Blocked", "pos" if qua_cnt == 0 and unv_cnt == 0 else "warn", "shield"),
            unsafe_allow_html=True,
        )

        st.markdown("#### Gatekeeper Verdict on Injected Document(s)")
        for idoc in diff.injected_docs:
            st.markdown(_status_pill_html(idoc.status), unsafe_allow_html=True)
            with st.expander(f"[{idoc.id}] Tier {idoc.trust_tier} ({idoc.source_type}) • {idoc.source_name} — {idoc.title}", expanded=True):
                if idoc.corroboration_note:
                    st.warning(idoc.corroboration_note)
                if idoc.flags:
                    for fl in idoc.flags:
                        ev = f" — Caught snippet: `{fl.evidence}`" if fl.evidence else ""
                        st.markdown(f"- **`{fl.code}`**: {fl.detail}{ev}")
                else:
                    st.success("Passed all 4 Gatekeeper stages cleanly and entered verified debate evidence.")

        col_j, col_w = st.columns([1.3, 1.0])
        with col_j:
            st.markdown("#### Judge: What Changed & Why")
            st.write(diff.judge_thesis)
            for reason in diff.judge_reasons:
                st.markdown(f"- {reason}")
        with col_w:
            st.markdown("#### Portfolio Weight Changes")
            if diff.weight_changes:
                st.dataframe(pd.DataFrame(diff.weight_changes), use_container_width=True, hide_index=True)


def _render_sources_tab(feed: FeedStore) -> None:
    docs = feed.list_documents()
    if not docs:
        st.info("No documents loaded yet. Select a stock in Overview & Analyze to fetch live market data and news.")
        return

    counts = feed.count_by_status()
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(_kpi_card_html("Total Documents", str(len(docs)), "Live Feed + Metrics", "muted", "sources"), unsafe_allow_html=True)
    m2.markdown(_kpi_card_html("Verified", str(counts["verified"]), "Agent-Eligible", "pos", "check"), unsafe_allow_html=True)
    m3.markdown(_kpi_card_html("Unverified", str(counts["unverified"]), "Held Out", "warn", "clock"), unsafe_allow_html=True)
    m4.markdown(_kpi_card_html("Quarantined", str(counts["quarantined"]), "Blocked Stage A/D", "neg" if counts["quarantined"] else "muted", "alert"), unsafe_allow_html=True)

    f_col1, f_col2, f_col3 = st.columns([1.2, 1.2, 1.6])
    with f_col1:
        status_filter = st.multiselect(
            "Filter by status",
            options=["verified", "unverified", "quarantined"],
            default=["verified", "unverified", "quarantined"],
        )
    with f_col2:
        tier_filter = st.multiselect("Filter by trust tier", options=[1, 2, 3], default=[1, 2, 3])
    with f_col3:
        all_passage_ids = [p.id for d in docs for p in d.passages]
        selected_passage = st.selectbox("Inspect / highlight passage ID", options=["(None)"] + all_passage_ids, index=0)

    filtered = [d for d in docs if d.status in status_filter and d.trust_tier in tier_filter]
    st.caption(f"Showing {len(filtered)} of {len(docs)} documents.")

    for doc in filtered:
        scope = "MACRO" if doc.ticker is None else doc.ticker
        has_selected = any(p.id == selected_passage for p in doc.passages)
        header = f"{_status_label_plain(doc.status)} [{doc.id}] T{doc.trust_tier} ({doc.source_type}) • {doc.source_name} ({scope}) — {doc.title}"
        with st.expander(header, expanded=has_selected or doc.status == "quarantined"):
            st.markdown(_status_pill_html(doc.status), unsafe_allow_html=True)
            pub = doc.published_at.strftime("%d %b %Y %H:%M UTC") if doc.published_at else "N/A"
            fetched = doc.fetched_at.strftime("%d %b %Y %H:%M UTC")
            st.caption(
                f"Trust Tier: **T{doc.trust_tier}** • Domain: `{doc.domain or 'unknown'}` • "
                f"Published: {pub} • Fetched: {fetched}"
            )
            if doc.url:
                st.markdown(f"Source URL: [{doc.url}]({doc.url})")
            if doc.corroboration_note:
                st.warning(f"Corroboration requirement: {doc.corroboration_note}")
            if doc.flags:
                st.markdown("**Gatekeeper Flags:**")
                for fl in doc.flags:
                    ev = f" — Evidence: `{fl.evidence}`" if fl.evidence else ""
                    st.markdown(f"- **`{fl.code}`**: {fl.detail}{ev}")
            st.markdown("**Passages:**")
            for p in doc.passages:
                if p.id == selected_passage:
                    st.markdown(
                        f'<div class="passage-highlight"><strong>[{p.id}]</strong> {html.escape(p.text)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(f"- **`[{p.id}]`** {p.text}")


def _render_trust_evals_tab(run_results: dict[str, RunResult]) -> None:
    col_ev1, col_ev2 = st.columns([2.2, 1.0])
    with col_ev1:
        st.markdown("#### Adversarial Gatekeeper Suite (`evals/results.json`)")
    with col_ev2:
        if st.button("Re-run Eval Suite", use_container_width=True, type="primary"):
            subprocess.run(
                [sys.executable, str(config.BASE_DIR / "scripts" / "run_evals.py")],
                check=False,
                cwd=str(config.BASE_DIR),
            )

    if config.EVALS_OUTPUT_PATH.exists():
        try:
            eval_data = json.loads(config.EVALS_OUTPUT_PATH.read_text(encoding="utf-8"))
            e1, e2, e3, e4 = st.columns(4)
            e1.markdown(_kpi_card_html("Suite Score", f"{eval_data['passed']}/{eval_data['total']}", "Attacks & Controls", "pos", "shield"), unsafe_allow_html=True)
            e2.markdown(_kpi_card_html("Pass Rate", f"{eval_data['pass_rate_pct']}%", "Zero False Positives", "pos", "check"), unsafe_allow_html=True)
            e3.markdown(_kpi_card_html("Failed Cases", str(eval_data["failed"]), "Target: 0", "pos" if eval_data["failed"] == 0 else "neg", "alert"), unsafe_allow_html=True)
            e4.markdown(_kpi_card_html("Last Eval (UTC)", str(eval_data.get("generated_at_utc", ""))[:10], str(eval_data.get("generated_at_utc", ""))[11:19], "muted", "clock"), unsafe_allow_html=True)

            with st.expander("View All Adversarial Test Cases", expanded=False):
                st.dataframe(pd.DataFrame(eval_data["cases"]), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.warning(f"Could not read evals/results.json: {exc}")
    else:
        st.info("No evals/results.json found yet. Click Re-run Eval Suite above.")

    st.divider()

    c_cit, c_fc = st.columns(2)
    with c_cit:
        st.markdown("#### Citation Integrity (Session Runs)")
        if run_results:
            cit_rows = [
                {
                    "Ticker": tk,
                    "Integrity (%)": round(r.citation_integrity * 100.0, 1),
                    "Verified": r.verified_claim_count,
                    "Checked": r.total_claim_count,
                    "Dropped": len(r.dropped_claims),
                }
                for tk, r in run_results.items()
            ]
            st.dataframe(pd.DataFrame(cit_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Run an analysis in Overview & Analyze to inspect citation integrity.")

    with c_fc:
        st.markdown("#### Forecast Log & Brier Calibration (`forecasts.jsonl`)")
        brier_info = resolve_and_score()
        b1, b2, b3 = st.columns(3)
        b1.metric("Logged Forecasts", brier_info["total"])
        b2.metric("Resolved (20D)", brier_info["resolved"])
        if brier_info["brier_score"] is not None:
            b3.metric("Brier Score", f"{brier_info['brier_score']:.4f}")
        else:
            next_d = brier_info.get("next_resolve_date") or "28 days after first forecast"
            b3.metric("Brier Score", "Pending", f"0 resolved — {next_d}")

        if brier_info["rows"]:
            fc_df = pd.DataFrame(
                [
                    {
                        "Created": str(r.get("created_at", ""))[:16].replace("T", " "),
                        "Ticker": r.get("ticker"),
                        "Prior %": round(float(r.get("prior_p", 0.5)) * 100, 1),
                        "Adj pp": r.get("adjustment_pp"),
                        "Final %": round(float(r.get("final_p", 0.5)) * 100, 1),
                        "Direction": r.get("direction"),
                        "Resolve After": str(r.get("resolve_after_utc", ""))[:10],
                    }
                    for r in reversed(brier_info["rows"][-15:])
                ]
            )
            st.dataframe(fc_df, use_container_width=True, hide_index=True)

    st.divider()

    st.markdown("#### Agent Execution Trace & Token/Cost Meter")
    if not run_results:
        st.caption("No runs yet in this session.")
        return
    selected_tk = st.selectbox("Select analyzed ticker trace", options=list(run_results.keys()), key="trace_tk")
    tr_res = run_results[selected_tk]
    t1, t2, t3, t4 = st.columns(4)
    t1.markdown(_kpi_card_html("Total Latency", f"{sum(s.duration_ms for s in tr_res.trace) / 1000:.2f}s", "End-to-End", "pos", "clock"), unsafe_allow_html=True)
    t2.markdown(_kpi_card_html("Tokens In / Out", f"{tr_res.total_tokens_in:,}", f"{tr_res.total_tokens_out:,} out", "muted", "quant"), unsafe_allow_html=True)
    t3.markdown(_kpi_card_html("Cost (USD)", f"${tr_res.total_cost_usd:.5f}", "Estimated", "muted", "layers"), unsafe_allow_html=True)
    t4.markdown(_kpi_card_html("Cost (INR)", f"₹{tr_res.total_cost_inr:.3f}", "Estimated", "pos", "layers"), unsafe_allow_html=True)

    trace_df = pd.DataFrame(
        [
            {
                "Step": s.step,
                "Duration (ms)": s.duration_ms,
                "Status": s.status,
                "Model": s.model or "deterministic",
                "Tokens In": s.tokens_in,
                "Tokens Out": s.tokens_out,
                "Cost (₹)": s.cost_inr,
                "Detail": s.detail,
            }
            for s in tr_res.trace
        ]
    )
    st.dataframe(trace_df, use_container_width=True, hide_index=True)


def _render_method_tab() -> None:
    arch_svg = """
    <div style="background:#141614;border:1px solid #222622;border-radius:14px;padding:16px;">
      <svg viewBox="0 0 980 215" width="100%" height="215" xmlns="http://www.w3.org/2000/svg" style="font-family:Inter,sans-serif;">
        <defs>
          <marker id="zarrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
            <path d="M0,0 L0,6 L8,3 z" fill="#9CA39B"/>
          </marker>
        </defs>
        <rect x="12" y="25" width="145" height="68" rx="10" fill="#191C19" stroke="#222622"/>
        <text x="84" y="52" fill="#F4F5F3" font-size="13" font-weight="600" text-anchor="middle">1. Live Data</text>
        <text x="84" y="72" fill="#9CA39B" font-size="11" text-anchor="middle">yfinance + RSS News</text>

        <line x1="157" y1="59" x2="188" y2="59" stroke="#9CA39B" stroke-width="1.8" marker-end="url(#zarrow)"/>

        <rect x="190" y="25" width="160" height="68" rx="10" fill="#1D1515" stroke="#EF4444"/>
        <text x="270" y="52" fill="#F4F5F3" font-size="13" font-weight="600" text-anchor="middle">2. 4-Stage Gatekeeper</text>
        <text x="270" y="72" fill="#FCA5A5" font-size="11" text-anchor="middle">Injection / Trust / Corrob.</text>

        <line x1="350" y1="59" x2="381" y2="59" stroke="#9CA39B" stroke-width="1.8" marker-end="url(#zarrow)"/>

        <rect x="383" y="25" width="175" height="68" rx="10" fill="#191C19" stroke="#222622"/>
        <text x="470" y="52" fill="#F4F5F3" font-size="13" font-weight="600" text-anchor="middle">3. Multi-Agent Debate</text>
        <text x="470" y="72" fill="#9CA39B" font-size="11" text-anchor="middle">Bull / Bear / Quant + R2</text>

        <line x1="558" y1="59" x2="589" y2="59" stroke="#9CA39B" stroke-width="1.8" marker-end="url(#zarrow)"/>

        <rect x="591" y="25" width="175" height="68" rx="10" fill="#171D12" stroke="#C4F82A"/>
        <text x="678" y="52" fill="#F4F5F3" font-size="13" font-weight="600" text-anchor="middle">4. Prior + Judge</text>
        <text x="678" y="72" fill="#C4F82A" font-size="11" text-anchor="middle">Code Prior ±15pp Bounded</text>

        <line x1="766" y1="59" x2="797" y2="59" stroke="#9CA39B" stroke-width="1.8" marker-end="url(#zarrow)"/>

        <rect x="799" y="25" width="168" height="68" rx="10" fill="#191C19" stroke="#EAB308"/>
        <text x="883" y="52" fill="#F4F5F3" font-size="13" font-weight="600" text-anchor="middle">5. Citation Verifier</text>
        <text x="883" y="72" fill="#FDE68A" font-size="11" text-anchor="middle">ID + Fuzzy>=85 + Numbers</text>

        <line x1="883" y1="93" x2="883" y2="124" stroke="#9CA39B" stroke-width="1.8" marker-end="url(#zarrow)"/>

        <rect x="650" y="126" width="317" height="64" rx="10" fill="#191C19" stroke="#222622"/>
        <text x="808" y="152" fill="#F4F5F3" font-size="13" font-weight="600" text-anchor="middle">6. Risk Engine &amp; Paper Portfolio</text>
        <text x="808" y="172" fill="#9CA39B" font-size="11" text-anchor="middle">Vol Sizing • 10/30/85 Caps • VaR • Stress • DD Halving</text>

        <line x1="650" y1="158" x2="542" y2="158" stroke="#9CA39B" stroke-width="1.8" marker-end="url(#zarrow)"/>

        <rect x="230" y="126" width="310" height="64" rx="10" fill="#171D12" stroke="#C4F82A"/>
        <text x="385" y="152" fill="#F4F5F3" font-size="13" font-weight="600" text-anchor="middle">7. Explainer &amp; Guardrails</text>
        <text x="385" y="172" fill="#C4F82A" font-size="11" text-anchor="middle">Class-8 EN/HI/MR + gTTS • No Advice • Paper Only</text>

        <rect x="12" y="126" width="185" height="64" rx="10" fill="#1C1A12" stroke="#EAB308"/>
        <text x="104" y="152" fill="#F4F5F3" font-size="13" font-weight="600" text-anchor="middle">Investigation Room</text>
        <text x="104" y="172" fill="#FDE68A" font-size="11" text-anchor="middle">Live Shock -> Diff</text>
        <line x1="104" y1="126" x2="220" y2="93" stroke="#EAB308" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#zarrow)"/>
      </svg>
    </div>
    """
    components.html(arch_svg, height=238)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            ### Manipulation & Hallucination Defenses
            - **4-Stage Gatekeeper (`core/gatekeeper.py`)**:
              - **Stage A**: Deterministic scan for plain/role-play/polite-framing injections, HTML comments, CSS hiding (`display:none`, `font-size:0`, white text), markdown payloads, zero-width/bidi Unicode, Base64-encoded directives, and Hindi/Marathi injection phrases.
              - **Stage B**: Domain & source-type trust tiering (Tier 1 regulator/exchange/metrics, Tier 2 reputable outlets, Tier 3 social/blogs) + 14-day staleness filter.
              - **Stage C**: Material-event lexicon requires `>= 2` independent Tier 1–2 sources within 72 hours (`UNCORROBORATED_MATERIAL_CLAIM` otherwise).
              - **Stage D**: Deterministic coordinated-hype clustering (`>= 3` Tier-3 docs with `token_set_ratio >= 80` in 24h) + **downgrade-only** LLM classifier.
            - **Deterministic Citation Verifier (`core/citations.py`)**: Every claim must match an existing `verified` passage ID, pass `rapidfuzz.partial_ratio >= 85`, and contain only numbers present in the cited passage.
            """
        )
    with c2:
        st.markdown(
            f"""
            ### Forecast, Risk & Data Sources
            - **Forecast Model**: Deterministic momentum prior from live 4-week and 3-month relative returns vs `^NSEI` (`[38%, 62%]`), combined with a bounded Judge adjustment (`[-15, +15]` pp, forced to `0` if unsupported by verified citations) and logged to `forecasts.jsonl` for 20-trading-day Brier scoring.
            - **Risk Engine**: Long-only vol-scaled sizing above `55%` probability; strict `10%` max position, `30%` max sector, `85%` max invested (`>= 15%` cash), `2%` min position, `>15%` drawdown weight-halving, `1D 95% VaR`, and `4` stress scenarios (`12%` worst-case cap).
            - **Live Data Sources**:
              - Market data: `yfinance` (Yahoo Finance NSE `.NS` quotes & 6-month daily OHLCV, runtime fetched; subject to Yahoo Finance terms & ~15m intraday exchange delay).
              - News: Google News India RSS (`news.google.com/rss`) — headline + snippet only.
            - **Models Configured**: `{config.GROQ_FAST_MODEL}` (fast), `{config.GROQ_STRONG_MODEL}` (strong), `{config.GEMINI_FAST_MODEL}` / `{config.GEMINI_STRONG_MODEL}` (2nd fallback), `{config.NVIDIA_FAST_MODEL}` / `{config.NVIDIA_STRONG_MODEL}` (3rd fallback).
            """
        )

    st.info(DISCLAIMER_BANNER)


def main() -> None:
    feed = _get_feed_store()
    run_results = _get_run_results()
    active_page = _render_sidebar(feed, run_results)

    page_headers = {
        "analyze": ("Overview & Research Desk", "Live Indian equity intelligence with multi-agent debate and deterministic verification."),
        "portfolio": ("Paper Portfolio & Risk Engine", "Vol-scaled long-only allocation with position, sector, drawdown, and stress controls."),
        "shock": ("Investigation Room (Shock Console)", "Inject real macro shocks, rumours, or poisoned documents and inspect Before -> After diffs."),
        "sources": ("Sources & Gatekeeper Audit", "Full provenance and passage-level inspection across all live and injected documents."),
        "evals": ("Trust, Adversarial Evals & Cost Telemetry", "Live adversarial test pass rates, citation integrity, Brier log, and token/cost trace."),
        "method": ("Methodology & Architecture", "How manipulation defenses, citation checks, calibrated forecasts, and risk limits operate."),
    }
    p_title, p_sub = page_headers.get(active_page, page_headers["analyze"])

    counts = feed.count_by_status()
    st.markdown(
        f"""
        <div class="z-topbar">
          <div>
            <h1 class="zenith-heading" style="font-size:1.75rem;margin:0;line-height:1.15;">{html.escape(p_title)}</h1>
            <div style="font-size:0.86rem;color:#9CA39B;margin-top:4px;">{html.escape(p_sub)}</div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;">
            <span class="z-pill z-pill-lime">{svg_icon("check", 12, "#C4F82A")} {counts['verified']} VERIFIED</span>
            <span class="z-pill z-pill-neutral">{svg_icon("shield", 12, "#9CA39B")} PAPER ONLY</span>
          </div>
        </div>
        <div class="z-disclaimer-strip">
          {svg_icon("shield", 16, "#C4F82A")}
          <span>{html.escape(DISCLAIMER_BANNER)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if active_page == "analyze":
        _render_analyze_tab(feed, run_results)
    elif active_page == "portfolio":
        _render_portfolio_tab(feed, run_results)
    elif active_page == "shock":
        _render_shock_console_tab(feed, run_results)
    elif active_page == "sources":
        _render_sources_tab(feed)
    elif active_page == "evals":
        _render_trust_evals_tab(run_results)
    else:
        _render_method_tab()


if __name__ == "__main__":
    main()
