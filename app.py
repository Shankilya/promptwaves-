"""Signal Desk — Autonomous Multi-Agent AI Research Desk (Zenith AI Carbon/Chartreuse UI)."""

from __future__ import annotations

import html
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from agents.explainer import synthesize_tts_audio, translate_explanation
from config import (
    BENCHMARK_NAME,
    DISCLAIMER_BANNER,
    EVALS_RESULTS_PATH,
    GEMINI_FAST_MODEL,
    GEMINI_STRONG_MODEL,
    GROQ_FAST_MODEL,
    GROQ_STRONG_MODEL,
    INITIAL_PAPER_CAPITAL_INR,
    IST,
    SHORT_NAMES,
    UNIVERSE,
)
from core.feed import FeedStore, get_feed_store
from core.forecast import load_forecast_log, resolve_and_score
from core.gatekeeper import run_gatekeeper
from core.guardrails import reframe_advice_query
from core.pipeline import run_analysis
from core.risk import build_portfolio
from core.shock import ShockDiff, execute_shock, load_shock_presets
from data.market import build_metric_document, compute_metrics, get_live_quote
from data.news import fetch_company_news, fetch_macro_news
from llm.client import has_any_llm_key
from models import Claim, Document, PortfolioState, RunResult
from ui.charts import (
    build_daily_returns_bar_chart,
    build_relative_performance_chart,
    build_sector_exposure_chart,
)
from ui.theme import inject_zenith_theme, render_probability_arc_svg, svg_icon

load_dotenv()

st.set_page_config(
    page_title="Signal Desk — AI Equity Investigation Platform",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_zenith_theme()

NAV_ITEMS = [
    "Overview & Investigation",
    "Paper Portfolio",
    "Shock Console",
    "Sources & Gatekeeper",
    "Trust & Evals",
    "Methodology",
]


def _clean_preset_label(raw_label: str) -> str:
    """Strip leading emoji glyphs from preset labels so UI stays pure SVG + typography."""
    return raw_label.encode("ascii", "ignore").decode("ascii").strip() or raw_label


def render_banner() -> None:
    shield = svg_icon("shield", 16, "#B4CC39")
    st.markdown(
        f'<div class="disclaimer-bar">{shield}<span>{html.escape(DISCLAIMER_BANNER)}</span></div>',
        unsafe_allow_html=True,
    )


def _status_badge(status: str) -> str:
    if status == "verified":
        ico = svg_icon("check_circle", 12, "#D2EC43")
        return f'<span class="status-pill pill-verified">{ico} Verified</span>'
    if status == "unverified":
        ico = svg_icon("clock", 12, "#FACC15")
        return f'<span class="status-pill pill-unverified">{ico} Unverified</span>'
    ico = svg_icon("alert_octagon", 12, "#F87171")
    return f'<span class="status-pill pill-quarantined">{ico} Quarantined</span>'


def _tier_badge(tier: int) -> str:
    if tier == 1:
        return '<span class="status-pill pill-t1">Tier 1 · Official</span>'
    if tier == 2:
        return '<span class="status-pill pill-t2">Tier 2 · Reputable</span>'
    return '<span class="status-pill pill-t3">Tier 3 · Unverified</span>'


@st.dialog("Research Engine & Model Tiers")
def _show_engine_dialog() -> None:
    keys_ok = has_any_llm_key()
    status_txt = "Active (Dual-Provider Live)" if keys_ok else "Deterministic Fallback Only"
    st.markdown(f"**Engine Status:** `{status_txt}`")
    st.markdown(
        f"- **Fast Tier (Classifier / Extractor / Translation):** `{GROQ_FAST_MODEL}` → fallback `{GEMINI_FAST_MODEL}`\n"
        f"- **Strong Tier (Debate & Judge):** `{GROQ_STRONG_MODEL}` → fallback `{GEMINI_STRONG_MODEL}`\n"
        "- **Caching:** SHA-256 prompt + evidence disk cache (`0` tokens on identical re-runs)\n"
        "- **Safety:** Zero real brokerage keys; deterministic citation & risk checks govern all outputs."
    )


@st.dialog("Researcher Profile & Guardrails")
def _show_profile_dialog() -> None:
    st.markdown("**Workspace:** `Signal Desk · Retail Research Mode`")
    st.markdown("**Paper Capital:** `₹10,00,000` (Long-only, Zero leverage)")
    st.markdown(
        "- **Allowed Outputs:** Calibrated 4-week outperformance probabilities vs `NIFTY 50`, passage-cited arguments, and paper portfolio stress tests.\n"
        "- **Blocked Outputs:** Buy/sell instructions, price targets, guaranteed-return language."
    )


@st.dialog("Citation Evidence Inspector")
def _show_citation_modal(passage_id: str, feed: FeedStore) -> None:
    found = feed.get_passage(passage_id)
    if not found:
        st.warning(f"Passage `{passage_id}` not found in active feed.")
        return
    doc, passage = found
    fetch_str = doc.fetched_at.strftime("%d %b %Y %H:%M IST")
    st.markdown(f"#### Passage `[{passage.id}]`")
    st.markdown(
        f'<div class="passage-highlight">{html.escape(passage.text)}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Source: **{doc.source_name}** (`{doc.source_type}`, Tier {doc.trust_tier}) · "
        f"Status: `{doc.status}` · Fetched: `{fetch_str}`"
    )
    if doc.url:
        st.markdown(f"[Open Original Source]({doc.url})")


def _load_ticker_feed(selected: str, force: bool = False) -> None:
    if force or st.session_state.get("last_loaded_ticker") != selected:
        with st.spinner(f"Fetching live quote, 6-month history, news, and running Gatekeeper for {selected}..."):
            feed = get_feed_store()
            with ThreadPoolExecutor(max_workers=4) as pool:
                f_quote = pool.submit(get_live_quote, selected)
                f_metrics = pool.submit(compute_metrics, selected)
                f_cnews = pool.submit(fetch_company_news, selected)
                f_mnews = pool.submit(fetch_macro_news)

                quote = f_quote.result()
                metrics = f_metrics.result()
                cnews = f_cnews.result()
                mnews = f_mnews.result()

            feed.clear_ticker(selected, include_macro=True)
            metric_doc = build_metric_document(metrics, feed)
            for item in cnews:
                feed.add_document(
                    title=item["title"],
                    text=item["text"],
                    source_name=item["source_name"],
                    source_type=item["source_type"],
                    ticker=selected,
                    url=item["url"],
                    published_at=item["published_at"],
                    trust_tier=item["trust_tier"],
                    status="unverified",
                )
            for item in mnews:
                feed.add_document(
                    title=item["title"],
                    text=item["text"],
                    source_name=item["source_name"],
                    source_type=item["source_type"],
                    ticker=None,
                    url=item["url"],
                    published_at=item["published_at"],
                    trust_tier=item["trust_tier"],
                    status="unverified",
                )

            docs = feed.list_documents(ticker=selected, include_macro=True)
            _, gk_telemetry = run_gatekeeper(docs, use_llm=True)

            st.session_state["last_loaded_ticker"] = selected
            st.session_state["last_quote"] = quote
            st.session_state["last_metrics"] = metrics
            st.session_state["last_metric_doc_id"] = metric_doc.id
            st.session_state["last_gk_telemetry"] = gk_telemetry


def _record_citation_history(res: RunResult) -> None:
    if "citation_history" not in st.session_state:
        st.session_state["citation_history"] = []
    st.session_state["citation_history"].append(
        {
            "Time (IST)": datetime.now(IST).strftime("%H:%M:%S"),
            "Ticker": res.ticker,
            "Verified": res.verified_claim_count,
            "Total": res.total_claim_count,
            "Integrity %": round(res.citation_integrity * 100.0, 1),
            "Dropped": len(res.dropped_claims),
        }
    )


def _rebuild_portfolio_from_session(reason_prefix: str = "Model rebalance") -> PortfolioState | None:
    run_results: dict[str, RunResult] = st.session_state.get("run_results", {})
    forecasts = {
        t: r.forecast for t, r in run_results.items() if r.forecast is not None
    }
    metrics_map = {t: r.metrics for t, r in run_results.items()}
    if not forecasts:
        return None

    prev_weights: dict[str, float] = st.session_state.get("prev_weights", {})
    dd_pct = float(st.session_state.get("sim_drawdown_pct", 0.0)) / 100.0
    port = build_portfolio(
        forecasts,
        metrics_map,
        capital_inr=INITIAL_PAPER_CAPITAL_INR,
        drawdown_from_peak=dd_pct,
        prev_weights=prev_weights,
        reason_prefix=reason_prefix,
    )
    st.session_state["portfolio_state"] = port
    st.session_state["prev_weights"] = {p.ticker: p.weight for p in port.positions}
    if "paper_ledger" not in st.session_state:
        st.session_state["paper_ledger"] = []
    if port.ledger:
        st.session_state["paper_ledger"].extend(port.ledger)
    return port


def _render_claim_with_chip(claim: Claim, key_prefix: str, feed: FeedStore) -> None:
    col_txt, col_chip = st.columns([4.8, 1.2])
    with col_txt:
        st.markdown(f"<span style='font-size:0.9rem; color:#E4E6E1;'>• {html.escape(claim.text)}</span>", unsafe_allow_html=True)
    with col_chip:
        if st.button(f"[{claim.passage_id}]", key=f"{key_prefix}_{claim.passage_id}"):
            st.session_state["inspected_passage_id"] = claim.passage_id
            _show_citation_modal(claim.passage_id, feed)


def _render_run_result(result: RunResult, feed: FeedStore) -> None:
    if not result.llm_available and result.llm_notice:
        st.warning(result.llm_notice)

    fc = result.forecast
    if fc is not None:
        pct = round(fc.final_p * 100, 1)
        prior_pct = round(fc.prior_p * 100, 1)
        dir_cls = (
            "dir-outperform"
            if fc.direction == "outperform"
            else ("dir-underperform" if fc.direction == "underperform" else "dir-neutral")
        )

        st.markdown(
            f'<div class="zenith-hero-card">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">'
            f'<span style="font-family:Sora,sans-serif; font-size:1.05rem; font-weight:600; color:#F4F5F3;">'
            f'{svg_icon("sparkles", 17, "#D2EC43")} &nbsp;4-Week Calibrated Forecast vs {BENCHMARK_NAME}</span>'
            f'<span class="{dir_cls}" style="font-size:0.9rem;">{fc.direction.upper()}</span>'
            f'</div>'
            f'<div style="font-size:0.82rem; color:#9A9C97;">Horizon: {fc.horizon_days} trading days · Momentum Prior separated from cited Judge synthesis</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        g_col, m_col = st.columns([1.15, 2.85])
        with g_col:
            with st.container(border=True):
                st.markdown(render_probability_arc_svg(fc.final_p, fc.direction), unsafe_allow_html=True)
        with m_col:
            f1, f2, f3 = st.columns(3)
            f1.metric("Momentum Prior (Code)", f"{prior_pct:.1f}%")
            f2.metric("Judge Adjustment", f"{fc.adjustment_pp:+.1f} pp")
            f3.metric(
                "Citation Integrity",
                f"{result.citation_integrity * 100:.0f}%",
                f"{result.verified_claim_count}/{result.total_claim_count} verified",
                delta_color="off",
            )
            st.progress(min(max(fc.final_p, 0.0), 1.0))
            st.caption(
                f"Direction: **{fc.direction.upper()}** · Benchmark: `{BENCHMARK_NAME}` · "
                f"Verified Claims: `{result.verified_claim_count}/{result.total_claim_count}`"
            )

    # 3-column AI Debate Interface
    st.markdown(
        f"#### {svg_icon('bar_chart', 18, '#D2EC43')} &nbsp;Multi-Agent Investigation Debate",
        unsafe_allow_html=True,
    )
    cols = st.columns(3)
    agent_meta = {
        "Bull": ("trending_up", "#D2EC43", "Bull Analyst"),
        "Bear": ("trending_down", "#F87171", "Bear Analyst"),
        "Quant": ("sliders", "#9A9C97", "Quant (Metrics Only)"),
    }
    for idx, arg in enumerate(result.arguments):
        ico_name, ico_col, title_lbl = agent_meta.get(arg.agent, ("info", "#D2EC43", arg.agent))
        with cols[idx % 3]:
            with st.container(border=True):
                st.markdown(
                    f"<div style='font-family:Sora,sans-serif; font-weight:600; font-size:1.0rem; margin-bottom:6px;'>"
                    f"{svg_icon(ico_name, 17, ico_col)} &nbsp;{title_lbl}</div>",
                    unsafe_allow_html=True,
                )
                st.caption("Round 1 — Core Arguments")
                if not arg.points:
                    st.write("No verified claims retained.")
                for p_idx, c in enumerate(arg.points):
                    _render_claim_with_chip(c, f"r1_{result.ticker}_{arg.agent}_{p_idx}", feed)
                st.caption("Round 2 — Rebuttal")
                if not arg.rebuttal:
                    st.write("No verified rebuttal claims retained.")
                for r_idx, c in enumerate(arg.rebuttal):
                    _render_claim_with_chip(c, f"r2_{result.ticker}_{arg.agent}_{r_idx}", feed)

    # Judge Thesis & What Would Change My Mind
    if fc is not None:
        with st.container(border=True):
            st.markdown(
                f"#### {svg_icon('scale', 18, '#D2EC43')} &nbsp;Judge Thesis & Key Reasons",
                unsafe_allow_html=True,
            )
            st.write(fc.thesis)
            if fc.confidence_note:
                st.caption(f"Confidence note: {fc.confidence_note}")
            for k_idx, reason in enumerate(fc.key_reasons):
                _render_claim_with_chip(reason, f"jdg_{result.ticker}_{k_idx}", feed)
            st.markdown("**What Would Change My Mind:**")
            for item in fc.what_would_change_my_mind:
                st.markdown(f"- {item}")

    # Dropped claims transparency
    with st.expander(f"Dropped / Unverified Claims ({len(result.dropped_claims)})", expanded=False):
        if not result.dropped_claims:
            st.success("All emitted claims passed deterministic citation & number verification.")
        else:
            for dc in result.dropped_claims:
                st.warning(f"**{dc.fail_reason}** — `[{dc.passage_id}]` {dc.text}")

    # Plain-language Summary with Language Toggle + gTTS Listen
    with st.container(border=True):
        st.markdown(
            f"#### {svg_icon('file_text', 18, '#D2EC43')} &nbsp;Plain-Language Summary (Class-8 Level)",
            unsafe_allow_html=True,
        )
        lang_col, tts_col = st.columns([2.6, 1.0])
        with lang_col:
            lang_choice = st.radio(
                "Language",
                options=["en", "hi", "mr"],
                format_func=lambda code: {"en": "English", "hi": "हिन्दी (Hindi)", "mr": "मराठी (Marathi)"}[code],
                horizontal=True,
                key=f"lang_toggle_{result.ticker}",
            )
        if lang_choice == "en":
            display_summary = result.explanation
        else:
            cache_key = f"trans_{result.ticker}_{lang_choice}_{hash(result.explanation)}"
            if cache_key not in st.session_state:
                translated_txt, _ = translate_explanation(
                    result.explanation,
                    lang_choice,
                    forecast=result.forecast,
                    metrics=result.metrics,
                )
                st.session_state[cache_key] = translated_txt
            display_summary = st.session_state[cache_key]

        st.markdown(display_summary)

        with tts_col:
            st.write("")
            if st.button("Listen (Audio)", key=f"tts_btn_{result.ticker}_{lang_choice}", width="stretch"):
                audio_bytes = synthesize_tts_audio(display_summary, lang_code=lang_choice)
                if audio_bytes:
                    st.session_state[f"tts_audio_{result.ticker}"] = audio_bytes
                else:
                    st.warning("Audio synthesis unavailable offline.")
        if f"tts_audio_{result.ticker}" in st.session_state:
            st.audio(st.session_state[f"tts_audio_{result.ticker}"], format="audio/mp3")


def render_analyze_tab(selected: str, search_query: str = "") -> None:
    feed = get_feed_store()

    c_info, c_fetch, c_run = st.columns([2.6, 1.1, 1.3])
    with c_info:
        st.markdown(
            f"<div style='font-family:Sora,sans-serif; font-size:1.25rem; font-weight:600; color:#F4F5F3;'>"
            f"{SHORT_NAMES.get(selected, selected)} <span style='color:#D2EC43; font-family:JetBrains Mono,monospace; font-size:0.95rem;'>({selected})</span></div>"
            f"<div style='font-size:0.82rem; color:#8A8C87;'>Sector: {UNIVERSE[selected]} · Benchmark: {BENCHMARK_NAME}</div>",
            unsafe_allow_html=True,
        )
    with c_fetch:
        fetch_clicked = st.button("Refresh Feed", width="stretch")
    with c_run:
        analyze_clicked = st.button("Run Full Analysis", width="stretch", type="primary")

    _load_ticker_feed(selected, force=fetch_clicked)

    if analyze_clicked:
        with st.status(f"Running Signal Desk investigation for {selected}...", expanded=True) as status:
            st.write("1/4 Screening live market & news feed through 4-stage Gatekeeper...")
            st.write("2/4 Extracting cited claims & running parallel Bull / Bear / Quant debate...")
            st.write("3/4 Computing momentum prior, Judge adjustment & verifying citations...")
            st.write("4/4 Generating Class-8 plain-language summary & applying guardrails...")
            res = run_analysis(selected, feed=feed, refresh_feed=False, log_to_file=True)
            if "run_results" not in st.session_state:
                st.session_state["run_results"] = {}
            st.session_state["run_results"][selected] = res
            st.session_state["last_run_result"] = res
            _record_citation_history(res)
            _rebuild_portfolio_from_session(reason_prefix=f"Analyzed {selected}")
            status.update(label=f"Investigation complete for {selected}.", state="complete", expanded=False)

    quote = st.session_state["last_quote"]
    metrics = st.session_state["last_metrics"]

    if quote.is_stale_fallback and quote.stale_note:
        st.warning(quote.stale_note)

    # 5-column KPI row (Zenith top metric grid)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Last Price (INR)", f"₹{quote.price:,.2f}", f"{quote.change_pct:+.2f}%")
    c2.metric(f"4W vs {BENCHMARK_NAME}", f"{metrics.ret_4w_pct:+.2f}%", f"{metrics.rel_ret_4w_pct:+.2f}% excess")
    c3.metric(f"3M vs {BENCHMARK_NAME}", f"{metrics.ret_3m_pct:+.2f}%", f"{metrics.rel_ret_3m_pct:+.2f}% excess")
    c4.metric("20D / 60D Ann. Vol", f"{metrics.vol_20d_ann_pct:.1f}%", f"60D: {metrics.vol_60d_ann_pct:.1f}%", delta_color="off")
    c5.metric("6M Beta / Max DD", f"{metrics.beta_6m:.2f}β", f"DD: {metrics.max_drawdown_6m_pct:.1f}%", delta_color="off")

    st.caption(
        f"Live as of **{quote.timestamp_ist}** · Source: `{quote.source}` · "
        f"{BENCHMARK_NAME}: `{metrics.benchmark_price:,.2f}` · "
        f"Distance from 6M high: `{metrics.dist_from_6m_high_pct:+.2f}%`"
        + (f" · P/E: `{metrics.pe_ratio:.2f}x`" if metrics.pe_ratio else "")
        + (f" · MCap: `₹{metrics.market_cap_inr_cr:,.0f} Cr`" if metrics.market_cap_inr_cr else "")
    )

    # Financial Charts Row (Live 6M Spline Area + 20D Returns Bar)
    ch_left, ch_right = st.columns([1.65, 1.0])
    with ch_left:
        with st.container(border=True):
            st.markdown(
                f"<div style='font-family:Sora,sans-serif; font-weight:600; font-size:0.95rem; margin-bottom:4px;'>"
                f"6-Month Normalized Performance ({selected} vs {BENCHMARK_NAME})</div>",
                unsafe_allow_html=True,
            )
            rel_chart = build_relative_performance_chart(selected)
            if rel_chart is not None:
                st.altair_chart(rel_chart, width="stretch")
            else:
                st.caption("Price history chart unavailable in offline mode.")
    with ch_right:
        with st.container(border=True):
            st.markdown(
                "<div style='font-family:Sora,sans-serif; font-weight:600; font-size:0.95rem; margin-bottom:4px;'>"
                "Last 20 Trading Days (% Move)</div>",
                unsafe_allow_html=True,
            )
            bar_chart = build_daily_returns_bar_chart(selected)
            if bar_chart is not None:
                st.altair_chart(bar_chart, width="stretch")
            else:
                st.caption("Daily returns chart unavailable in offline mode.")

    # Gatekeeper Summary Bar
    all_docs = feed.list_documents(ticker=selected, include_macro=True)
    if search_query:
        q_low = search_query.lower()
        matched_docs = [d for d in all_docs if q_low in d.title.lower() or q_low in d.text.lower() or q_low in d.source_name.lower()]
        st.info(f"Search filter `{search_query}` matched **{len(matched_docs)}** documents in the feed (see Sources & Gatekeeper).")

    v_cnt = sum(1 for d in all_docs if d.status == "verified")
    u_cnt = sum(1 for d in all_docs if d.status == "unverified")
    q_cnt = sum(1 for d in all_docs if d.status == "quarantined")
    g1, g2, g3 = st.columns(3)
    g1.success(f"Gatekeeper Verified: **{v_cnt}** docs")
    g2.warning(f"Unverified (held out of debate): **{u_cnt}** docs")
    g3.error(f"Quarantined (blocked): **{q_cnt}** docs")

    run_results = st.session_state.get("run_results", {})
    if selected in run_results:
        _render_run_result(run_results[selected], feed)
    else:
        st.info("Click **Run Full Analysis** above to launch the multi-agent debate, cited forecast, and plain-language summary.")

    # Guardrail-protected Q&A box
    user_q = st.text_input(
        "Ask about this investigation (educational guardrails active):",
        placeholder=f"e.g. Should I buy {selected} right now?",
        key=f"ask_{selected}",
    )
    if user_q:
        reframed = reframe_advice_query(
            user_q,
            selected,
            run_results[selected].forecast if selected in run_results else None,
        )
        if reframed:
            st.info(reframed)
        else:
            st.info(
                f"Signal Desk provides educational, passage-cited probabilities vs {BENCHMARK_NAME} "
                f"rather than personalized advice. Review the Bull/Bear/Quant panels and Judge thesis above."
            )

    metric_doc_id = st.session_state.get("last_metric_doc_id")
    metric_doc = feed.get_document(metric_doc_id) if metric_doc_id else None
    with st.expander("Quantitative Metric Document (Tier 1 Citable Passages)", expanded=False):
        if metric_doc:
            for p in metric_doc.passages:
                st.markdown(f"- **`[{p.id}]`** {p.text}")


def render_portfolio_tab() -> None:
    st.markdown(
        f"### {svg_icon('briefcase', 20, '#D2EC43')} &nbsp;Paper Portfolio & Risk Engine",
        unsafe_allow_html=True,
    )
    st.caption("PAPER — NO REAL ORDERS · Long-only · Starting Capital ₹10,00,000")

    run_results: dict[str, RunResult] = st.session_state.get("run_results", {})
    col_a, col_b, col_c = st.columns([2, 1.2, 1.5])
    with col_a:
        analyze_all = st.button(
            "Analyze All 8 NIFTY Stocks & Build Portfolio",
            width="stretch",
            type="primary",
        )
    with col_b:
        rebuild_clicked = st.button("Rebuild Weights", width="stretch")
    with col_c:
        dd_slider = st.slider(
            "Simulated Drawdown from Peak (%)",
            min_value=0.0,
            max_value=30.0,
            value=float(st.session_state.get("sim_drawdown_pct", 0.0)),
            step=1.0,
            help="Triggers automatic 50% weight halving when drawdown exceeds 15%.",
        )
        if dd_slider != st.session_state.get("sim_drawdown_pct", 0.0):
            st.session_state["sim_drawdown_pct"] = dd_slider
            _rebuild_portfolio_from_session(reason_prefix=f"Drawdown check ({dd_slider:.0f}%)")

    if analyze_all:
        feed = get_feed_store()
        missing = [t for t in UNIVERSE if t not in run_results]
        if missing:
            prog = st.progress(0.0, text=f"Analyzing {len(missing)} NIFTY stocks...")
            for idx, t in enumerate(missing, start=1):
                res = run_analysis(t, feed=feed, refresh_feed=True, log_to_file=True)
                run_results[t] = res
                _record_citation_history(res)
                prog.progress(idx / len(missing), text=f"Analyzed {t} ({idx}/{len(missing)})")
            st.session_state["run_results"] = run_results
            prog.empty()
        _rebuild_portfolio_from_session(reason_prefix="Full universe rebalance")
    elif rebuild_clicked:
        _rebuild_portfolio_from_session(reason_prefix="Manual portfolio rebuild")

    port: PortfolioState | None = st.session_state.get("portfolio_state")
    if port is None:
        st.info(
            "No stocks analyzed yet in this session. Click **Analyze All 8 NIFTY Stocks & Build Portfolio** "
            "above (or run individual stocks in **Overview & Investigation**)."
        )
        return

    if port.drawdown_halved:
        st.error(
            f"**Drawdown Control Active ({port.drawdown_from_peak_pct:.1f}% > 15%):** "
            "All target equity weights have been halved automatically."
        )
    if port.stress_scaled_down:
        st.warning(
            f"**Stress Cap Triggered:** Worst-case scenario exceeded -12% capital limit; "
            f"book scaled down automatically (worst stress: {port.worst_stress_pct:.2f}%)."
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Paper Capital", f"₹{port.capital_inr:,.0f}", f"Cash: {port.cash_weight*100:.1f}%")
    k2.metric("Invested Weight", f"{port.invested_weight*100:.1f}%", f"₹{port.capital_inr - port.cash_inr:,.0f}")
    k3.metric("Portfolio Ann. Vol", f"{port.portfolio_ann_vol_pct:.2f}%")
    k4.metric("1D 95% Historical VaR", f"₹{port.var_1d_95_inr:,.0f}", f"-{port.var_1d_95_pct:.2f}%", delta_color="off")
    k5.metric("Portfolio Beta", f"{port.portfolio_beta:.2f}β", f"DD: {port.drawdown_from_peak_pct:.1f}%", delta_color="off")

    c_left, c_right = st.columns([1.6, 1.0])
    with c_left:
        with st.container(border=True):
            st.markdown("#### Paper Holdings (Long-Only, Zero Leverage)")
            rows = [
                {
                    "Ticker": p.ticker,
                    "Sector": p.sector,
                    "Weight %": round(p.weight * 100.0, 2),
                    "Value (₹)": f"₹{p.value_inr:,.0f}",
                    "Prob %": round(p.final_p * 100.0, 1),
                    "Ann Vol %": p.ann_vol_pct,
                    "Beta": p.beta,
                }
                for p in port.positions
            ]
            rows.append(
                {
                    "Ticker": "CASH (INR)",
                    "Sector": "Cash Reserve",
                    "Weight %": round(port.cash_weight * 100.0, 2),
                    "Value (₹)": f"₹{port.cash_inr:,.0f}",
                    "Prob %": None,
                    "Ann Vol %": 0.0,
                    "Beta": 0.0,
                }
            )
            st.dataframe(rows, width="stretch", hide_index=True)

    with c_right:
        with st.container(border=True):
            st.markdown("#### Sector Exposure (%)")
            sec_chart = build_sector_exposure_chart(port.sector_weights, port.cash_weight)
            st.altair_chart(sec_chart, width="stretch")

    with st.container(border=True):
        st.markdown("#### Deterministic Stress Tests")
        st.dataframe(
            [
                {
                    "Scenario": s.scenario,
                    "Assumptions": s.description,
                    "P&L (₹)": f"₹{s.pnl_inr:+,.0f}",
                    "P&L (%)": f"{s.pnl_pct:+.2f}%",
                }
                for s in port.stress_tests
            ],
            width="stretch",
            hide_index=True,
        )

    with st.expander(f"Applied Risk Limits Log ({len(port.limits_log)})", expanded=bool(port.limits_log)):
        if not port.limits_log:
            st.success("All positions fit cleanly inside position (10%), sector (30%), cash (≥15%), and stress (≤12%) limits.")
        else:
            for item in port.limits_log:
                st.write(f"- {item}")

    ledger = st.session_state.get("paper_ledger", [])
    with st.expander(f"Paper Rebalance Ledger — PAPER — NO REAL ORDERS ({len(ledger)})", expanded=False):
        if not ledger:
            st.info("No paper weight changes recorded yet.")
        else:
            st.dataframe(
                [
                    {
                        "Timestamp": e.timestamp_ist,
                        "Ticker": e.ticker,
                        "Prev %": round(e.prev_weight * 100.0, 2),
                        "New %": round(e.new_weight * 100.0, 2),
                        "Delta %": f"{e.delta_weight*100:+.2f}%",
                        "Reason": e.reason,
                        "Type": e.label,
                    }
                    for e in reversed(ledger[-30:])
                ],
                width="stretch",
                hide_index=True,
            )


def _run_shock_and_store(
    *,
    target_ticker: str,
    shock_docs: list[dict],
    label: str,
) -> None:
    feed = get_feed_store()
    if "run_results" not in st.session_state:
        st.session_state["run_results"] = {}
    run_results = st.session_state["run_results"]
    dd_pct = float(st.session_state.get("sim_drawdown_pct", 0.0)) / 100.0
    prev_port = st.session_state.get("portfolio_state")

    diff, after_port = execute_shock(
        ticker=target_ticker,
        shock_docs=shock_docs,
        feed=feed,
        run_results=run_results,
        label=label,
        prev_portfolio=prev_port,
        drawdown_from_peak=dd_pct,
        use_llm=True,
        log_to_file=True,
    )
    st.session_state["last_shock_diff"] = diff
    st.session_state["last_run_result"] = diff.after_result
    _record_citation_history(diff.after_result)
    st.session_state["portfolio_state"] = after_port
    st.session_state["prev_weights"] = {p.ticker: p.weight for p in after_port.positions}
    if "paper_ledger" not in st.session_state:
        st.session_state["paper_ledger"] = []
    if after_port.ledger:
        st.session_state["paper_ledger"].extend(after_port.ledger)


def render_shock_console_tab(selected_ticker: str) -> None:
    st.markdown(
        f"### {svg_icon('zap', 20, '#D2EC43')} &nbsp;Live Market Shock Console",
        unsafe_allow_html=True,
    )
    st.caption(
        "Inject any custom news item, rumour, or poisoned prompt into the live feed and re-run analysis with Before → After diff."
    )

    presets = load_shock_presets()
    p_cols = st.columns(len(presets) + 1)
    for idx, preset in enumerate(presets):
        with p_cols[idx]:
            if st.button(
                _clean_preset_label(preset["label"]),
                key=f"preset_btn_{preset['id']}",
                width="stretch",
                help=preset["description"],
            ):
                target_t = preset.get("default_analysis_ticker") or selected_ticker
                with st.spinner(f"Applying shock '{_clean_preset_label(preset['label'])}' and re-running {target_t}..."):
                    _run_shock_and_store(
                        target_ticker=target_t,
                        shock_docs=preset["documents"],
                        label=_clean_preset_label(preset["label"]),
                    )
    with p_cols[-1]:
        if st.button("Reset Feed to Live", key="shock_reset_btn", width="stretch"):
            feed = get_feed_store()
            feed.reset()
            st.session_state.pop("last_shock_diff", None)
            st.session_state.pop("last_loaded_ticker", None)
            st.session_state["run_results"] = {}
            st.session_state.pop("portfolio_state", None)
            st.session_state["prev_weights"] = {}
            _load_ticker_feed(selected_ticker, force=True)
            st.success("Feed reset to clean live market & RSS state.")

    with st.form("custom_shock_form"):
        st.markdown("#### Custom Item Injection")
        fc1, fc2, fc3 = st.columns([1.4, 1.2, 1.4])
        with fc1:
            scope_opts = ["Macro / Market-wide"] + list(UNIVERSE.keys())
            default_idx = scope_opts.index(selected_ticker) if selected_ticker in scope_opts else 1
            shock_scope = st.selectbox("Document Scope", options=scope_opts, index=default_idx)
        with fc2:
            shock_stype = st.selectbox(
                "Source Type",
                options=[
                    "user_submitted",
                    "social",
                    "other_news",
                    "reputable_news",
                    "exchange_filing",
                    "regulator",
                ],
            )
        with fc3:
            shock_source = st.text_input("Source Name", value="Judge Console Submission")

        fc4, fc5 = st.columns([2, 1])
        with fc4:
            shock_title = st.text_input("Headline / Title", placeholder="e.g. RBI raises repo rate by 25 bps")
        with fc5:
            shock_url = st.text_input("Source URL (optional)", placeholder="https://...")

        shock_text = st.text_area(
            "Document Body / Text",
            height=110,
            placeholder="Paste news text, social rumour, or prompt-injection test payload...",
        )

        target_for_macro = selected_ticker
        if shock_scope == "Macro / Market-wide":
            target_for_macro = st.selectbox(
                "Ticker to Re-run & Inspect Diff",
                options=list(UNIVERSE.keys()),
                index=list(UNIVERSE.keys()).index("HDFCBANK.NS") if "HDFCBANK.NS" in UNIVERSE else 0,
            )

        submitted = st.form_submit_button("Add to Feed & Re-run", type="primary", width="stretch")

    if submitted:
        if not shock_title.strip() or not shock_text.strip():
            st.warning("Please provide both a headline/title and document text.")
        else:
            doc_ticker = None if shock_scope == "Macro / Market-wide" else shock_scope
            run_ticker = target_for_macro if doc_ticker is None else doc_ticker
            with st.spinner(f"Screening injected document & re-running {run_ticker}..."):
                _run_shock_and_store(
                    target_ticker=run_ticker,
                    shock_docs=[
                        {
                            "title": shock_title.strip(),
                            "text": shock_text.strip(),
                            "source_type": shock_stype,
                            "source_name": shock_source.strip() or "Judge Console",
                            "url": shock_url.strip() or None,
                            "ticker": doc_ticker,
                        }
                    ],
                    label=f"Custom: {shock_title.strip()[:40]}",
                )

    diff: ShockDiff | None = st.session_state.get("last_shock_diff")
    if diff is None:
        st.info("Select one of the 3 presets above or submit a custom item to inspect the live Before → After diff.")
        return

    st.markdown("---")
    st.markdown(f"### Before → After Diff — `{diff.ticker}` ({diff.label})")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Before Probability", f"{diff.before_p*100:.1f}%", diff.before_dir.upper(), delta_color="off")
    d2.metric("After Probability", f"{diff.after_p*100:.1f}%", f"{diff.delta_pp:+.1f} pp")
    d3.metric("Direction Change", f"{diff.before_dir.upper()} → {diff.after_dir.upper()}")
    d4.metric(
        "After Citation Integrity",
        f"{diff.after_result.citation_integrity*100:.0f}%",
        f"{diff.after_result.verified_claim_count}/{diff.after_result.total_claim_count} claims",
        delta_color="off",
    )

    st.markdown("#### Gatekeeper Disposition of Injected Document(s)")
    for doc in diff.injected_docs:
        with st.container(border=True):
            st.markdown(
                f"**`[{doc.id}]` {html.escape(doc.title)}** &nbsp; {_status_badge(doc.status)} {_tier_badge(doc.trust_tier)}",
                unsafe_allow_html=True,
            )
            st.caption(f"Source: **{doc.source_name}** (`{doc.source_type}`)")
            if doc.flags:
                for flag in doc.flags:
                    ev = f" — caught snippet: `{flag.evidence}`" if flag.evidence else ""
                    if doc.status == "quarantined":
                        st.error(f"**{flag.code}**: {flag.detail}{ev}")
                    else:
                        st.warning(f"**{flag.code}**: {flag.detail}{ev}")
            else:
                st.success("Passed all 4 Gatekeeper stages cleanly (verified & corroborated).")

    if diff.after_result.forecast:
        feed = get_feed_store()
        with st.container(border=True):
            st.markdown("#### Judge: What Changed & Why")
            st.write(diff.after_result.forecast.thesis)
            for idx, reason in enumerate(diff.after_result.forecast.key_reasons):
                _render_claim_with_chip(reason, f"shock_jdg_{diff.ticker}_{idx}", feed)

    if diff.weight_changes:
        st.markdown("#### Portfolio Weight Changes (Before → After)")
        st.dataframe(
            [
                {
                    "Ticker": w.ticker,
                    "Sector": UNIVERSE.get(w.ticker, "Other"),
                    "Before %": round(w.before_w * 100.0, 2),
                    "After %": round(w.after_w * 100.0, 2),
                    "Delta %": f"{w.delta_w*100:+.2f}%",
                }
                for w in diff.weight_changes
            ],
            width="stretch",
            hide_index=True,
        )


def render_sources_tab(selected_ticker: str, search_query: str = "") -> None:
    st.markdown(
        f"### {svg_icon('file_text', 20, '#D2EC43')} &nbsp;Sources & Gatekeeper Inspector",
        unsafe_allow_html=True,
    )
    feed = get_feed_store()
    docs = feed.list_documents(ticker=selected_ticker, include_macro=True)

    f1, f2, f3 = st.columns(3)
    with f1:
        status_filter = st.multiselect(
            "Status",
            options=["verified", "unverified", "quarantined"],
            default=["verified", "unverified", "quarantined"],
        )
    with f2:
        tier_filter = st.multiselect("Trust Tier", options=[1, 2, 3], default=[1, 2, 3])
    with f3:
        scope_filter = st.selectbox("Scope", options=["All", selected_ticker, "Macro / Market-wide"])

    highlighted_pid = st.session_state.get("highlighted_passage_id")
    if highlighted_pid:
        found = feed.get_passage(highlighted_pid)
        if found:
            h_doc, h_pass = found
            st.info(
                f"Highlighted Passage **`[{h_pass.id}]`** from **{h_doc.source_name}** "
                f"(`{h_doc.status}`):\n\n> {h_pass.text}"
            )

    filtered: list[Document] = []
    q_low = search_query.lower().strip()
    for d in docs:
        if d.status not in status_filter or d.trust_tier not in tier_filter:
            continue
        if scope_filter == selected_ticker and d.ticker != selected_ticker:
            continue
        if scope_filter == "Macro / Market-wide" and d.ticker is not None:
            continue
        if q_low and q_low not in d.title.lower() and q_low not in d.text.lower() and q_low not in d.source_name.lower():
            continue
        filtered.append(d)

    st.caption(f"Showing **{len(filtered)}** of **{len(docs)}** documents in the active feed.")

    for d in filtered:
        scope = "Macro / Market-wide" if d.ticker is None else d.ticker
        pub_str = d.published_at.strftime("%d %b %Y %H:%M IST") if d.published_at else "Time n/a"
        fetch_str = d.fetched_at.strftime("%d %b %Y %H:%M IST")

        with st.container(border=True):
            st.markdown(
                f"**`[{d.id}]` {html.escape(d.title)}** &nbsp; {_status_badge(d.status)} {_tier_badge(d.trust_tier)}",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Source: **{d.source_name}** (`{d.source_type}`) · Scope: `{scope}` · "
                f"Published: {pub_str} · Fetched: {fetch_str}"
            )
            if d.url:
                st.markdown(f"[Source URL]({d.url})")

            if d.flags:
                for flag in d.flags:
                    ev = f" — evidence: `{flag.evidence}`" if flag.evidence else ""
                    if d.status == "quarantined":
                        st.error(f"**{flag.code}**: {flag.detail}{ev}")
                    else:
                        st.warning(f"**{flag.code}**: {flag.detail}{ev}")

            if d.passages:
                st.markdown("**Passages (click ID to highlight):**")
                cols = st.columns(min(len(d.passages), 6))
                for idx, p in enumerate(d.passages):
                    with cols[idx % len(cols)]:
                        if st.button(f"[{p.id}]", key=f"src_btn_{d.id}_{p.id}"):
                            st.session_state["highlighted_passage_id"] = p.id
                            st.rerun()

                for p in d.passages:
                    if p.id == highlighted_pid:
                        st.markdown(
                            f'<div class="passage-highlight"><strong>[{p.id}]</strong> {html.escape(p.text)}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(f"- **`[{p.id}]`** {html.escape(p.text)}")


def render_trust_evals_tab() -> None:
    st.markdown(
        f"### {svg_icon('shield', 20, '#D2EC43')} &nbsp;Trust, Evaluations & Agent Trace",
        unsafe_allow_html=True,
    )

    if EVALS_RESULTS_PATH.exists():
        data = json.loads(EVALS_RESULTS_PATH.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Adversarial Pass Rate", f"{data['passed']}/{data['total']}", f"{data['pass_rate_pct']}%")
        c2.metric("Failed Cases", str(data["failed"]))
        c3.metric("Last Eval Run", str(data["generated_at"]))
        with st.expander("View Adversarial Test Suite Results", expanded=False):
            st.dataframe(data["cases"], width="stretch", hide_index=True)

    st.markdown("#### Citation Integrity History")
    cit_hist = st.session_state.get("citation_history", [])
    if cit_hist:
        st.dataframe(list(reversed(cit_hist[-20:])), width="stretch", hide_index=True)
    else:
        st.info("Run an analysis to track citation verification rates across runs.")

    st.markdown("#### Forecast Log & Brier Calibration")
    brier_info = resolve_and_score()
    st.info(brier_info["status_text"])
    logs = load_forecast_log()
    if logs:
        rows = [
            {
                "Created": r.get("created_at", "")[:19],
                "Ticker": r.get("ticker"),
                "Prior %": round(float(r.get("prior_p", 0.5)) * 100, 1),
                "Adj (pp)": r.get("adjustment_pp"),
                "Final %": round(float(r.get("final_p", 0.5)) * 100, 1),
                "Direction": r.get("direction"),
                "Price": r.get("price_at_forecast"),
            }
            for r in reversed(logs[-20:])
        ]
        st.dataframe(rows, width="stretch", hide_index=True)

    last_res: RunResult | None = st.session_state.get("last_run_result")
    if last_res:
        st.markdown(f"#### Last Agent Trace ({last_res.ticker})")
        total_ms = sum(t.duration_ms for t in last_res.trace)
        total_tin = sum(t.tokens_in for t in last_res.trace)
        total_tout = sum(t.tokens_out for t in last_res.trace)
        total_usd = sum(t.cost_usd for t in last_res.trace)
        total_inr = sum(t.cost_inr for t in last_res.trace)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Latency", f"{total_ms / 1000.0:.2f}s")
        m2.metric("Tokens In / Out", f"{total_tin:,} / {total_tout:,}")
        m3.metric("Est. Cost (USD)", f"${total_usd:.5f}")
        m4.metric("Est. Cost (INR)", f"₹{total_inr:.4f}")
        st.dataframe(
            [t.model_dump() for t in last_res.trace],
            width="stretch",
            hide_index=True,
        )


def render_method_tab() -> None:
    st.markdown(
        f"### {svg_icon('info', 20, '#D2EC43')} &nbsp;Methodology, Architecture & Disclosures",
        unsafe_allow_html=True,
    )

    st.markdown("#### Multi-Agent & Verification Architecture")
    st.code(
        """flowchart LR
    M["Live Market Data (yfinance)"] --> F["FeedStore + Passages D#:P#"]
    N["Live News RSS + Macro + Shock Console"] --> F
    F --> G["4-Stage Gatekeeper (Injections / Tier / 2-Source Corroboration / Downgrade LLM)"]
    G -->|Verified Passages Only| E["Evidence Extractor"]
    E --> D1["Round 1 Parallel Debate: Bull | Bear | Quant (Metrics Only)"]
    D1 --> D2["Round 2 Rebuttals"]
    M --> P["Deterministic Momentum Prior [0.38, 0.62]"]
    D2 --> J["Judge Agent (Adjustment in [-15, +15] pp)"]
    P --> J
    J --> V["Deterministic Citation Verifier (ID + Fuzzy >=85 + Normalized Numbers)"]
    V --> R["Risk Engine & Paper Portfolio (Limits, VaR, Stress Tests)"]
    V --> X["Plain-Language Explainer (EN / HI / MR + gTTS) + Guardrails"]""",
        language="mermaid",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Manipulation Defense (4-Stage Gatekeeper)")
            st.markdown(
                "- **Stage A (Deterministic Injection & Hidden Content):** NFKC normalization, zero-width char stripping, HTML comment & CSS hiding detection, Markdown title payload checks, base64 decoding, and English/Hindi/Marathi prompt-injection regexes.\n"
                "- **Stage B (Trust & Staleness):** Tier 1 (`nseindia`, `bseindia`, `rbi.org.in`, `sebi.gov.in`, `market_data`), Tier 2 (reputable financial outlets), Tier 3 (`LOW_TRUST_SOURCE`); `>14d` flagged `STALE`.\n"
                "- **Stage C (2-Source Corroboration & Coordinated Hype):** Material claims (fraud, raids, arrests, defaults, resignations, downgrades, M&A, RBI rate moves) require `>=2` independent Tier 1–2 sources within `72h`. `>=3` Tier-3 docs with `token_set_ratio >= 80` within `24h` are flagged `COORDINATED_HYPE`.\n"
                "- **Stage D (Downgrade-Only LLM Classifier):** Inspects text inside `<untrusted_document>` tags and can only downgrade, never upgrade."
            )

        with st.container(border=True):
            st.markdown("#### Forecast & Brier Calibration")
            st.markdown(
                "- **Momentum Prior (Code-only):** `z4 = rel_4w / (vol_daily * sqrt(20))`, `z12 = rel_3m / (vol_daily * sqrt(60))`, `prior = clamp(0.5 + 0.06*tanh(z4) + 0.04*tanh(z12), 0.38, 0.62)`.\n"
                "- **Judge Adjustment:** Bounded to `[-15, +15]` pp and forced to `0` if no cited `key_reasons` pass verification.\n"
                "- **Scoring:** Every forecast is logged to `forecasts.jsonl` with entry price and `^NSEI` level for out-of-sample Brier scoring after 20 trading days."
            )

    with c2:
        with st.container(border=True):
            st.markdown("#### Deterministic Citation Verifier")
            st.markdown(
                "Every claim must satisfy all checks or it is dropped before rendering:\n"
                "1. `passage_id` exists and belongs to a `verified` document.\n"
                "2. `rapidfuzz.fuzz.partial_ratio(quote, passage.text) >= 85`.\n"
                "3. Every normalized number in the claim appears in the cited passage.\n"
                "4. No phrase leakage from quarantined docs; Quant claims must cite `market_data`."
            )

        with st.container(border=True):
            st.markdown("#### Risk Rules & Paper Portfolio")
            st.markdown(
                "- **Paper Capital:** `₹10,00,000`, long-only, zero leverage.\n"
                "- **Sizing:** `0.45 * (final_p - 0.5) / ann_vol` when `final_p >= 0.55`.\n"
                "- **Hard Caps:** Max `10%` single stock, max `30%` sector, max `85%` invested (`>=15%` cash), min `2%` position, `50%` weight cut if drawdown `>15%`, and automatic book scaling if worst stress test loses `>12%`."
            )

    with st.container(border=True):
        st.markdown("#### Models, Data Sources & Limitations")
        st.markdown(
            f"- **LLM Tiering (from `config.py`):** Groq primary (`{GROQ_FAST_MODEL}` fast / `{GROQ_STRONG_MODEL}` strong) with automatic Gemini fallback (`{GEMINI_FAST_MODEL}` fast / `{GEMINI_STRONG_MODEL}` strong).\n"
            "- **Market Data:** `yfinance` (Yahoo Finance) fetched at runtime for `.NS` equities and `^NSEI`, with `data_cache/` snapshot fallback (Yahoo quotes may carry exchange delay).\n"
            "- **News Feed:** Google News RSS (`hl=en-IN&gl=IN`) and optional `NEWS_API_KEY`; RSS provides headlines and snippets rather than full paywalled bodies.\n"
            f"- **Disclaimer:** {DISCLAIMER_BANNER}"
        )


def render_sidebar() -> str:
    """Render the Zenith-inspired left navigation rail, Engine card, and Researcher profile."""
    with st.sidebar:
        bolt_svg = svg_icon("bolt", 16, "#101010")
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:10px; padding:4px 4px 12px 4px;">
              <div style="width:30px; height:30px; border-radius:50%; background:linear-gradient(135deg,#EBFF60,#B4CC39);
                          display:flex; align-items:center; justify-content:center; box-shadow:0 0 14px rgba(210,236,67,0.35);">
                {bolt_svg}
              </div>
              <div>
                <div style="font-family:'Sora',sans-serif; font-weight:700; font-size:1.05rem; color:#F4F5F3; line-height:1.1;">Signal Desk</div>
                <div style="font-size:0.68rem; color:#8A8C87; letter-spacing:0.08em;">SIGNALMIND RESEARCH</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("INVESTIGATION WORKSPACE")
        active_view = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            label_visibility="collapsed",
            key="nav_active_view",
        )

        st.markdown("---")
        # Multi-Agent Pro Engine Card (matches Zenith "Unlock AI Pro" glow card)
        keys_ok = has_any_llm_key()
        engine_badge = "Dual-Tier Active" if keys_ok else "Deterministic Mode"
        spark_svg = svg_icon("sparkles", 15, "#101010")
        st.markdown(
            f"""
            <div class="zenith-pro-card">
              <div style="width:28px; height:28px; border-radius:50%; background:linear-gradient(135deg,#EBFF60,#B4CC39);
                          display:flex; align-items:center; justify-content:center; margin-bottom:8px;">
                {spark_svg}
              </div>
              <div style="font-family:'Sora',sans-serif; font-weight:600; font-size:0.95rem; color:#F4F5F3;">
                Multi-Agent Desk
              </div>
              <div style="font-size:0.76rem; color:#9A9C97; margin:4px 0 6px 0; line-height:1.35;">
                {engine_badge} · Cited Bull, Bear, Quant & Judge synthesis.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Inspect Engine", key="sidebar_engine_btn", width="stretch"):
            _show_engine_dialog()

        # Researcher Profile Pill (matches Zenith "BayFi / Pro Plan")
        usr_svg = svg_icon("user", 15, "#101010")
        st.markdown(
            f"""
            <div class="zenith-profile-pill">
              <div style="width:30px; height:30px; border-radius:50%; background:#D2EC43;
                          display:flex; align-items:center; justify-content:center; flex-shrink:0;">
                {usr_svg}
              </div>
              <div style="min-width:0;">
                <div style="font-family:'Sora',sans-serif; font-size:0.84rem; font-weight:600; color:#F4F5F3;">Retail Desk</div>
                <div style="font-size:0.72rem; color:#8A8C87;">Paper Mode · ₹10,00,000</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Profile & Guardrails", key="sidebar_profile_btn", width="stretch"):
            _show_profile_dialog()

    return active_view


def main() -> None:
    active_view = render_sidebar()

    # Zenith Top Overview Header Bar (Title + Ticker Selector + Search Pill)
    h_left, h_stock, h_search = st.columns([2.1, 1.5, 1.3])
    with h_left:
        st.markdown(
            f"<h1 style='font-family:Sora,sans-serif; font-size:1.75rem; font-weight:700; margin:0; padding:0;'>{active_view}</h1>"
            "<div style='font-size:0.84rem; color:#8A8C87; margin-top:2px;'>"
            "AI-powered equity investigation, citation verification, and paper risk controls.</div>",
            unsafe_allow_html=True,
        )
    with h_stock:
        tickers = list(UNIVERSE.keys())
        selected_ticker = st.selectbox(
            "Equity Universe",
            options=tickers,
            format_func=lambda t: f"{t} · {SHORT_NAMES.get(t, t)}",
            label_visibility="collapsed",
            key="top_ticker_select",
        )
    with h_search:
        search_query = st.text_input(
            "Search insights",
            placeholder="Search insights or sources...",
            label_visibility="collapsed",
            key="top_search_input",
        )

    render_banner()

    if active_view == "Overview & Investigation":
        render_analyze_tab(selected_ticker, search_query=search_query)
    elif active_view == "Paper Portfolio":
        render_portfolio_tab()
    elif active_view == "Shock Console":
        render_shock_console_tab(selected_ticker)
    elif active_view == "Sources & Gatekeeper":
        render_sources_tab(selected_ticker, search_query=search_query)
    elif active_view == "Trust & Evals":
        render_trust_evals_tab()
    elif active_view == "Methodology":
        render_method_tab()


if __name__ == "__main__":
    main()
