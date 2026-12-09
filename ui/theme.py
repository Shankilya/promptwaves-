"""Zenith AI fifth-slide design system: carbon/obsidian surfaces, chartreuse accent, local fonts, and SVG icons."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

# Exact hex palette sampled from Zenith AI fifth reference slide
COLORS = {
    "bg_canvas": "#101010",
    "bg_sidebar": "#161616",
    "bg_card": "#181818",
    "bg_card_elevated": "#1E1E1E",
    "bg_input": "#141414",
    "border_subtle": "#242424",
    "border_hover": "#35392B",
    "accent": "#D2EC43",
    "accent_soft": "#B4CC39",
    "accent_bright": "#EBFF60",
    "text_primary": "#F4F5F3",
    "text_secondary": "#9A9C97",
    "text_muted": "#6D6F6A",
    "warning": "#EAB308",
    "danger": "#EF4444",
}

FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"

_SVG_PATHS: dict[str, str] = {
    "bolt": '<path d="M13 2 3 14h7l-1 8 10-12h-7l1-8z"/>',
    "dashboard": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "briefcase": '<rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 7V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v2"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "file_text": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "trending_up": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
    "trending_down": '<polyline points="23 18 13.5 8.5 8.5 13.5 1 6"/><polyline points="17 18 23 18 23 12"/>',
    "bar_chart": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "scale": '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "check_circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "alert_octagon": '<polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
    "volume_2": '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>',
    "refresh": '<polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>',
    "user": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "sparkles": '<path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
}


def svg_icon(name: str, size: int = 16, color: str = "currentColor", extra_style: str = "") -> str:
    """Return a crisp inline SVG outline icon matching the Zenith AI reference stroke weight."""
    inner = _SVG_PATHS.get(name, _SVG_PATHS["info"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.85" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'style="vertical-align: -0.18em; flex-shrink: 0; {extra_style}">{inner}</svg>'
    )


def render_probability_arc_svg(prob: float, direction: str) -> str:
    """Render a Zenith-style semi-circular arc gauge with glowing chartreuse peak dot."""
    p = max(0.0, min(1.0, prob))
    # Arc from (20, 96) to (180, 96) radius 80
    import math

    cx, cy, r = 100.0, 96.0, 76.0
    angle = math.pi * (1.0 - p)
    dot_x = cx + r * math.cos(angle)
    dot_y = cy - r * math.sin(angle)
    arc_len = math.pi * r
    dash_filled = arc_len * p

    stroke_col = "#D2EC43" if direction != "underperform" else "#EF4444"
    pct_str = f"{p * 100:.1f}%"

    return f"""
    <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; padding:4px 0;">
      <svg width="200" height="114" viewBox="0 0 200 114">
        <defs>
          <filter id="zenithGlow" x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="3.5" result="blur"/>
            <feMerge>
              <feMergeNode in="blur"/>
              <feMergeNode in="SourceGraphic"/>
            </feMerge>
          </filter>
        </defs>
        <path d="M 24 96 A 76 76 0 0 1 176 96" fill="none" stroke="#282828" stroke-width="4" stroke-dasharray="3 5" stroke-linecap="round"/>
        <path d="M 24 96 A 76 76 0 0 1 176 96" fill="none" stroke="{stroke_col}" stroke-width="3.5"
              stroke-dasharray="{dash_filled:.2f} {arc_len:.2f}" stroke-linecap="round" filter="url(#zenithGlow)"/>
        <circle cx="{dot_x:.1f}" cy="{dot_y:.1f}" r="5.5" fill="#EBFF60" stroke="#101010" stroke-width="2" filter="url(#zenithGlow)"/>
        <text x="100" y="78" text-anchor="middle" fill="#F4F5F3"
              style="font-family:'JetBrains Mono', monospace; font-size:26px; font-weight:700;">{pct_str}</text>
        <text x="100" y="98" text-anchor="middle" fill="#8A8C87"
              style="font-family:'Inter', sans-serif; font-size:10px; letter-spacing:0.08em; text-transform:uppercase;">4W BEAT PROBABILITY</text>
      </svg>
    </div>
    """


@st.cache_resource(show_spinner=False)
def _build_font_faces_css() -> str:
    """Load locally bundled Sora, Inter, and JetBrains Mono .woff2 files as base64 @font-face rules."""
    specs = [
        ("Sora", 400, "sora-400.woff2"),
        ("Sora", 600, "sora-600.woff2"),
        ("Sora", 700, "sora-700.woff2"),
        ("Inter", 400, "inter-400.woff2"),
        ("Inter", 500, "inter-500.woff2"),
        ("Inter", 600, "inter-600.woff2"),
        ("JetBrains Mono", 400, "jetbrains-mono-400.woff2"),
        ("JetBrains Mono", 600, "jetbrains-mono-600.woff2"),
    ]
    blocks: list[str] = []
    for family, weight, filename in specs:
        fpath = FONTS_DIR / filename
        if not fpath.exists():
            continue
        b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
        blocks.append(
            f"@font-face {{ font-family: '{family}'; font-style: normal; font-weight: {weight}; "
            f"font-display: swap; src: url('data:font/woff2;base64,{b64}') format('woff2'); }}"
        )
    return "\n".join(blocks)


def inject_zenith_theme() -> None:
    """Inject the complete Zenith AI carbon/chartreuse CSS theme and local typography."""
    font_css = _build_font_faces_css()
    css = f"""
    <style>
    {font_css}

    :root {{
        --bg-canvas: {COLORS['bg_canvas']};
        --bg-sidebar: {COLORS['bg_sidebar']};
        --bg-card: {COLORS['bg_card']};
        --bg-elevated: {COLORS['bg_card_elevated']};
        --border-subtle: {COLORS['border_subtle']};
        --border-hover: {COLORS['border_hover']};
        --accent: {COLORS['accent']};
        --accent-soft: {COLORS['accent_soft']};
        --accent-bright: {COLORS['accent_bright']};
        --text-primary: {COLORS['text_primary']};
        --text-secondary: {COLORS['text_secondary']};
        --text-muted: {COLORS['text_muted']};
    }}

    @keyframes zenithFadeIn {{
        from {{ opacity: 0; transform: translateY(6px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    /* Global Canvas & Typography */
    .stApp {{
        background-color: var(--bg-canvas) !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    html, body, p, li, label, span, div, input, textarea, select {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    h1, h2, h3, h4, .stHeading h1, .stHeading h2, .stHeading h3 {{
        font-family: 'Sora', 'Inter', sans-serif !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.02em;
    }}

    code, pre, .mono, [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {{
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
    }}

    /* Hide default Streamlit chrome */
    #MainMenu, footer {{ visibility: hidden; }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}

    .block-container {{
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1400px !important;
    }}

    /* Sidebar — Zenith Left Panel (#161616) */
    section[data-testid="stSidebar"] {{
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border-subtle) !important;
    }}
    section[data-testid="stSidebar"] > div {{
        padding-top: 1.1rem !important;
    }}

    /* Sidebar Radio Navigation as clean pills */
    section[data-testid="stSidebar"] div[role="radiogroup"] {{
        gap: 4px !important;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        background: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        padding: 8px 12px !important;
        margin: 0 !important;
        transition: all 0.18s ease !important;
        cursor: pointer;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        background: #1E1E1E !important;
        border-color: #2A2A2A !important;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
        background: linear-gradient(90deg, rgba(210, 236, 67, 0.14) 0%, rgba(28, 28, 28, 0.9) 100%) !important;
        border: 1px solid rgba(210, 236, 67, 0.35) !important;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
        color: #F4F5F3 !important;
        font-weight: 600 !important;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
        display: none !important;
    }}

    /* Cards & Bordered Containers */
    [data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stMetric"] {{
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 14px !important;
        transition: border-color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease !important;
        animation: zenithFadeIn 0.28s ease-out;
    }}
    [data-testid="stVerticalBlockBorderWrapper"]:hover,
    div[data-testid="stMetric"]:hover {{
        border-color: var(--border-hover) !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45) !important;
    }}

    div[data-testid="stMetric"] {{
        padding: 14px 16px !important;
    }}
    div[data-testid="stMetricLabel"] p {{
        font-family: 'Inter', sans-serif !important;
        font-size: 0.78rem !important;
        color: var(--text-secondary) !important;
        font-weight: 500 !important;
    }}
    div[data-testid="stMetricValue"] {{
        font-size: 1.48rem !important;
        font-weight: 600 !important;
        color: var(--text_primary) !important;
    }}

    /* Featured Hero Glow Card (matches Zenith "Your daily goal progress" & "Unlock AI Pro") */
    .zenith-hero-card {{
        background:
            radial-gradient(ellipse 68% 60% at 10% 8%, rgba(180, 204, 57, 0.19) 0%, rgba(180, 204, 57, 0.05) 45%, rgba(24, 24, 24, 0) 75%),
            #181818;
        border: 1px solid #2A2D22;
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 14px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
        animation: zenithFadeIn 0.3s ease-out;
    }}

    .zenith-pro-card {{
        background:
            radial-gradient(circle at 80% 18%, rgba(210, 236, 67, 0.28) 0%, rgba(180, 204, 57, 0.08) 42%, rgba(22, 22, 22, 0) 72%),
            #181818;
        border: 1px solid #2C3022;
        border-radius: 14px;
        padding: 14px;
        margin-top: 10px;
        margin-bottom: 10px;
    }}

    .zenith-profile-pill {{
        background: #1C1C1C;
        border: 1px solid #262626;
        border-radius: 12px;
        padding: 10px 12px;
        display: flex;
        align-items: center;
        gap: 10px;
        margin-top: 8px;
    }}

    .disclaimer-bar {{
        background: #151614;
        border: 1px solid #262820;
        border-left: 3px solid #B4CC39;
        padding: 9px 14px;
        border-radius: 10px;
        font-size: 0.82rem;
        color: #B7B9B3;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 10px;
    }}

    /* Buttons (Dark capsules + Acid Chartreuse Primary) */
    .stButton > button, .stFormSubmitButton > button {{
        border-radius: 999px !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 500 !important;
        font-size: 0.86rem !important;
        transition: all 0.18s ease !important;
        border: 1px solid #303030 !important;
        background: linear-gradient(180deg, #262626 0%, #191919 100%) !important;
        color: #F4F5F3 !important;
        padding: 0.45rem 1.05rem !important;
    }}
    .stButton > button:hover, .stFormSubmitButton > button:hover {{
        border-color: #B4CC39 !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(180, 204, 57, 0.14) !important;
    }}
    .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #D9F54C 0%, #B4CC39 100%) !important;
        color: #101010 !important;
        border: 1px solid #EBFF60 !important;
        font-weight: 600 !important;
    }}
    .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
        box-shadow: 0 6px 20px rgba(210, 236, 67, 0.28) !important;
        filter: brightness(1.04);
    }}

    /* Inputs, Selectboxes, Expanders */
    .stSelectbox > div > div, .stMultiSelect > div > div,
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {{
        background-color: #141414 !important;
        border: 1px solid #262626 !important;
        border-radius: 10px !important;
        color: #F4F5F3 !important;
    }}
    details[data-testid="stExpander"] {{
        background-color: #161616 !important;
        border: 1px solid #242424 !important;
        border-radius: 12px !important;
    }}

    /* Animated Progress Bar */
    div[data-testid="stProgress"] > div > div > div > div {{
        background: linear-gradient(90deg, #8DA322 0%, #D2EC43 60%, #EBFF60 100%) !important;
        border-radius: 999px !important;
        transition: width 0.6s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }}

    /* Status & Tier Badges */
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        margin-right: 4px;
    }}
    .pill-verified {{ background: rgba(180, 204, 57, 0.14); color: #D2EC43; border: 1px solid rgba(210, 236, 67, 0.3); }}
    .pill-unverified {{ background: rgba(234, 179, 8, 0.14); color: #FACC15; border: 1px solid rgba(234, 179, 8, 0.3); }}
    .pill-quarantined {{ background: rgba(239, 68, 68, 0.14); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.3); }}
    .pill-t1 {{ background: #1F2418; color: #D2EC43; border: 1px solid #323B22; }}
    .pill-t2 {{ background: #202020; color: #D4D4D4; border: 1px solid #323232; }}
    .pill-t3 {{ background: #1A1A1A; color: #8A8C87; border: 1px solid #282828; }}

    .passage-highlight {{
        background: #1C1F17;
        border-left: 3px solid #D2EC43;
        padding: 10px 14px;
        border-radius: 8px;
        margin: 6px 0;
    }}
    .dir-outperform {{ color: #D2EC43; font-weight: 700; font-family: 'JetBrains Mono', monospace; }}
    .dir-underperform {{ color: #F87171; font-weight: 700; font-family: 'JetBrains Mono', monospace; }}
    .dir-neutral {{ color: #FACC15; font-weight: 700; font-family: 'JetBrains Mono', monospace; }}

    /* DataFrames */
    [data-testid="stDataFrame"] {{
        border: 1px solid #242424 !important;
        border-radius: 12px !important;
        overflow: hidden;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
