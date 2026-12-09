"""Zenith AI fifth-slide visual design system: bundled fonts, obsidian surfaces, and acid-lime accents."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

import config

_FONT_FILES = [
    ("Sora", "600", "sora-600.woff2"),
    ("Sora", "700", "sora-700.woff2"),
    ("Inter", "400", "inter-400.woff2"),
    ("Inter", "500", "inter-500.woff2"),
    ("Inter", "600", "inter-600.woff2"),
    ("JetBrains Mono", "400", "jetbrains-mono-400.woff2"),
    ("JetBrains Mono", "600", "jetbrains-mono-600.woff2"),
]


@st.cache_resource(show_spinner=False)
def _build_font_face_css() -> str:
    fonts_dir = Path(config.BASE_DIR) / "assets" / "fonts"
    rules: list[str] = []
    for family, weight, filename in _FONT_FILES:
        fpath = fonts_dir / filename
        if not fpath.exists():
            continue
        b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
        rules.append(
            f"@font-face {{\n"
            f"  font-family: '{family}';\n"
            f"  font-style: normal;\n"
            f"  font-weight: {weight};\n"
            f"  font-display: swap;\n"
            f"  src: url('data:font/woff2;base64,{b64}') format('woff2');\n"
            f"}}"
        )
    return "\n".join(rules)


def inject_zenith_theme() -> None:
    """Inject Zenith AI obsidian + chartreuse-lime design tokens, fonts, and animations."""
    font_css = _build_font_face_css()
    css = f"""
    <style>
    {font_css}

    :root {{
      --z-canvas: #0C0D0C;
      --z-sidebar: #111311;
      --z-card: #141614;
      --z-card-2: #191C19;
      --z-pill: #1C1F1C;
      --z-border: #222622;
      --z-border-hover: rgba(196, 248, 42, 0.36);
      --z-lime: #C4F82A;
      --z-lime-bright: #D4FF4D;
      --z-lime-soft: rgba(196, 248, 42, 0.14);
      --z-text: #F4F5F3;
      --z-text-2: #9CA39B;
      --z-muted: #666B65;
      --z-warn: #EAB308;
      --z-danger: #EF4444;
    }}

    /* Global App Canvas & Font Hierarchy */
    html, body, .stApp, [data-testid="stAppViewContainer"] {{
      background-color: var(--z-canvas) !important;
      color: var(--z-text) !important;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}
    [data-testid="stHeader"] {{
      background: rgba(12, 13, 12, 0.86) !important;
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--z-border);
    }}
    .block-container {{
      padding-top: 1.5rem !important;
      padding-bottom: 2.5rem !important;
      max-width: 1440px !important;
    }}

    h1, h2, h3, h4, .zenith-heading {{
      font-family: 'Sora', 'Inter', sans-serif !important;
      color: var(--z-text) !important;
      letter-spacing: -0.02em;
    }}

    .zenith-mono, [data-testid="stMetricValue"], code, pre {{
      font-family: 'JetBrains Mono', monospace !important;
      font-variant-numeric: tabular-nums;
    }}

    /* Sidebar — Zenith #111311 Panel */
    section[data-testid="stSidebar"] {{
      background-color: var(--z-sidebar) !important;
      border-right: 1px solid var(--z-border) !important;
    }}
    section[data-testid="stSidebar"] .block-container {{
      padding-top: 1.1rem !important;
    }}
    section[data-testid="stSidebar"] .stButton > button {{
      justify-content: flex-start !important;
      text-align: left !important;
      border-radius: 10px !important;
      border: 1px solid transparent !important;
      background: transparent !important;
      color: var(--z-text-2) !important;
      font-weight: 500 !important;
      padding: 0.55rem 0.85rem !important;
      transition: all 0.18s ease !important;
    }}
    section[data-testid="stSidebar"] .stButton > button:hover {{
      background: var(--z-pill) !important;
      color: var(--z-text) !important;
      border-color: var(--z-border) !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
      background: var(--z-pill) !important;
      color: var(--z-text) !important;
      border: 1px solid var(--z-border-hover) !important;
      box-shadow: inset 0 0 0 1px rgba(196, 248, 42, 0.12), 0 4px 16px rgba(0, 0, 0, 0.35) !important;
    }}

    /* Primary & Secondary Buttons */
    .stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button {{
      background: var(--z-lime) !important;
      color: #0C0D0C !important;
      font-family: 'Inter', sans-serif !important;
      font-weight: 600 !important;
      border: 1px solid var(--z-lime) !important;
      border-radius: 10px !important;
      transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }}
    .stButton > button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] > button:hover {{
      background: var(--z-lime-bright) !important;
      box-shadow: 0 0 22px rgba(196, 248, 42, 0.28) !important;
      transform: translateY(-1px);
    }}
    .stButton > button[kind="secondary"] {{
      background: var(--z-card-2) !important;
      color: var(--z-text) !important;
      border: 1px solid var(--z-border) !important;
      border-radius: 10px !important;
      transition: all 0.2s ease !important;
    }}
    .stButton > button[kind="secondary"]:hover {{
      border-color: var(--z-border-hover) !important;
      color: var(--z-lime) !important;
      transform: translateY(-1px);
    }}

    /* Inputs, Selectboxes, Expanders, DataFrames */
    [data-baseweb="select"] > div, input, textarea {{
      background-color: var(--z-card-2) !important;
      border-color: var(--z-border) !important;
      color: var(--z-text) !important;
      border-radius: 10px !important;
    }}
    [data-testid="stVegaLiteChart"] {{
      background: var(--z-card) !important;
      border: 1px solid var(--z-border) !important;
      border-radius: 14px !important;
      padding: 12px 14px 6px 14px !important;
      overflow: hidden !important;
    }}
    [data-testid="stExpander"] {{
      background-color: var(--z-card) !important;
      border: 1px solid var(--z-border) !important;
      border-radius: 12px !important;
      transition: border-color 0.2s ease;
    }}
    [data-testid="stExpander"]:hover {{
      border-color: #2E342E !important;
    }}

    /* Native Metrics styled as Zenith Bento Cards */
    [data-testid="stMetric"] {{
      background: var(--z-card);
      border: 1px solid var(--z-border);
      border-radius: 14px;
      padding: 14px 16px;
      transition: transform 0.2s ease, border-color 0.2s ease;
    }}
    [data-testid="stMetric"]:hover {{
      border-color: var(--z-border-hover);
      transform: translateY(-2px);
    }}
    [data-testid="stMetricLabel"] {{
      color: var(--z-text-2) !important;
      font-size: 0.80rem !important;
      font-weight: 500 !important;
    }}
    [data-testid="stMetricValue"] {{
      color: var(--z-text) !important;
      font-size: 1.5rem !important;
      font-weight: 600 !important;
    }}

    /* Custom Zenith Components */
    @keyframes zenithFadeIn {{
      from {{ opacity: 0; transform: translateY(6px); }}
      to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes zenithBarGrow {{
      from {{ width: 0%; }}
    }}

    .z-topbar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 14px;
      animation: zenithFadeIn 0.3s ease-out;
    }}
    .z-disclaimer-strip {{
      display: flex;
      align-items: center;
      gap: 10px;
      background: rgba(196, 248, 42, 0.05);
      border: 1px solid rgba(196, 248, 42, 0.22);
      border-radius: 10px;
      padding: 9px 14px;
      margin-bottom: 16px;
      font-size: 0.82rem;
      color: var(--z-text-2);
    }}
    .z-card {{
      background: var(--z-card);
      border: 1px solid var(--z-border);
      border-radius: 14px;
      padding: 16px 18px;
      margin-bottom: 12px;
      transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
      animation: zenithFadeIn 0.35s ease-out;
    }}
    .z-card:hover {{
      border-color: var(--z-border-hover);
      transform: translateY(-2px);
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42);
    }}
    .z-card-glow {{
      background:
        radial-gradient(circle at 12% 8%, rgba(196, 248, 42, 0.22) 0%, rgba(196, 248, 42, 0.04) 38%, transparent 65%),
        var(--z-card);
      border: 1px solid rgba(196, 248, 42, 0.28);
      border-radius: 14px;
      padding: 18px 20px;
      margin-bottom: 14px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
      animation: zenithFadeIn 0.35s ease-out;
    }}
    .z-kpi-label {{
      font-size: 0.78rem;
      font-weight: 500;
      color: var(--z-text-2);
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
    }}
    .z-kpi-val {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 1.65rem;
      font-weight: 600;
      color: var(--z-text);
      line-height: 1.15;
    }}
    .z-kpi-delta {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.78rem;
      margin-top: 8px;
    }}
    .z-pos {{ color: var(--z-lime); }}
    .z-neg {{ color: var(--z-danger); }}
    .z-warn {{ color: var(--z-warn); }}
    .z-muted {{ color: var(--z-text-2); }}

    .z-gauge-track {{
      position: relative;
      width: 100%;
      height: 10px;
      background: #1C201C;
      border: 1px solid var(--z-border);
      border-radius: 999px;
      overflow: hidden;
      margin: 12px 0 8px 0;
    }}
    .z-gauge-fill {{
      height: 100%;
      background: linear-gradient(90deg, rgba(196, 248, 42, 0.45), #C4F82A);
      border-radius: 999px;
      animation: zenithBarGrow 0.7s cubic-bezier(0.16, 1, 0.3, 1);
      box-shadow: 0 0 12px rgba(196, 248, 42, 0.45);
    }}

    .z-pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 600;
      font-family: 'JetBrains Mono', monospace;
      letter-spacing: 0.02em;
    }}
    .z-pill-lime {{
      background: rgba(196, 248, 42, 0.14);
      color: var(--z-lime);
      border: 1px solid rgba(196, 248, 42, 0.35);
    }}
    .z-pill-warn {{
      background: rgba(234, 179, 8, 0.14);
      color: #FACC15;
      border: 1px solid rgba(234, 179, 8, 0.35);
    }}
    .z-pill-danger {{
      background: rgba(239, 68, 68, 0.14);
      color: #F87171;
      border: 1px solid rgba(239, 68, 68, 0.35);
    }}
    .z-pill-neutral {{
      background: var(--z-pill);
      color: var(--z-text-2);
      border: 1px solid var(--z-border);
    }}

    .z-sidebar-brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 6px 4px 14px 4px;
      border-bottom: 1px solid var(--z-border);
      margin-bottom: 14px;
    }}
    .z-sidebar-section {{
      font-size: 0.68rem;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--z-muted);
      margin: 14px 0 6px 6px;
    }}
    .z-pro-card {{
      background:
        radial-gradient(circle at 18% 15%, rgba(196, 248, 42, 0.32) 0%, rgba(196, 248, 42, 0.06) 48%, transparent 75%),
        #151815;
      border: 1px solid rgba(196, 248, 42, 0.25);
      border-radius: 14px;
      padding: 14px;
      margin-top: 16px;
    }}
    .z-profile-row {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 8px 4px 8px;
      margin-top: 12px;
      border-top: 1px solid var(--z-border);
    }}
    .passage-highlight {{
      background: rgba(196, 248, 42, 0.14);
      border-left: 3px solid #C4F82A;
      padding: 8px 12px;
      border-radius: 6px;
      margin: 6px 0;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
