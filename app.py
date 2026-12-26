"""Lumo — Intelligent Support Copilot (Apple/Meta Framer-inspired Streamlit UI).

Two distinct experiences in one app:
  1. Landing Page  — Clean product showcase explaining how Lumo works, the
                     5-stage workflow, and a smooth flow CTA to launch the app.
  2. Workspace App — Customer Support Chat, Staff Approval Queue (durable
                     human-in-the-loop), Settings (universal provider vault),
                     and About (architecture + downloadable demo dataset).

Run:  streamlit run app.py
"""
from __future__ import annotations

import base64
import json
import re
import time
import uuid
from pathlib import Path

import streamlit as st

from helppilot import config, db, graph, llm_providers, rag, seed

st.set_page_config(
    page_title=f"{config.AGENT_NAME} · {config.AGENT_TAGLINE}",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="auto",
)

DEMO_DIR = Path(__file__).resolve().parent / "demo_data"
DEMO_ORDERS_CSV = DEMO_DIR / "demo_orders.csv"
DEMO_TICKETS_JSON = DEMO_DIR / "demo_tickets.json"
SHOWCASE_VIDEO = Path(__file__).resolve().parent / "docs" / "lumo_showcase.mp4"


# ------------------------------------------------------------- cached init ---

@st.cache_resource
def get_app():
    """Initialize database (auto-seeding on fresh deploy) and compile graph."""
    db.init_db()
    if not db.has_seed_data():
        seed.seed_sqlite()
    return graph.get_app()


def list_customers() -> list[tuple[str, str]]:
    with db.get_conn() as conn:
        rows = conn.execute("SELECT id, name FROM customers ORDER BY id").fetchall()
    return [(r["id"], r["name"]) for r in rows]


def customer_name(customer_id: str) -> str:
    with db.get_conn() as conn:
        row = conn.execute("SELECT name FROM customers WHERE id = ?", (customer_id,)).fetchone()
    return row["name"] if row else customer_id


def orders_for(customer_id: str) -> list[dict]:
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT id, item, amount, status, carrier, tracking_number, last_scan "
            "FROM orders WHERE customer_id = ? ORDER BY id",
            (customer_id,),
        ).fetchall()
    return [dict(r) for r in rows]


@st.cache_data
def get_showcase_video_b64() -> str:
    if SHOWCASE_VIDEO.exists():
        return base64.b64encode(SHOWCASE_VIDEO.read_bytes()).decode("ascii")
    return ""


def load_demo_tickets() -> list[dict]:
    if DEMO_TICKETS_JSON.exists():
        try:
            return json.loads(DEMO_TICKETS_JSON.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


# ------------------------------------------------------------- state init ----

def init_state() -> None:
    defaults = {
        "page": "landing",             # landing | app
        "theme": "light",              # light (White + Electric Blue default) | dark
        "active_tab": "Support Chat",  # Support Chat | Staff Queue | Settings | About
        "thread_id": f"ui-{uuid.uuid4().hex[:8]}",
        "messages": [],
        "awaiting": [],
        "last_state": {},
        "customer_id": None,
        "provider_cfg": {},            # runtime-only credential map (never logged/displayed)
        "nav_skeleton": False,
        "queued_prompt": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()
app = get_app()


def new_thread() -> None:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.session_state.awaiting = []
    st.session_state.last_state = {}


# ------------------------------------------------------------- theme & css ---

def inject_theme_css(theme: str) -> None:
    if theme == "light":
        t = {
            "bg": "#F4F7FC",
            "bg_radial": "radial-gradient(1200px 580px at 50% -14%, rgba(8,102,255,0.14), transparent 60%), radial-gradient(900px 440px at 90% 18%, rgba(0,149,246,0.10), transparent 55%)",
            "surface": "rgba(255,255,255,0.92)",
            "surface_solid": "#FFFFFF",
            "surface_hover": "#F8FAFF",
            "input_bg": "#FFFFFF",
            "btn_sec_bg": "#FFFFFF",
            "btn_sec_text": "#0F172A",
            "border": "#DCE4F0",
            "border_strong": "rgba(8,102,255,0.45)",
            "text": "#0F172A",
            "muted": "#475569",
            "accent": "#0866FF",
            "accent_2": "#00A3FF",
            "accent_text": "#FFFFFF",
            "pill_bg": "#EBF3FF",
            "pill_text": "#0866FF",
            "code_bg": "#EFF4FF",
            "code_text": "#0753D1",
            "skel_a": "#E9EEF6",
            "skel_b": "#F4F7FC",
            "shadow": "0 18px 48px rgba(8, 30, 80, 0.08)",
        }
    else:
        t = {
            "bg": "#0A0E17",
            "bg_radial": "radial-gradient(1200px 560px at 50% -12%, rgba(8,102,255,0.22), transparent 62%), radial-gradient(800px 420px at 85% 20%, rgba(0,163,255,0.12), transparent 55%)",
            "surface": "rgba(18,24,38,0.82)",
            "surface_solid": "#111827",
            "surface_hover": "rgba(28,38,60,0.92)",
            "input_bg": "#151D2E",
            "btn_sec_bg": "#182235",
            "btn_sec_text": "#F1F5F9",
            "border": "rgba(148,163,184,0.18)",
            "border_strong": "rgba(56,189,248,0.45)",
            "text": "#F8FAFC",
            "muted": "#94A3B8",
            "accent": "#0866FF",
            "accent_2": "#38BDF8",
            "accent_text": "#FFFFFF",
            "pill_bg": "rgba(8,102,255,0.18)",
            "pill_text": "#93C5FD",
            "code_bg": "rgba(8,102,255,0.16)",
            "code_text": "#93C5FD",
            "skel_a": "rgba(255,255,255,0.05)",
            "skel_b": "rgba(255,255,255,0.12)",
            "shadow": "0 20px 60px rgba(0,0,0,0.45)",
        }

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --lumo-bg: {t['bg']};
            --lumo-surface: {t['surface']};
            --lumo-surface-solid: {t['surface_solid']};
            --lumo-surface-hover: {t['surface_hover']};
            --lumo-border: {t['border']};
            --lumo-border-strong: {t['border_strong']};
            --lumo-text: {t['text']};
            --lumo-muted: {t['muted']};
            --lumo-accent: {t['accent']};
            --lumo-accent-2: {t['accent_2']};
            --lumo-accent-text: {t['accent_text']};
            --lumo-pill-bg: {t['pill_bg']};
            --lumo-pill-text: {t['pill_text']};
            --lumo-input-bg: {t['input_bg']};
            --lumo-btn-sec-bg: {t['btn_sec_bg']};
            --lumo-btn-sec-text: {t['btn_sec_text']};
            --lumo-code-bg: {t['code_bg']};
            --lumo-code-text: {t['code_text']};
            --lumo-shadow: {t['shadow']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
            color: var(--lumo-text);
        }}

        @keyframes lumoFadeUp {{
            0% {{ opacity: 0; transform: translate3d(0, 18px, 0) scale(0.988); }}
            100% {{ opacity: 1; transform: translate3d(0, 0, 0) scale(1); }}
        }}

        @keyframes lumoSlideIn {{
            0% {{ opacity: 0; transform: translate3d(0, 12px, 0); }}
            100% {{ opacity: 1; transform: translate3d(0, 0, 0); }}
        }}

        @keyframes lumoAurora {{
            0% {{ transform: translate3d(0, 0, 0) scale(1); }}
            50% {{ transform: translate3d(2%, -1.5%, 0) scale(1.04); }}
            100% {{ transform: translate3d(0, 0, 0) scale(1); }}
        }}

        @keyframes lumoSheen {{
            0% {{ transform: translate3d(-120%, 0, 0) skewX(-20deg); }}
            100% {{ transform: translate3d(220%, 0, 0) skewX(-20deg); }}
        }}

        @keyframes lumoShimmer {{
            0% {{ background-position: -420px 0; }}
            100% {{ background-position: 420px 0; }}
        }}

        @keyframes lumoPulseGlow {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.28); }}
            50% {{ box-shadow: 0 0 0 6px rgba(99, 102, 241, 0.0); }}
        }}

        .stApp {{
            background: var(--lumo-bg) !important;
            color: var(--lumo-text);
            overflow-x: hidden;
            transition: background 0.4s cubic-bezier(0.22, 1, 0.36, 1);
        }}

        /* GPU-accelerated ambient aurora mesh (120Hz smooth, zero layout cost) */
        .stApp::before {{
            content: "";
            position: fixed;
            inset: -12%;
            z-index: 0;
            pointer-events: none;
            background: {t['bg_radial']};
            will-change: transform;
            transform: translate3d(0, 0, 0);
            animation: lumoAurora 18s ease-in-out infinite;
        }}

        section.main, section[data-testid="stSidebar"] {{
            position: relative;
            z-index: 1;
        }}

        header[data-testid="stHeader"] {{
            background: transparent !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }}

        section[data-testid="stSidebar"] {{
            background: var(--lumo-surface-solid) !important;
            border-right: 1px solid var(--lumo-border);
        }}

        /* Generous top padding so nothing collides with Streamlit's top toolbar */
        .block-container {{
            padding-top: 4.5rem !important;
            padding-bottom: 4rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
            max-width: 1180px;
        }}

        /* 120Hz GPU-composited entrance choreography across ALL 5 views */
        div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] > div {{
            animation: lumoSlideIn 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
            will-change: transform, opacity;
            backface-visibility: hidden;
            -webkit-font-smoothing: antialiased;
        }}
        div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] > div:nth-child(1) {{ animation-delay: 0.02s; }}
        div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] > div:nth-child(2) {{ animation-delay: 0.06s; }}
        div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] > div:nth-child(3) {{ animation-delay: 0.10s; }}
        div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] > div:nth-child(4) {{ animation-delay: 0.14s; }}
        div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] > div:nth-child(5) {{ animation-delay: 0.18s; }}
        div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] > div:nth-child(6) {{ animation-delay: 0.22s; }}

        .lumo-fade-up {{
            animation: lumoFadeUp 0.56s cubic-bezier(0.22, 1, 0.36, 1) both;
            will-change: transform, opacity;
            backface-visibility: hidden;
        }}

        .lumo-delay-1 {{ animation-delay: 0.07s; }}
        .lumo-delay-2 {{ animation-delay: 0.14s; }}
        .lumo-delay-3 {{ animation-delay: 0.21s; }}

        /* Hero & glass cards (reserved heights prevent CLS, generous breathing room) */
        .lumo-hero {{
            position: relative;
            overflow: hidden;
            text-align: center;
            padding: 3.6rem 2.2rem 3rem 2.2rem;
            border-radius: 28px;
            background: var(--lumo-surface);
            border: 1px solid var(--lumo-border);
            backdrop-filter: blur(24px);
            -webkit-backdrop-filter: blur(24px);
            box-shadow: var(--lumo-shadow);
            min-height: 318px;
            margin-top: 0.75rem;
            margin-bottom: 1.9rem;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            transform: translate3d(0, 0, 0);
        }}

        .lumo-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 16px;
            border-radius: 999px;
            background: var(--lumo-pill-bg);
            color: var(--lumo-pill-text);
            border: 1px solid var(--lumo-border-strong);
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.015em;
            margin-bottom: 1.35rem;
            animation: lumoPulseGlow 3.2s ease-in-out infinite;
        }}

        .lumo-hero h1 {{
            font-size: clamp(2.4rem, 5vw, 3.85rem);
            font-weight: 700;
            letter-spacing: -0.04em;
            line-height: 1.07;
            margin: 0 auto 1.15rem auto;
            max-width: 780px;
            background: linear-gradient(135deg, var(--lumo-text) 32%, var(--lumo-accent) 95%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .lumo-hero p {{
            font-size: 1.08rem;
            line-height: 1.65;
            color: var(--lumo-muted);
            max-width: 630px;
            margin: 0 auto;
        }}

        .lumo-card {{
            position: relative;
            overflow: hidden;
            background: var(--lumo-surface);
            border: 1px solid var(--lumo-border);
            border-radius: 20px;
            padding: 1.45rem 1.5rem;
            min-height: 158px;
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            transform: translate3d(0, 0, 0);
            will-change: transform;
            transition: transform 0.34s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.28s ease,
                        background 0.28s ease,
                        box-shadow 0.34s cubic-bezier(0.22, 1, 0.36, 1);
        }}

        .lumo-card::after {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 45%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.06), transparent);
            transform: translate3d(-160%, 0, 0) skewX(-20deg);
            pointer-events: none;
        }}

        .lumo-card:hover {{
            transform: translate3d(0, -4px, 0) scale(1.008);
            border-color: var(--lumo-border-strong);
            background: var(--lumo-surface-hover);
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.22);
        }}

        .lumo-card:hover::after {{
            animation: lumoSheen 0.85s cubic-bezier(0.22, 1, 0.36, 1);
        }}

        .lumo-step-num {{
            width: 30px;
            height: 30px;
            border-radius: 999px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: var(--lumo-pill-bg);
            color: var(--lumo-pill-text);
            border: 1px solid var(--lumo-border-strong);
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.8rem;
        }}

        .lumo-card-title {{
            font-size: 1.03rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: var(--lumo-text);
            margin-bottom: 0.4rem;
        }}

        .lumo-card-desc {{
            font-size: 0.9rem;
            line-height: 1.55;
            color: var(--lumo-muted);
        }}

        .lumo-card-desc code {{
            background: var(--lumo-pill-bg);
            color: var(--lumo-pill-text);
            padding: 2px 6px;
            border-radius: 6px;
            font-size: 0.82rem;
        }}

        .lumo-metric {{
            background: var(--lumo-surface);
            border: 1px solid var(--lumo-border);
            border-radius: 18px;
            padding: 1.15rem 1.1rem;
            min-height: 112px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 5px;
            text-align: center;
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            transform: translate3d(0, 0, 0);
            transition: transform 0.3s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease;
        }}

        .lumo-metric:hover {{
            transform: translate3d(0, -3px, 0);
            border-color: var(--lumo-border-strong);
        }}

        .lumo-metric-val {{
            font-size: 1.6rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.15;
            color: var(--lumo-text);
        }}

        .lumo-metric-lbl {{
            font-size: 0.79rem;
            line-height: 1.4;
            color: var(--lumo-muted);
        }}

        .lumo-skeleton {{
            border-radius: 14px;
            background: linear-gradient(90deg, {t['skel_a']} 25%, {t['skel_b']} 50%, {t['skel_a']} 75%);
            background-size: 840px 100%;
            animation: lumoShimmer 1.15s ease-in-out infinite;
        }}

        .lumo-brand-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.5rem 0 0.9rem 0;
        }}

        .lumo-brand {{
            font-size: 1.2rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--lumo-text);
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }}

        .lumo-brand span {{
            color: var(--lumo-accent);
        }}

        /* Smooth spring-physics buttons & inputs across ALL pages (explicit contrast!) */
        div.stButton > button,
        div.stDownloadButton > button,
        div.stFormSubmitButton > button {{
            border-radius: 999px !important;
            background: var(--lumo-btn-sec-bg) !important;
            color: var(--lumo-btn-sec-text) !important;
            border: 1px solid var(--lumo-border) !important;
            font-weight: 600 !important;
            padding: 0.56rem 1.3rem !important;
            transform: translate3d(0, 0, 0);
            will-change: transform;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.26s ease,
                        border-color 0.22s ease,
                        background 0.22s ease !important;
        }}

        div.stButton > button p,
        div.stDownloadButton > button p,
        div.stFormSubmitButton > button p {{
            color: var(--lumo-btn-sec-text) !important;
        }}

        div.stButton > button:hover,
        div.stDownloadButton > button:hover,
        div.stFormSubmitButton > button:hover {{
            transform: translate3d(0, -2px, 0) scale(1.012);
            border-color: var(--lumo-accent) !important;
            box-shadow: 0 10px 24px rgba(8, 102, 255, 0.14);
        }}

        div.stButton > button:active,
        div.stDownloadButton > button:active,
        div.stFormSubmitButton > button:active {{
            transform: translate3d(0, 0, 0) scale(0.975);
        }}

        div.stButton > button[kind="primary"],
        div.stFormSubmitButton > button[kind="primary"] {{
            background: linear-gradient(135deg, var(--lumo-accent), var(--lumo-accent-2)) !important;
            color: var(--lumo-accent-text) !important;
            border: none !important;
            box-shadow: 0 12px 28px rgba(8, 102, 255, 0.30) !important;
        }}

        div.stButton > button[kind="primary"] p,
        div.stFormSubmitButton > button[kind="primary"] p {{
            color: var(--lumo-accent-text) !important;
        }}

        div.stButton > button[kind="primary"]:hover,
        div.stFormSubmitButton > button[kind="primary"]:hover {{
            box-shadow: 0 16px 34px rgba(8, 102, 255, 0.42) !important;
        }}

        /* Explicit high-contrast overrides for Streamlit native widgets */
        h1, h2, h3, h4, h5, h6, p, li, label, span,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span,
        div[data-testid="stCaptionContainer"],
        div[data-testid="stCaptionContainer"] p {{
            color: var(--lumo-text) !important;
        }}

        div[data-testid="stCaptionContainer"] p {{
            color: var(--lumo-muted) !important;
        }}

        /* Sidebar radio labels & selected pill */
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label {{
            color: var(--lumo-text) !important;
            background: transparent;
            padding: 8px 12px !important;
            border-radius: 12px !important;
            margin-bottom: 2px !important;
            transition: background 0.2s ease, transform 0.2s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label p {{
            color: var(--lumo-text) !important;
            font-weight: 500 !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {{
            background: var(--lumo-pill-bg) !important;
            transform: translate3d(3px, 0, 0);
        }}

        /* Selectbox & text inputs */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {{
            background-color: var(--lumo-input-bg) !important;
            color: var(--lumo-text) !important;
            border: 1px solid var(--lumo-border) !important;
            border-radius: 12px !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input,
        div[data-baseweb="input"] input,
        div[data-baseweb="input"] textarea {{
            color: var(--lumo-text) !important;
            -webkit-text-fill-color: var(--lumo-text) !important;
        }}
        div[data-baseweb="select"] svg {{
            fill: var(--lumo-muted) !important;
        }}
        ul[data-baseweb="menu"] {{
            background-color: var(--lumo-surface-solid) !important;
            border: 1px solid var(--lumo-border) !important;
        }}
        ul[data-baseweb="menu"] li {{
            color: var(--lumo-text) !important;
        }}
        ul[data-baseweb="menu"] li:hover {{
            background-color: var(--lumo-pill-bg) !important;
        }}

        /* Chat input & sticky bottom bar */
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div,
        div[data-testid="stChatInput"] {{
            background: var(--lumo-bg) !important;
        }}
        div[data-testid="stChatInput"] > div {{
            background: var(--lumo-input-bg) !important;
            border: 1px solid var(--lumo-border) !important;
            border-radius: 16px !important;
            box-shadow: var(--lumo-shadow) !important;
        }}
        div[data-testid="stChatInput"] textarea {{
            color: var(--lumo-text) !important;
            -webkit-text-fill-color: var(--lumo-text) !important;
        }}
        div[data-testid="stChatInput"] button {{
            background: var(--lumo-accent) !important;
            color: #FFFFFF !important;
            border-radius: 12px !important;
        }}

        /* Inline code pills */
        code {{
            background: var(--lumo-code-bg) !important;
            color: var(--lumo-code-text) !important;
            padding: 2px 6px !important;
            border-radius: 6px !important;
            font-size: 0.84em !important;
        }}

        /* Expanders */
        div[data-testid="stExpander"],
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary {{
            border-radius: 16px !important;
            border: 1px solid var(--lumo-border) !important;
            background: var(--lumo-surface-solid) !important;
            color: var(--lumo-text) !important;
            transition: border-color 0.25s ease, transform 0.28s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        div[data-testid="stExpander"] details {{
            border: none !important;
        }}
        div[data-testid="stExpander"] summary p {{
            color: var(--lumo-text) !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stExpander"] summary svg {{
            fill: var(--lumo-text) !important;
        }}
        div[data-testid="stExpander"]:hover {{
            border-color: var(--lumo-border-strong) !important;
        }}

        div[data-testid="stChatMessage"] {{
            animation: lumoSlideIn 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
            background: var(--lumo-surface-solid) !important;
            border: 1px solid var(--lumo-border) !important;
            border-radius: 18px !important;
            padding: 1rem 1.15rem !important;
        }}

        div[data-testid="stForm"] {{
            background: var(--lumo-surface-solid) !important;
            border: 1px solid var(--lumo-border) !important;
            border-radius: 20px !important;
            padding: 1.35rem !important;
        }}

        div[data-testid="stVideo"] {{
            border-radius: 24px !important;
            overflow: hidden !important;
            border: 1px solid var(--lumo-border) !important;
            box-shadow: var(--lumo-shadow) !important;
            background: var(--lumo-surface-solid) !important;
        }}
        div[data-testid="stVideo"] video {{
            border-radius: 24px !important;
            display: block !important;
        }}

        /* Hide default Streamlit footer noise */
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}

        @media (prefers-reduced-motion: reduce) {{
            .stApp::before,
            .lumo-fade-up,
            .lumo-skeleton,
            .lumo-pill,
            div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] > div,
            div[data-testid="stChatMessage"] {{ animation: none !important; }}
            .lumo-card, .lumo-metric, div.stButton > button {{ transition: none !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_skeleton_loader(label: str = "Preparing workspace…") -> None:
    """Zero-CLS shimmer skeleton during smooth view transitions."""
    st.markdown(
        f"""
        <div class="lumo-fade-up" style="min-height: 360px; padding: 1.5rem 0;">
            <div class="lumo-skeleton" style="height: 28px; width: 220px; margin-bottom: 18px;"></div>
            <div class="lumo-skeleton" style="height: 110px; width: 100%; margin-bottom: 16px;"></div>
            <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:14px; margin-bottom:16px;">
                <div class="lumo-skeleton" style="height: 92px;"></div>
                <div class="lumo-skeleton" style="height: 92px;"></div>
                <div class="lumo-skeleton" style="height: 92px;"></div>
            </div>
            <div class="lumo-skeleton" style="height: 64px; width: 82%;"></div>
            <p style="color: var(--lumo-muted); font-size:0.86rem; margin-top:14px;">{label}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_theme_toggle(key: str) -> None:
    label = "☀️ Light" if st.session_state.theme == "dark" else "🌙 Dark"
    if st.button(label, key=key):
        st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
        st.toast(f"Switched to {st.session_state.theme.title()} mode", icon="🎨")
        st.rerun()


# ------------------------------------------------------------- landing page --

def render_landing() -> None:
    c_brand, c_spacer, c_theme = st.columns([3, 5, 1.4])
    with c_brand:
        st.markdown(
            f'<div class="lumo-brand"><span>✦</span> {config.AGENT_NAME} '
            f'<small style="color:var(--lumo-muted); font-weight:500;">· Support Copilot</small></div>',
            unsafe_allow_html=True,
        )
    with c_theme:
        render_theme_toggle("landing-theme-toggle")

    st.markdown(
        f"""
        <div class="lumo-hero lumo-fade-up">
            <div class="lumo-pill">✦ Meet {config.AGENT_NAME} · Durable Human-in-the-Loop Support</div>
            <h1>Customer support that thinks clearly and acts safely.</h1>
            <p>
                {config.AGENT_NAME} triages every request, checks real order and tracking state,
                grounds answers in policy citations, and pauses every refund for human approval
                before a single dollar moves.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, cta_col, _ = st.columns([2.2, 2.6, 2.2])
    with cta_col:
        if st.button(f"Launch {config.AGENT_NAME} Workspace  →", type="primary", use_container_width=True, key="launch-cta"):
            st.session_state.nav_skeleton = True
            st.session_state.page = "app"
            st.session_state.active_tab = "Support Chat"
            st.toast(f"Welcome to {config.AGENT_NAME}!", icon="✨")
            st.rerun()

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # Embedded 12s 60fps showcase video (native HTML5 for guaranteed autoplay + loop)
    video_b64 = get_showcase_video_b64()
    if video_b64:
        st.markdown(
            "<p style='text-align:center; font-size:0.86rem; font-weight:600; "
            "color:var(--lumo-muted); letter-spacing:0.06em; text-transform:uppercase; "
            "margin-bottom:0.65rem;'>See Lumo in Action · 12s Walkthrough</p>",
            unsafe_allow_html=True,
        )
        _, v_col, _ = st.columns([0.5, 9, 0.5])
        with v_col:
            st.markdown(
                f"""
                <div style="border-radius:24px; overflow:hidden; border:1px solid var(--lumo-border);
                            box-shadow:var(--lumo-shadow); background:var(--lumo-surface-solid);
                            line-height:0;">
                    <video autoplay muted loop playsinline preload="auto"
                           style="width:100%; height:auto; display:block; border-radius:24px;">
                        <source src="data:video/mp4;base64,{video_b64}" type="video/mp4" />
                    </video>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height: 1.6rem;'></div>", unsafe_allow_html=True)

    # Metrics band
    m1, m2, m3, m4 = st.columns(4)
    metrics = [
        ("5 Stages", "Triage → Solve → Approve → Review → Respond"),
        ("100%", "Refunds gated by human sign-off"),
        ("Zero-Leak", "Automatic PII redaction before send"),
        ("Always On", "Grounded policy citations on every reply"),
    ]
    for col, (val, lbl) in zip((m1, m2, m3, m4), metrics):
        col.markdown(
            f'<div class="lumo-metric lumo-fade-up lumo-delay-1">'
            f'<div class="lumo-metric-val">{val}</div>'
            f'<div class="lumo-metric-lbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 2.2rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        "<h3 style='text-align:center; letter-spacing:-0.02em; margin-bottom:1.1rem;'>How it works</h3>",
        unsafe_allow_html=True,
    )

    steps = [
        ("1", "Triage", "Classifies greetings, policy FAQs, order lookups, or escalations so every message takes the safest path."),
        ("2", "Tool & Policy Solver", "Reads only the active customer's order and tracking data, then retrieves policy passages with verifiable citation IDs."),
        ("3", "Approval Gate", "Sensitive actions like refunds create a durable draft and pause the workflow until a staff specialist approves or declines."),
        ("4", "Grounded Review", "Verifies claims and citations, redacts emails, phone numbers, and card digits, and persists an audit trail."),
    ]
    cols = st.columns(4)
    for col, (num, title, desc) in zip(cols, steps):
        col.markdown(
            f"""
            <div class="lumo-card lumo-fade-up lumo-delay-2">
                <div class="lumo-step-num">{num}</div>
                <div class="lumo-card-title">{title}</div>
                <div class="lumo-card-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 2rem;'></div>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    highlights = [
        ("Customer Experience", "Instant conversational help with asynchronous follow-ups when a specialist finalizes a request."),
        ("Staff Command Queue", "Full draft context, order summary, and citation trail for confident one-click approvals."),
        ("Built for Reliability", "Ownership checks, refund caps, duplicate-refund protection, and smooth fallback handling."),
    ]
    for col, (title, desc) in zip((b1, b2, b3), highlights):
        col.markdown(
            f'<div class="lumo-card lumo-fade-up lumo-delay-3" style="min-height:118px;">'
            f'<div class="lumo-card-title">{title}</div>'
            f'<div class="lumo-card-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------- workspace views

def check_for_updates() -> int:
    if not st.session_state.awaiting:
        return 0
    pending_threads = {p["thread_id"] for p in db.get_pending_approvals()}
    surfaced = 0
    still_waiting = []
    for item in st.session_state.awaiting:
        if item["thread_id"] in pending_threads:
            still_waiting.append(item)
            continue
        resp = db.latest_response_for_thread(item["thread_id"])
        if resp:
            st.session_state.messages.append({"role": "assistant", "content": "📬 " + resp["reply"]})
            surfaced += 1
        else:
            still_waiting.append(item)
    st.session_state.awaiting = still_waiting
    return surfaced


def render_customer_chat() -> None:
    st.markdown(f'<div class="lumo-fade-up">', unsafe_allow_html=True)
    st.subheader(f"💬 Chat with {config.AGENT_NAME}")
    st.caption("Ask about an order, delivery status, return policy, or lost package.")

    customers = list_customers()
    if not customers:
        st.error("No customer records are loaded yet. Please try refreshing the workspace.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    c_pick, c_reset = st.columns([3, 1.1])
    labels = [f"{cid} — {name}" for cid, name in customers]
    current_idx = 0
    if st.session_state.customer_id:
        for i, (cid, _) in enumerate(customers):
            if cid == st.session_state.customer_id:
                current_idx = i
                break
    with c_pick:
        idx = st.selectbox("Active customer", range(len(customers)), index=current_idx, format_func=lambda i: labels[i])
        new_id = customers[idx][0]
        if st.session_state.customer_id != new_id:
            st.session_state.customer_id = new_id
            new_thread()
    customer_id = st.session_state.customer_id
    with c_reset:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("↻ New chat", use_container_width=True):
            new_thread()
            st.toast("Started a fresh conversation.", icon="💬")
            st.rerun()

    # Quick demo scenario pills
    orders = orders_for(customer_id)
    if orders:
        with st.expander("📦 Active customer orders & quick prompts", expanded=False):
            suggest = {
                "lost": "My package {oid} never arrived, can I get a refund?",
                "in_transit": "Where is my order {oid}?",
                "delivered": "I want a refund on {oid}, I changed my mind.",
                "processing": "When will my order {oid} ship?",
            }
            for o in orders:
                col_a, col_b = st.columns([3, 1.4])
                col_a.markdown(
                    f"**{o['id']}** · {o['item']} · ${o['amount']:.2f} · `{o['status']}`"
                )
                sample = suggest.get(o["status"], "Tell me about order {oid}").format(oid=o["id"])
                if col_b.button("Try prompt", key=f"try-{o['id']}", use_container_width=True):
                    st.session_state.queued_prompt = sample
                    st.rerun()

    # Check async approvals resolved since last rerun
    surfaced = check_for_updates()
    if surfaced:
        st.toast(f"{surfaced} specialist update{'s' if surfaced > 1 else ''} arrived!", icon="📬")

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="lumo-card" style="min-height:110px; margin: 0.6rem 0 1rem 0;">
                <div class="lumo-card-title">Ready to help</div>
                <div class="lumo-card-desc">
                    Try asking: <em>"Where is my order?"</em>, <em>"My package never arrived"</em>,
                    or <em>"How long do refunds take?"</em>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if st.session_state.awaiting:
        n = len(st.session_state.awaiting)
        st.info(f"⏳ {n} request{'s' if n > 1 else ''} awaiting specialist review. You can keep chatting anytime.")
        if st.button("↻ Check for updates"):
            st.rerun()

    queued = st.session_state.queued_prompt
    st.session_state.queued_prompt = None
    prompt = queued or st.chat_input(f"Message {config.AGENT_NAME}…")

    if prompt is not None:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            st.error("Please enter a message before sending.")
        else:
            st.session_state.messages.append({"role": "user", "content": clean_prompt})
            try:
                with st.spinner(f"{config.AGENT_NAME} is checking order details & policy…"):
                    res = graph.run_turn(
                        clean_prompt,
                        customer_id,
                        st.session_state.thread_id,
                        app=app,
                        runtime_provider=st.session_state.provider_cfg,
                    )
                st.session_state.last_state = res.get("state", {})
                if res["status"] == "interrupted":
                    info = res["interrupt"]
                    ref = f"A-{info.get('approval_id')}"
                    ack = (
                        f"✅ Thanks — I've verified the details and sent a refund request "
                        f"to a specialist for approval (ref **{ref}**). You'll see the update here "
                        f"once it's reviewed."
                    )
                    st.session_state.messages.append({"role": "assistant", "content": ack})
                    st.session_state.awaiting.append({
                        "thread_id": st.session_state.thread_id,
                        "ref": ref,
                        "order_id": info.get("order_id"),
                        "amount": info.get("amount"),
                    })
                    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
                    st.toast(f"Queued {ref} for specialist approval.", icon="🛡️")
                else:
                    reply = res["state"].get("final_reply", "I'm happy to help — could you share a bit more detail?")
                    st.session_state.messages.append({"role": "assistant", "content": reply})
            except Exception:
                st.error("Something went wrong while processing that request. Please try again.")
            st.rerun()

    # Compact trace panel
    last = st.session_state.get("last_state") or {}
    if last.get("route"):
        with st.expander("🔎 Latest workflow trace", expanded=False):
            st.markdown(f"**Route:** `{last.get('route')}` — {last.get('triage_reason', '')}")
            for tc in last.get("tool_calls") or []:
                st.caption(f"• `{tc['name']}` {tc.get('args', {})}")
            if last.get("citations"):
                st.markdown("**Citations:** " + ", ".join(f"`{c}`" for c in last["citations"]))
            review = last.get("review") or {}
            if review:
                st.markdown(f"**Review:** {'✅ Approved' if review.get('approved') else '⚠️ Escalated'}")
    st.markdown("</div>", unsafe_allow_html=True)


def render_staff_queue() -> None:
    st.markdown('<div class="lumo-fade-up">', unsafe_allow_html=True)
    st.subheader("🧑‍💼 Staff Approval Queue")
    st.caption("Sensitive actions paused by Lumo. Every decision resumes the exact workflow safely.")

    pending = db.get_pending_approvals()
    if not pending:
        st.markdown(
            """
            <div class="lumo-card" style="min-height:110px;">
                <div class="lumo-card-title">Queue is clear</div>
                <div class="lumo-card-desc">No pending refund approvals right now.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f"**{len(pending)}** awaiting decision:")
        for p in pending:
            thread_id = p["thread_id"]
            payload = p["payload"]
            state = graph.peek_state(thread_id, app=app)
            cust_id = state.get("customer_id", "?")
            proposed = state.get("proposed_response", "")
            citations = state.get("citations", [])

            with st.container(border=True):
                st.markdown(
                    f"#### 💸 Refund ${float(payload.get('amount', 0)):.2f} — order `{payload.get('order_id')}`"
                )
                st.caption(
                    f"Customer: {customer_name(cust_id)} (`{cust_id}`) · Ref **A-{p['id']}** · Thread `{thread_id}`"
                )
                if proposed:
                    with st.expander("Draft reply for customer", expanded=True):
                        st.markdown(proposed)
                if citations:
                    st.caption("Grounded in: " + ", ".join(f"`{c}`" for c in citations))

                c1, c2, _ = st.columns([1.2, 1.2, 3])
                if c1.button("✅ Approve", key=f"ap-{p['id']}", type="primary", use_container_width=True):
                    with st.spinner("Issuing refund and finalizing reply…"):
                        graph.resume_turn(thread_id, approved=True, decided_by="staff", app=app)
                    st.toast(f"Approved A-{p['id']} — refund issued.", icon="✅")
                    st.rerun()
                if c2.button("✕ Reject", key=f"rj-{p['id']}", use_container_width=True):
                    with st.spinner("Declining and finalizing reply…"):
                        graph.resume_turn(thread_id, approved=False, decided_by="staff", app=app)
                    st.toast(f"Rejected A-{p['id']}.", icon="✕")
                    st.rerun()

    recent = db.get_recent_approvals(limit=6)
    if recent:
        with st.expander("🧾 Recent approval decisions", expanded=False):
            for r in recent:
                badge = "✅ Approved" if r["status"] == "approved" else "✕ Rejected"
                pl = r["payload"]
                st.caption(
                    f"{badge} · Ref **A-{r['id']}** · `{pl.get('order_id', '?')}` "
                    f"${float(pl.get('amount', 0)):.2f} · by `{r.get('decided_by') or 'staff'}`"
                )
    st.markdown("</div>", unsafe_allow_html=True)


def render_settings() -> None:
    """Universal API key vault — strictly confined to Settings (and About reference)."""
    st.markdown('<div class="lumo-fade-up">', unsafe_allow_html=True)
    st.subheader("⚙️ Settings · Universal Model Provider Hub")
    st.caption(
        "Connect any supported provider using your own key. Credentials stay hidden, "
        "are kept only in your active session memory, and are never echoed back in plaintext."
    )

    current_cfg = llm_providers.active_runtime_config(st.session_state.provider_cfg)
    if current_cfg.get("configured"):
        masked = llm_providers.mask_key(current_cfg.get("api_key"))
        st.success(
            f"Active provider: **{current_cfg['provider_label']}** · "
            f"Model: `{current_cfg['model']}` · Key: `{masked}`"
        )
    else:
        st.info("No external provider is currently connected. Lumo is running smoothly in local deterministic mode.")

    provider_ids = llm_providers.PROVIDER_ORDER
    default_pid = current_cfg.get("provider_id") or "openai"
    default_idx = provider_ids.index(default_pid) if default_pid in provider_ids else 0

    selected_pid = st.selectbox(
        "Choose provider",
        provider_ids,
        index=default_idx,
        format_func=lambda pid: llm_providers.PROVIDERS[pid].label,
    )
    spec = llm_providers.PROVIDERS[selected_pid]

    hint_html = re.sub(r"`([^`]+)`", r"<code>\1</code>", spec.key_format_hint)
    st.markdown(
        f"""
        <div class="lumo-card" style="min-height:92px; margin-bottom:1rem;">
            <div class="lumo-card-title">{spec.label} key format</div>
            <div class="lumo-card-desc">
                {hint_html}<br/>
                Default endpoint: <code>{spec.default_base_url}</code> ·
                Default model: <code>{spec.default_model}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("provider-settings-form", clear_on_submit=False):
        raw_key = st.text_input(
            f"{spec.label} API key",
            value="",
            type="password",
            placeholder=spec.key_placeholder,
            help="Hidden for security. Leave blank to keep existing environment variable if configured.",
        )
        base_url = st.text_input(
            "Base URL (optional — required for OpenLLM / custom endpoints)",
            value=st.session_state.provider_cfg.get("base_url", spec.default_base_url)
            if st.session_state.provider_cfg.get("provider_id") == selected_pid
            else spec.default_base_url,
            placeholder=spec.default_base_url,
        )
        model_name = st.text_input(
            "Model ID (optional override)",
            value=st.session_state.provider_cfg.get("model", spec.default_model)
            if st.session_state.provider_cfg.get("provider_id") == selected_pid
            else spec.default_model,
            placeholder=spec.default_model,
        )

        b_save, b_test, b_clear = st.columns([1.4, 1.4, 1.2])
        save_clicked = b_save.form_submit_button("Save provider", type="primary", use_container_width=True)
        test_clicked = b_test.form_submit_button("Test connection", use_container_width=True)
        clear_clicked = b_clear.form_submit_button("Clear", use_container_width=True)

    if clear_clicked:
        st.session_state.provider_cfg = {}
        st.toast("Cleared session provider settings.", icon="🧹")
        st.rerun()

    if save_clicked or test_clicked:
        effective_key = raw_key.strip() or llm_providers.get_env_key(selected_pid)
        detected = llm_providers.detect_provider_from_key(effective_key)
        if detected and detected != selected_pid and selected_pid != "openllm":
            st.error(
                f"That key looks like a **{llm_providers.PROVIDERS[detected].label}** key, "
                f"not **{spec.label}**. Please switch the provider dropdown or double-check the format."
            )
        else:
            ok, msg = llm_providers.validate_api_key(selected_pid, effective_key, base_url=base_url)
            if not ok:
                st.error(msg)
            elif save_clicked:
                st.session_state.provider_cfg = {
                    "provider_id": selected_pid,
                    "api_key": effective_key,
                    "base_url": base_url.strip() or spec.default_base_url,
                    "model": model_name.strip() or spec.default_model,
                }
                st.toast(f"Saved {spec.label} ({llm_providers.mask_key(effective_key)}).", icon="🔐")
                st.rerun()
            elif test_clicked:
                with st.spinner(f"Testing connection to {spec.label}…"):
                    t_ok, t_msg = llm_providers.test_connection(
                        selected_pid, effective_key, base_url=base_url, model=model_name
                    )
                if t_ok:
                    st.success(t_msg)
                    st.toast(t_msg, icon="✅")
                else:
                    st.error(t_msg)

    with st.expander("📋 Supported provider formats reference", expanded=True):
        rows = [
            f"- **{llm_providers.PROVIDERS[pid].label}** (`{llm_providers.PROVIDERS[pid].env_var}`): "
            f"{llm_providers.PROVIDERS[pid].key_format_hint}"
            for pid in llm_providers.PROVIDER_ORDER
        ]
        st.markdown("\n".join(rows))

    st.markdown("</div>", unsafe_allow_html=True)


def render_about() -> None:
    st.markdown('<div class="lumo-fade-up">', unsafe_allow_html=True)
    st.subheader(f"✦ About {config.AGENT_NAME}")
    st.markdown(
        f"""
        **{config.AGENT_NAME}** (v{config.AGENT_VERSION}) is a production-hardened,
        human-in-the-loop AI customer-support copilot built with **LangGraph**, **SQLite**,
        and a resilient policy retrieval layer.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="lumo-card" style="min-height:150px;">
                <div class="lumo-card-title">Security & Guardrails</div>
                <div class="lumo-card-desc">
                    • Customer ownership (IDOR) checks on every order/tracking call<br/>
                    • Refund cap validation & duplicate-refund prevention<br/>
                    • Durable human approval gate before any refund executes<br/>
                    • Automatic PII redaction (emails, phone numbers, card digits)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        retrieval_mode = "Chroma + Cross-Encoder" if rag.is_chroma_available() else "BM25 Policy Engine (Zero-Dep)"
        st.markdown(
            f"""
            <div class="lumo-card" style="min-height:150px;">
                <div class="lumo-card-title">Runtime Health</div>
                <div class="lumo-card-desc">
                    • Retrieval engine: <strong>{retrieval_mode}</strong><br/>
                    • Database: SQLite (WAL concurrency mode)<br/>
                    • Provider hub: Configure optional API keys in the <strong>Settings</strong> tab<br/>
                    • Tracing: {'LangSmith ON' if config.setup_tracing() else 'Local trace panel'}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.2rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### 🧪 Demo Dataset for Testing")
    d1, d2 = st.columns(2)
    if DEMO_ORDERS_CSV.exists():
        d1.download_button(
            "Download demo_orders.csv",
            data=DEMO_ORDERS_CSV.read_bytes(),
            file_name="demo_orders.csv",
            mime="text/csv",
            use_container_width=True,
        )
    if DEMO_TICKETS_JSON.exists():
        d2.download_button(
            "Download demo_tickets.json",
            data=DEMO_TICKETS_JSON.read_bytes(),
            file_name="demo_tickets.json",
            mime="application/json",
            use_container_width=True,
        )

    tickets = load_demo_tickets()
    if tickets:
        with st.expander("Preview demo test scenarios", expanded=True):
            for t in tickets:
                col_a, col_b = st.columns([3.5, 1.2])
                col_a.markdown(
                    f"**{t['id']} — {t['scenario']}** (`{t['customer_id']}`)<br/>"
                    f"<span style='color:var(--lumo-muted); font-size:0.88rem;'>\"{t['message']}\"</span>",
                    unsafe_allow_html=True,
                )
                if col_b.button("Run in chat", key=f"demo-{t['id']}", use_container_width=True):
                    st.session_state.customer_id = t["customer_id"]
                    new_thread()
                    st.session_state.queued_prompt = t["message"]
                    st.session_state.active_tab = "Support Chat"
                    st.toast(f"Loaded {t['id']} into chat.", icon="🧪")
                    st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def render_app() -> None:
    if st.session_state.nav_skeleton:
        st.session_state.nav_skeleton = False
        placeholder = st.empty()
        with placeholder.container():
            render_skeleton_loader(f"Opening {config.AGENT_NAME} workspace…")
        time.sleep(0.28)
        placeholder.empty()

    with st.sidebar:
        st.markdown(f'<div class="lumo-brand"><span>✦</span> {config.AGENT_NAME}</div>', unsafe_allow_html=True)
        st.caption(config.AGENT_TAGLINE)
        if st.button("← Back to Overview", use_container_width=True):
            st.session_state.page = "landing"
            st.rerun()
        st.divider()

        pending_count = len(db.get_pending_approvals())
        nav_options = ["Support Chat", "Staff Queue", "Settings", "About"]
        nav_labels = {
            "Support Chat": "💬 Support Chat",
            "Staff Queue": f"🧑‍💼 Staff Queue ({pending_count})" if pending_count else "🧑‍💼 Staff Queue",
            "Settings": "⚙️ Settings",
            "About": "✦ About & Demo Data",
        }
        cur_idx = nav_options.index(st.session_state.active_tab) if st.session_state.active_tab in nav_options else 0
        chosen = st.radio(
            "Navigation",
            nav_options,
            index=cur_idx,
            format_func=lambda x: nav_labels[x],
            label_visibility="collapsed",
        )
        if chosen != st.session_state.active_tab:
            st.session_state.active_tab = chosen
            st.rerun()

        if pending_count:
            st.warning(f"🔔 {pending_count} approval{'s' if pending_count > 1 else ''} waiting")

        st.divider()
        render_theme_toggle("sidebar-theme-toggle")

    tab = st.session_state.active_tab
    if tab == "Support Chat":
        render_customer_chat()
    elif tab == "Staff Queue":
        render_staff_queue()
    elif tab == "Settings":
        render_settings()
    else:
        render_about()


# ------------------------------------------------------------- entrypoint ----

inject_theme_css(st.session_state.theme)

if st.session_state.page == "landing":
    render_landing()
else:
    render_app()
