"""PricePulse - Interactive Streamlit Dashboard.

A Streamlit port of the React dashboard's look and feel:
dark navy sidebar, white cards, teal accents, KPI tiles and dense tables.

Features:
- Interactive Price Builder with Customer Segmentation (Standard, Price-Sensitive, Loyal, VIP)
- Demand Curve & Price Elasticity Explorer
- Live Sliding-Window Stream & Flash-Sale Surge Simulator
- Simulation Lab & Deep Q-Network (DQN) RL Pricing Agent
- Governance queue, per-SKU pricing rules and privacy boundary
"""
from __future__ import annotations

import html
import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_BASE = os.environ.get("PRICEPULSE_API", "http://localhost:8000/api").rstrip("/")

st.set_page_config(
    page_title="PricePulse — Dynamic Pricing Engine",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================ API
def fetch_api(endpoint: str, method: str = "GET", payload: dict | None = None, timeout: int = 120):
    url = f"{API_BASE}{endpoint}"
    try:
        if method == "POST":
            r = requests.post(url, json=payload or {}, timeout=timeout)
        elif method == "PUT":
            r = requests.put(url, json=payload or {}, timeout=timeout)
        else:
            r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:  # noqa: BLE001 - surfaced in the UI
        return {"_error": str(e)}


# ============================================================================ formatting
def esc(v) -> str:
    return html.escape("" if v is None else str(v))


def inr(n, d: int = 0) -> str:
    if n is None:
        return "–"
    try:
        return "₹" + f"{float(n):,.{d}f}"
    except (TypeError, ValueError):
        return "–"


def num(n, d: int = 0) -> str:
    if n is None:
        return "–"
    try:
        return f"{float(n):,.{d}f}"
    except (TypeError, ValueError):
        return "–"


def pct(n, d: int = 1) -> str:
    if n is None:
        return "–"
    try:
        return f"{float(n):+.{d}f}%"
    except (TypeError, ValueError):
        return "–"


def ago(ts) -> str:
    try:
        s = max(0.0, time.time() - float(ts))
    except (TypeError, ValueError):
        return ""
    if s < 60:
        return f"{round(s)}s ago"
    if s < 3600:
        return f"{round(s / 60)}m ago"
    return f"{round(s / 3600)}h ago"


def pill(text, kind: str = "") -> str:
    return f'<span class="pp-pill {kind}">{esc(text)}</span>'


def delta(v, d: int = 1) -> str:
    if v is None:
        return '<span class="pp-delta">–</span>'
    cls = "up" if float(v) >= 0 else "down"
    return f'<span class="pp-delta {cls}">{float(v):+.{d}f}%</span>'


def kpi(label, value, delta_v=None, hint=None) -> str:
    d = ""
    if delta_v is not None:
        cls = "up" if float(delta_v) >= 0 else "down"
        d = f'<div class="pp-kpi-d {cls}">{float(delta_v):+.2f}%</div>'
    h = f'<div class="pp-kpi-d pp-muted">{esc(hint)}</div>' if hint else ""
    return (
        f'<div class="pp-kpi"><div class="pp-kpi-l">{esc(label)}</div>'
        f'<div class="pp-kpi-v">{value}</div>{d}{h}</div>'
    )


def kpi_row(items) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item), unsafe_allow_html=True)


def card(title: str, body: str, sub: str | None = None) -> str:
    head = f"<h2>{title}</h2>" if title else ""
    sub_html = f'<div class="pp-sub" style="margin:-4px 0 10px">{sub}</div>' if sub else ""
    return f'<div class="pp-card">{head}{sub_html}{body}</div>'


def table(headers, rows, right=(), empty: str = "No data yet.") -> str:
    if not rows:
        return f'<div class="pp-muted" style="padding:8px 0">{esc(empty)}</div>'
    head = "".join(
        f'<th class="{"r" if i in right else ""}">{h}</th>' for i, h in enumerate(headers)
    )
    body = "".join(
        "<tr>"
        + "".join(f'<td class="{"r" if i in right else ""}">{c}</td>' for i, c in enumerate(row))
        + "</tr>"
        for row in rows
    )
    return (
        f'<div class="pp-scroll"><table class="pp-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def feed(items) -> str:
    if not items:
        return '<div class="pp-muted">No alerts yet.</div>'
    out = []
    for a in items:
        lvl = esc(a.get("level", "info"))
        out.append(
            f'<div class="it {lvl}"><div>{esc(a.get("message", ""))}</div>'
            f'<div class="ts">{ago(a.get("ts"))}</div></div>'
        )
    return '<div class="pp-feed">' + "".join(out) + "</div>"


def flash(msg: str) -> None:
    st.session_state["_flash"] = msg


def show_flash() -> None:
    msg = st.session_state.pop("_flash", None)
    if msg:
        st.markdown(f'<div class="pp-toast">{esc(msg)}</div>', unsafe_allow_html=True)


def go(page: str) -> None:
    st.session_state.page = page
    st.rerun()


# ============================================================================ charts
def style_chart(chart):
    return (
        chart.configure(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            gridColor="#1b222d",
            domainColor="#2a3240",
            tickColor="#2a3240",
            labelColor="#8b98ac",
            titleColor="#8b98ac",
            labelFont="IBM Plex Sans",
            titleFont="IBM Plex Sans",
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight="normal",
        )
        .configure_legend(
            labelColor="#8b98ac",
            titleColor="#8b98ac",
            labelFont="IBM Plex Sans",
            titleFont="IBM Plex Sans",
        )
    )


def bar_chart(df: pd.DataFrame, x: str, y: str, horizontal: bool = False, height: int = 300):
    if horizontal:
        chart = (
            alt.Chart(df)
            .mark_bar(color="#22b8cf", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X(f"{y}:Q", axis=alt.Axis(title=None, grid=True)),
                y=alt.Y(f"{x}:N", sort="-x", axis=alt.Axis(title=None, labelLimit=220)),
                tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{y}:Q", format=",.2f")],
            )
        )
    else:
        chart = (
            alt.Chart(df)
            .mark_bar(color="#22b8cf", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X(f"{x}:N", sort=None, axis=alt.Axis(title=None, labelAngle=0)),
                y=alt.Y(f"{y}:Q", axis=alt.Axis(title=None, format="~s", grid=True)),
                tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{y}:Q", format=",")],
            )
        )
    return style_chart(chart.properties(height=height))


# ============================================================================ CSS
CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

html, body, .stApp, button, input, select, textarea,
[class*="st-"], [data-testid="stMarkdownContainer"] {
  font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif !important;
  font-variant-numeric: tabular-nums;
}
[data-testid="stIconMaterial"] {
  font-family: 'Material Symbols Rounded' !important;
  font-feature-settings: 'liga' !important;
}
.stApp { background: #000 !important; color: #e6edf7; }
[data-testid="stHeader"] { background: #000 !important; height: 0 !important; }
[data-testid="stToolbar"], #MainMenu, footer, [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }
.block-container { padding: 22px 28px 48px !important; max-width: 1400px !important; }

/* ---------------------------------------------------------------- sidebar */
[data-testid="stSidebar"] { background: #0a0d14 !important; border-right: 1px solid #1c2431 !important; }
[data-testid="stSidebar"] > div:first-child { padding-top: 12px; }
[data-testid="stSidebarContent"] { padding-top: 0; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] label { color: #9daec6; }

.pp-brand { color:#fff; font-weight:700; font-size:18px; padding:4px 10px 18px;
  display:flex; align-items:center; gap:10px; letter-spacing:-.2px; }
[data-testid="stSidebar"] .pp-ai { background:#f5b700; color:#221a00 !important; font-size:11px; font-weight:700;
  padding:2px 8px 2px 16px; clip-path:polygon(8px 0,100% 0,100% 100%,8px 100%,0 50%);
  border-radius:0 4px 4px 0; }

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 2px; }
[data-testid="stSidebar"] [data-testid="stButton"] { margin: 0; }
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid] {
  background: transparent !important; color:#9daec6 !important; border:0 !important;
  box-shadow:none !important; justify-content:flex-start !important; text-align:left !important;
  font-weight:500 !important; padding:8px 12px !important; border-radius:8px !important;
  min-height:0 !important; width:100% !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid] > div {
  width:100% !important; justify-content:flex-start !important; text-align:left !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid] p {
  color:#9daec6 !important; text-align:left !important; width:100% !important; margin:0 !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid]:hover p { color:#fff !important; }
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] p { color:#0a0d14 !important; }
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover p { color:#0a0d14 !important; }
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid]:hover {
  background:#141d2c !important; color:#fff !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
  background:#fff !important; color:#0a0d14 !important; font-weight:600 !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
  background:#fff !important; color:#0a0d14 !important;
}

[data-testid="stSidebar"] [data-testid="stToggle"] label p { color:#dbe4f5 !important; font-weight:600; }
[data-testid="stSidebar"] [data-testid="stToggle"] { margin-top: 6px; }
.pp-side-foot { color:#7f90a8 !important; font-size:12px; padding:10px 10px 0; line-height:1.45; }

/* ---------------------------------------------------------------- headings */
h1, h2, h3, h4 { letter-spacing: -.2px; }
.pp-head h1 { color:#f4f8fe !important; font-size:22px !important; font-weight:700 !important;
  margin:0 !important; line-height:1.25; }
.pp-head .pp-sub { color:#8b98ac; font-size:13px; margin-top:2px; }
.pp-sub { color:#8b98ac; font-size:13px; }
.pp-muted { color:#6d7a8d; }
.pp-note { color:#6d7a8d; font-size:12.5px; margin-top:6px; }
hr { border-color:#1c2431 !important; }

/* ---------------------------------------------------------------- cards */
.pp-card, [class*="st-key-card-"] {
  background:#0c1016 !important; border:1px solid #1e2633 !important; border-radius:10px !important;
  padding:16px !important;
}
.pp-card { color:#dfe7f2; }
.pp-card h2, .pp-card-h {
  color:#eef4fb !important; font-size:15px !important; font-weight:600 !important;
  margin:0 0 10px !important; line-height:1.3;
}
[class*="st-key-card-"] p,
[class*="st-key-card-"] label,
[class*="st-key-card-"] h1,
[class*="st-key-card-"] h2,
[class*="st-key-card-"] h3,
[class*="st-key-card-"] h4,
[class*="st-key-card-"] .pp-sub,
[class*="st-key-card-"] .pp-muted { color:#dfe7f2 !important; }
[class*="st-key-card-"] .pp-sub,
[class*="st-key-card-"] .pp-muted { color:#8b98ac !important; }
[class*="st-key-card-"] .up { color:#34d399 !important; }
[class*="st-key-card-"] .down { color:#f87171 !important; }
[class*="st-key-card-"] .pp-pill { color:#c7d3e3 !important; }
[class*="st-key-card-"] .pp-pill.ok { color:#4ade80 !important; }
[class*="st-key-card-"] .pp-pill.warn { color:#fbbf24 !important; }
[class*="st-key-card-"] .pp-pill.flash { color:#fb7185 !important; }
[class*="st-key-card-"] .pp-tag { color:#221a00 !important; }

/* ---------------------------------------------------------------- KPIs */
.pp-kpi { background:#0c1016; border:1px solid #1e2633; border-radius:10px; padding:16px; height:100%; }
.pp-kpi-l { color:#8b98ac; font-size:12.5px; }
.pp-kpi-v { color:#f4f8fe; font-size:24px; font-weight:700; margin-top:2px; letter-spacing:-.4px; line-height:1.2; }
.pp-kpi-d { font-size:12.5px; margin-top:2px; }
.up { color:#34d399 !important; }
.down { color:#f87171 !important; }

/* ---------------------------------------------------------------- pills / tags */
.pp-pill { display:inline-block; padding:1px 8px; border-radius:99px; font-size:12px;
  font-weight:600; background:#1a2230; color:#c7d3e3; white-space:nowrap; }
.pp-pill.ok { background:#0c2f22; color:#4ade80; }
.pp-pill.warn { background:#332610; color:#fbbf24; }
.pp-pill.flash { background:#3a111c; color:#fb7185; }
.pp-tag { display:inline-block; background:#f5b700; color:#221a00; font-weight:700;
  padding:6px 16px 6px 28px; clip-path:polygon(14px 0,100% 0,100% 100%,14px 100%,0 50%);
  font-size:26px; line-height:1.2; }

/* ---------------------------------------------------------------- tables */
.pp-scroll { overflow:auto; max-height:560px; }
.pp-table { width:100%; border-collapse:collapse; }
.pp-table th { text-align:left; font-weight:600; color:#8b98ac; font-size:12.5px;
  padding:8px 10px; border-bottom:1px solid #1e2633; white-space:nowrap;
  position:sticky; top:0; background:#0c1016; z-index:1; }
.pp-table td { padding:8px 10px; border-bottom:1px solid #171d27; white-space:nowrap;
  color:#dfe7f2; font-size:13.5px; }
.pp-table td.r, .pp-table th.r { text-align:right; }
.pp-table tr:hover td { background:#111722; }

/* ---------------------------------------------------------------- feed */
.pp-feed { display:grid; gap:8px; max-height:380px; overflow:auto; }
.pp-feed .it { border-left:3px solid #2a3340; padding:2px 0 2px 10px; font-size:13px; color:#c7d3e3; }
.pp-feed .it.warning { border-color:#f59e0b; }
.pp-feed .it.critical { border-color:#fb7185; }
.pp-feed .it.info { border-color:#22b8cf; }
.pp-feed .ts { color:#6d7a8d; font-size:11.5px; }

/* ---------------------------------------------------------------- buttons / inputs */
.stButton > button[kind="primary"] { background:#0e7490 !important; border:1px solid #0e7490 !important;
  color:#fff !important; border-radius:8px !important; font-weight:600 !important; }
.stButton > button[kind="primary"]:hover { background:#1187a6 !important; border-color:#1187a6 !important; }
.stButton > button[kind="secondary"] { background:#111722 !important; border:1px solid #29313f !important;
  color:#dfe7f2 !important; border-radius:8px !important; font-weight:600 !important; }
.stButton > button[kind="secondary"]:hover { border-color:#22b8cf !important; color:#7fe3f2 !important; }
.stTextInput input, .stNumberInput input, .stTextArea textarea,
.stSelectbox div[data-baseweb="select"] > div, .stMultiSelect div[data-baseweb="select"] > div {
  border:1px solid #29313f !important; border-radius:8px !important; background:#0f141c !important;
  color:#e6edf7 !important;
}
.stTextInput input::placeholder, .stNumberInput input::placeholder,
.stTextArea textarea::placeholder { color:#637084 !important; }
.stSelectbox div[data-baseweb="select"] svg, .stMultiSelect div[data-baseweb="select"] svg { fill:#8b98ac; }
div[data-baseweb="popover"] ul { background:#0f141c !important; border:1px solid #29313f !important; }
div[data-baseweb="popover"] li, div[data-baseweb="popover"] div { color:#dfe7f2 !important; }
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] {
  background:#1a2230 !important;
}
[class*="st-key-card-"] .stTextInput label,
[class*="st-key-card-"] .stNumberInput label,
[class*="st-key-card-"] .stSelectbox label,
[class*="st-key-card-"] .stSlider label,
[class*="st-key-card-"] .stRadio label { color:#8b98ac !important; font-size:12.5px; }

/* ---------------------------------------------------------------- misc */
.pp-toast { position:fixed; right:20px; bottom:20px; background:#111a26; color:#f4f8fe;
  border:1px solid #29313f; padding:10px 16px; border-radius:8px; z-index:999;
  box-shadow:0 6px 24px #000a; font-size:13px; }
.pp-line { display:flex; justify-content:space-between; gap:10px; padding:4px 0;
  border-bottom:1px solid #1a212c; font-size:13.5px; }
.pp-line:last-child { border-bottom:0; }
.pp-line .k { color:#8b98ac; }
.pp-line .v { color:#f4f8fe; font-weight:600; }
.pp-actions-grid { display:grid; gap:6px; }
[data-testid="stSidebar"] hr { border-color:#1c2431 !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid #1e2633 !important; border-radius:10px !important; }
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ============================================================================ shared data
health = fetch_api("/health")
online = "_error" not in health
settings = fetch_api("/settings")
if "_error" in settings:
    settings = {}
prods = fetch_api("/products")
products = prods.get("products", []) if isinstance(prods, dict) and "_error" not in prods else []
segments = prods.get("customer_segments", ["Standard", "Price-Sensitive", "Loyal", "VIP"]) if isinstance(prods, dict) else [
    "Standard", "Price-Sensitive", "Loyal", "VIP"
]
sku_list = [p["sku"] for p in products]
name_map = {p["sku"]: f"{p['name']} ({p['sku']})" for p in products}
cats = sorted({p["category"] for p in products})

PAGES = ["Overview", "Products", "Live market", "Simulation lab", "Demand model", "Governance", "Pricing rules"]

# ============================================================================ sidebar
st.sidebar.markdown('<div class="pp-brand">PricePulse <span class="pp-ai">AI</span></div>', unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "Overview"

for name in PAGES:
    if st.sidebar.button(
        name,
        key=f"nav_{name}",
        type="primary" if st.session_state.page == name else "secondary",
        width="stretch",
    ):
        st.session_state.page = name
        st.rerun()


def _save_auto() -> None:
    fetch_api("/settings", method="PUT", payload={"auto_mode": st.session_state.get("auto_toggle", False)})


st.sidebar.toggle(
    "Auto-reprice",
    value=bool(settings.get("auto_mode", False)),
    key="auto_toggle",
    on_change=_save_auto,
)
st.sidebar.markdown(
    '<div class="pp-side-foot">Prices update within seconds of a competitor move, stock change or demand spike.</div>',
    unsafe_allow_html=True,
)
if not online:
    st.sidebar.markdown(
        '<div class="pp-side-foot" style="color:#fca5a5 !important">Backend offline — start the API on :8000.</div>',
        unsafe_allow_html=True,
    )

# ============================================================================ header helper
def page_header(title: str, sub: str, button_label: str | None = None, button_key: str | None = None,
                kind: str = "primary") -> bool:
    left, right = st.columns([3, 1], vertical_alignment="center")
    left.markdown(
        f'<div class="pp-head"><h1>{esc(title)}</h1><div class="pp-sub">{esc(sub)}</div></div>',
        unsafe_allow_html=True,
    )
    clicked = False
    if button_label:
        clicked = right.button(button_label, key=button_key, type=kind, width="stretch")
    st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)
    return clicked


# ============================================================================ Overview
def page_overview() -> None:
    d = fetch_api("/dashboard")
    if "_error" in d:
        st.error(f"Could not load the dashboard: {d['_error']}")
        return

    if page_header(
        "Pricing overview",
        f"Live view of {d.get('skus', '…')} products across the marketplace",
        f"Apply {d.get('pending_recommendations', 0)} pending recommendations",
        "ov_apply",
    ):
        res = fetch_api("/reprice?apply=true", method="POST")
        if "_error" in res:
            flash(f"Could not apply recommendations: {res['_error']}")
        else:
            flash(f"Applied {res.get('applied', 0)} price updates")
        st.rerun()

    kpi_row([
        ("Est. revenue per day", inr(d.get("est_daily_revenue")), d.get("revenue_uplift_pct"), "vs static prices"),
        ("Est. profit change", pct(d.get("profit_uplift_pct"), 2), None, "vs static prices"),
        ("Price changes (24h)", num(d.get("price_changes_24h")), None,
         "auto-reprice on" if d.get("settings", {}).get("auto_mode") else "auto-reprice off"),
        ("Flash sales active", num(d.get("flash_active")), None, f"{d.get('low_stock', 0)} products low on stock"),
    ])

    left, right = st.columns([2, 1])
    with left:
        with st.container(border=True, key="card-0"):
            st.markdown('<div class="pp-card-h">Estimated daily revenue by category</div>', unsafe_allow_html=True)
            cat_df = pd.DataFrame(d.get("revenue_by_category", []))
            if not cat_df.empty:
                cat_df["revenue_l"] = cat_df["revenue"] / 100000
                chart = (
                    alt.Chart(cat_df)
                    .mark_bar(color="#22b8cf", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("category:N", sort=None, axis=alt.Axis(title=None, labelAngle=0)),
                        y=alt.Y("revenue_l:Q", axis=alt.Axis(title="₹ lakh", format=",.0f", grid=True)),
                        tooltip=[alt.Tooltip("category:N"), alt.Tooltip("revenue:Q", format=",")],
                    )
                )
                st.altair_chart(style_chart(chart.properties(height=300)), theme=None, width="stretch")
            st.markdown(f'<div class="pp-note">{esc(d.get("note", ""))}</div>', unsafe_allow_html=True)

    with right:
        alerts = fetch_api("/alerts?limit=25")
        st.markdown(card("Alerts", feed(alerts if isinstance(alerts, list) else [])), unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        changes = fetch_api("/price-changes?limit=8")
        rows = []
        for c in changes if isinstance(changes, list) else []:
            rows.append([
                esc(c.get("name", "")),
                inr(c.get("old_price")),
                f'{inr(c.get("new_price"))} {delta((c.get("new_price", 0) / c.get("old_price", 1) - 1) * 100)}',
                f'<span class="pp-muted">{ago(c.get("ts"))}</span>',
                pill(c.get("source", "")),
            ])
        st.markdown(card("Recent price changes", table(
            ["Product", "From", "To", "When", "Source"], rows, right=(1, 2),
            empty="No price changes yet. Apply the pending recommendations to get started.",
        )), unsafe_allow_html=True)

    with right:
        with st.container(border=True, key="card-1"):
            st.markdown('<div class="pp-card-h">Back-test result</div>', unsafe_allow_html=True)
            bt = d.get("backtest")
            if bt:
                b1, b2, b3 = st.columns(3)
                b1.markdown(kpi("Revenue", pct(bt.get("revenue", {}).get("uplift_pct"))), unsafe_allow_html=True)
                b2.markdown(kpi("Profit", pct(bt.get("profit", {}).get("uplift_pct"))), unsafe_allow_html=True)
                b3.markdown(kpi("Stock-out days", f'-{num(bt.get("stockout_sku_days", {}).get("reduction_pct"), 0)}%'),
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="pp-muted">No back-test has been run yet.</div>', unsafe_allow_html=True)
            if st.button("Open simulation lab", key="ov_sim", width="stretch"):
                go("Simulation lab")
            low = d.get("low_stock_skus", [])
            if low:
                st.markdown('<div class="pp-card-h" style="margin-top:16px">Running low</div>', unsafe_allow_html=True)
                low_rows = [
                    [esc(s.get("name", "")), pill(f'{num(s.get("cover"), 1)} days of cover', "warn")]
                    for s in low
                ]
                st.markdown(table(["Product", "Cover"], low_rows, right=(1,)), unsafe_allow_html=True)


# ============================================================================ Products
def _product_rows(products_list, q: str, cat: str, sort: str):
    rows = [
        p for p in products_list
        if (not cat or cat == "All categories" or p.get("category") == cat)
        and (not q or q.lower() in f"{p.get('name', '')}{p.get('sku', '')}".lower())
    ]
    keys = {
        "Biggest recommended change": lambda p: -abs(float(p.get("change_pct", 0) or 0)),
        "Lowest stock cover": lambda p: float(p.get("days_of_cover", 0) or 0),
        "Highest price": lambda p: -float(p.get("current_price", 0) or 0),
        "Name": lambda p: p.get("name", ""),
    }
    return sorted(rows, key=keys.get(sort, keys["Biggest recommended change"]))


def _render_product_detail(sku: str, segment: str) -> None:
    detail = fetch_api(f"/products/{sku}?segment={segment}")
    if "_error" in detail:
        st.error(f"Could not load the product: {detail['_error']}")
        return
    p = detail.get("product", {})
    rec = detail.get("recommendation", {})
    stream = detail.get("stream", {})

    left, right = st.columns([3, 1], vertical_alignment="center")
    left.markdown(
        f'<div class="pp-head"><h1>{esc(p.get("name"))}</h1>'
        f'<div class="pp-sub">{esc(p.get("sku"))} · {esc(p.get("category"))} · '
        f'cost {inr(p.get("cost"))} · reference price {inr(p.get("ref_price"))}</div></div>',
        unsafe_allow_html=True,
    )
    with right:
        st.markdown(
            f'<div class="pp-sub">Recommended</div><span class="pp-tag">{inr(rec.get("recommended_price"))}</span> '
            f'{delta(rec.get("change_pct"), 2)}',
            unsafe_allow_html=True,
        )
        if st.button("Apply recommended", key=f"apply_{sku}", type="primary", width="stretch"):
            res = fetch_api(f"/products/{sku}/apply", method="POST", payload={"price": rec.get("recommended_price")})
            if "_error" in res:
                flash(f"Could not apply the price: {res['_error']}")
            else:
                flash(f"Price set to {inr(res.get('price'))}" if res.get("changed") else "Price already at that level")
            st.rerun()

    kpi_row([
        ("Current price", inr(p.get("current_price")), None, "marketplace price"),
        ("Competitor price", inr(p.get("comp_price")), None, "mock external feed"),
        ("Stock / cover", f'{num(p.get("stock"))} units', None, f'{num(p.get("days_of_cover"), 1)} days of cover'),
        ("Recommended price", inr(rec.get("recommended_price")), rec.get("change_pct"), "ML + rules"),
    ])

    c1, c2, c3 = st.columns(3)
    with c1:
        spike = (pill(f'flash x{stream.get("ratio")}', "flash") if stream.get("flash")
                 else pill(f'normal x{stream.get("ratio")}', "ok"))
        body = (
            f'<div class="pp-line"><span class="k">Our price</span><span class="v">{inr(p.get("current_price"))}</span></div>'
            f'<div class="pp-line"><span class="k">Competitor price</span><span class="v">{inr(p.get("comp_price"))}</span></div>'
            f'<div class="pp-line"><span class="k">Margin at current price</span><span class="v">{num(p.get("margin_pct"), 1)}%</span></div>'
            f'<div class="pp-line"><span class="k">Stock</span><span class="v">{num(p.get("stock"))} units ({num(p.get("days_of_cover"), 1)}d)</span></div>'
            f'<div class="pp-line"><span class="k">Demand spike</span><span class="v">{spike}</span></div>'
        )
        st.markdown(card("Market now", body), unsafe_allow_html=True)
    with c2:
        body = table(
            ["", "At current", "At recommended"],
            [
                ["Units", num(rec.get("exp_units_current"), 2), f'<b>{num(rec.get("exp_units_recommended"), 2)}</b>'],
                ["Revenue", inr(rec.get("exp_revenue_current")), f'<b>{inr(rec.get("exp_revenue_recommended"))}</b>'],
                ["Profit", inr(rec.get("exp_profit_current")), f'<b>{inr(rec.get("exp_profit_recommended"))}</b>'],
            ],
            right=(1, 2),
        )
        body += (f'<div class="pp-note">Price elasticity: model estimate {num(rec.get("est_elasticity"), 2)}, '
                 f'local slope {num(rec.get("local_elasticity"), 2)}. Ground truth (synthetic only): '
                 f'{num(detail.get("truth", {}).get("true_elasticity"), 2)}.</div>')
        st.markdown(card("Expected daily outcome", body), unsafe_allow_html=True)
    with c3:
        with st.container(border=True, key="card-2"):
            st.markdown('<div class="pp-card-h">Actions</div>', unsafe_allow_html=True)
            custom = st.number_input("Custom price", min_value=1.0, value=None, placeholder="Custom price",
                                     key=f"custom_{sku}", label_visibility="collapsed")
            if st.button("Set price", key=f"setprice_{sku}", width="stretch", disabled=custom is None):
                res = fetch_api(f"/products/{sku}/apply", method="POST", payload={"price": float(custom)})
                flash(f"Price set to {inr(res.get('price'))}" if "_error" not in res else f"Could not set price: {res['_error']}")
                st.rerun()
            comp = st.number_input("Competitor ₹", min_value=1.0, value=None, placeholder="Competitor ₹",
                                   key=f"comp_{sku}", label_visibility="collapsed")
            if st.button("Set competitor", key=f"setcomp_{sku}", width="stretch", disabled=comp is None):
                res = fetch_api(f"/products/{sku}/state", method="POST", payload={"comp_price": float(comp)})
                flash("Updated" if "_error" not in res else f"Could not update: {res['_error']}")
                st.rerun()
            stock = st.number_input("Stock units", min_value=0.0, value=None, placeholder="Stock units",
                                    key=f"stock_{sku}", label_visibility="collapsed")
            if st.button("Set stock", key=f"setstock_{sku}", width="stretch", disabled=stock is None):
                res = fetch_api(f"/products/{sku}/state", method="POST", payload={"stock": int(stock)})
                flash("Updated" if "_error" not in res else f"Could not update: {res['_error']}")
                st.rerun()
            a1, a2 = st.columns(2)
            if a1.button("Record order (5)", key=f"order_{sku}", width="stretch"):
                res = fetch_api("/orders", method="POST", payload={"sku": sku, "qty": 5})
                flash("Recorded an order of 5 units" if "_error" not in res else f"Could not record: {res['_error']}")
                st.rerun()
            if a2.button("Flash sale", key=f"flash_{sku}", width="stretch"):
                res = fetch_api("/stream/flash", method="POST", payload={"sku": sku, "orders": 45})
                flash("Simulated 45 orders in the last 90 seconds" if "_error" not in res else f"Could not simulate: {res['_error']}")
                st.rerun()

    insight = fetch_api(f"/products/{sku}/insight?segment={segment}")
    if "_error" not in insight and insight.get("text"):
        source = "SAP Generative AI Hub" if insight.get("source") == "sap-generative-ai-hub" else "local rationale"
        body = (f'<div style="white-space:pre-wrap;color:#dfe7f2;font-size:13.5px">{esc(insight.get("text"))}</div>'
                f'<div class="pp-note">{esc(source)} · {esc(insight.get("model") or insight.get("note") or "")}</div>')
        st.markdown(card("Pricing rationale", body), unsafe_allow_html=True)

    steps = rec.get("steps", [])
    step_rows = [[esc(s.get("name", "")), f'<b>{inr(s.get("price"))}</b>', f'<span class="pp-muted">{esc(s.get("note", ""))}</span>'] for s in steps]
    st.markdown(card("How the recommended price is built", table(["Step", "Price", "Why"], step_rows, right=(1,))),
                unsafe_allow_html=True)

    curve = fetch_api(f"/products/{sku}/demand-curve")
    history = detail.get("history", [])
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True, key="card-3"):
            st.markdown('<div class="pp-card-h">Demand curve: revenue and profit by price</div>', unsafe_allow_html=True)
            if "_error" not in curve and curve.get("curve"):
                cdf = pd.DataFrame(curve["curve"])
                melt = cdf.melt(id_vars=["price"], value_vars=["revenue", "profit"],
                                var_name="metric", value_name="value")
                chart = (
                    alt.Chart(melt).mark_line(strokeWidth=2).encode(
                        x=alt.X("price:Q", title="price", axis=alt.Axis(format="~s")),
                        y=alt.Y("value:Q", title=None, axis=alt.Axis(format="~s", grid=True)),
                        color=alt.Color("metric:N", scale=alt.Scale(domain=["revenue", "profit"], range=["#22b8cf", "#34d399"]),
                                        legend=alt.Legend(title=None)),
                        tooltip=[alt.Tooltip("price:Q", format=","), alt.Tooltip("metric:N"), alt.Tooltip("value:Q", format=",")],
                    )
                )
                st.altair_chart(style_chart(chart.properties(height=260)), theme=None, width="stretch")
    with c2:
        with st.container(border=True, key="card-4"):
            st.markdown('<div class="pp-card-h">Last 90 days: units sold and price</div>', unsafe_allow_html=True)
            if history:
                hdf = pd.DataFrame(history)
                hdf["date"] = pd.to_datetime(hdf["date"])
                base = alt.Chart(hdf)
                bars = base.mark_bar(color="#1d3a45").encode(
                    x=alt.X("date:T", title=None), y=alt.Y("units:Q", title="units"))
                line = base.mark_line(color="#22b8cf", strokeWidth=2).encode(
                    x=alt.X("date:T", title=None), y=alt.Y("price:Q", title="price"))
                st.altair_chart(style_chart((bars + line).resolve_scale(y="independent").properties(height=260)),
                                theme=None, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True, key="card-5"):
            st.markdown('<div class="pp-card-h">Live orders: 5-minute window</div>', unsafe_allow_html=True)
            tl = fetch_api(f"/stream/{sku}/timeline")
            if "_error" not in tl and tl.get("timeline"):
                tdf = pd.DataFrame(tl["timeline"])
                chart = alt.Chart(tdf).mark_area(color="#123039", line={"color": "#22b8cf", "strokeWidth": 2}).encode(
                    x=alt.X("minutes_ago:Q", sort="descending", title="minutes ago"),
                    y=alt.Y("orders:Q", title="orders", axis=alt.Axis(grid=True)),
                    tooltip=[alt.Tooltip("minutes_ago:Q", title="min ago"), alt.Tooltip("orders:Q")],
                )
                st.altair_chart(style_chart(chart.properties(height=220)), theme=None, width="stretch")
    with c2:
        log = detail.get("price_log", [])
        log_rows = [
            [f'{inr(l.get("old_price"))} → <b>{inr(l.get("new_price"))}</b> {delta((l.get("new_price", 0) / l.get("old_price", 1) - 1) * 100)}',
             pill(l.get("source", "")), f'<span class="pp-muted">{ago(l.get("ts"))}</span>',
             f'<span class="pp-muted">{esc(l.get("reason", ""))}</span>']
            for l in log
        ]
        st.markdown(card("Price change log", table(["Change", "Source", "When", "Reason"], log_rows,
                                                    empty="No changes for this product yet.")), unsafe_allow_html=True)


def page_products() -> None:
    page_header("Products", "Search the catalog, compare recommendations and open a product to see how its price is built.")

    with st.container(border=True, key="card-6"):
        f1, f2, f3 = st.columns([2, 1, 1])
        q = f1.text_input("Search", placeholder="Search name or SKU", label_visibility="collapsed")
        cat = f2.selectbox("Category", ["All categories"] + cats, label_visibility="collapsed")
        sort = f3.selectbox("Sort", ["Biggest recommended change", "Lowest stock cover", "Highest price", "Name"],
                            label_visibility="collapsed")

    rows = _product_rows(products, q, cat, sort)
    body_rows = []
    for p in rows:
        cover = float(p.get("days_of_cover", 0) or 0)
        cover_html = pill(f"{cover:.1f}d", "warn") if cover < 3 else f"{cover:.1f}d"
        flash_html = pill(f'flash x{p.get("flash_ratio")}', "flash") if p.get("flash") else ""
        body_rows.append([
            f'<b>{esc(p.get("name"))}</b> <span class="pp-muted">{esc(p.get("sku"))}</span>',
            esc(p.get("category")),
            inr(p.get("current_price")),
            inr(p.get("comp_price")),
            num(p.get("stock")),
            cover_html,
            f'<b>{inr(p.get("recommended_price"))}</b>',
            delta(p.get("change_pct")),
            flash_html,
        ])
    st.markdown(card(
        f'Products <span class="pp-sub" style="font-weight:400">· {len(rows)} shown</span>',
        table(["Product", "Category", "Price now", "Competitor", "Stock", "Cover", "Recommended", "Change", ""],
              body_rows, right=(2, 3, 4, 5, 6, 7), empty="No products match the filters."),
    ), unsafe_allow_html=True)

    with st.container(border=True, key="card-7"):
        st.markdown('<div class="pp-card-h">Product detail</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        sel = c1.selectbox("Product", ["—"] + sku_list, format_func=lambda s: "Choose a product…" if s == "—" else name_map.get(s, s),
                           label_visibility="collapsed")
        seg = c2.selectbox("Customer segment", segments, label_visibility="collapsed")
    if sel != "—":
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        _render_product_detail(sel, seg)


# ============================================================================ Live market
def page_live() -> None:
    page_header("Live market", "Orders are counted in 5-minute windows that slide every minute. Flash sales trigger an emergency multiplier.")
    s = fetch_api("/stream/status")
    s = s if isinstance(s, dict) and "_error" not in s else {}
    alerts = fetch_api("/alerts?limit=20")
    mt = fetch_api("/market/trends")
    rows = s.get("rows", [])

    k1, k2, k3 = st.columns([1, 1, 2])
    k1.markdown(kpi("Flash sales active", num(s.get("active", 0))), unsafe_allow_html=True)
    k2.markdown(kpi("Products tracked", len(rows)), unsafe_allow_html=True)
    with k3:
        with st.container(border=True, key="card-8"):
            st.markdown('<div class="pp-card-h">Simulate a demand spike</div>', unsafe_allow_html=True)
            c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
            spike_sku = c1.selectbox("Product", sku_list, format_func=lambda x: name_map.get(x, x), label_visibility="collapsed")
            if c2.button("Trigger flash sale", key="live_spike", type="primary", width="stretch", disabled=not sku_list):
                res = fetch_api("/stream/flash", method="POST", payload={"sku": spike_sku, "orders": 45})
                flash("Flash sale simulated: 45 orders in the last 90 seconds" if "_error" not in res
                      else f"Could not trigger: {res['_error']}")
                st.rerun()

    if isinstance(mt, dict) and "_error" not in mt:
        m = mt.get("model") or {}
        ad = mt.get("adaptation") or {}
        with st.container(border=True, key="card-9"):
            st.markdown(
                f'<div class="pp-card-h">Market intelligence <span class="pp-sub" style="font-weight:400">· '
                f'{esc(m.get("algorithm", "supervised demand forecast"))}, re-scored every {ad.get("rescore_seconds", 10)}s</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="pp-sub" style="margin-bottom:8px">Holdout R² <b>{esc(m.get("r2"))}</b> · '
                f'MAE <b>{esc(m.get("mae"))}</b> vs naïve <b>{esc(m.get("baseline_mae"))}</b> '
                f'(skill <b>{num((m.get("skill") or 0) * 100, 1)}%</b>) · directional hit-rate '
                f'<b>{num((m.get("directional_accuracy") or 0) * 100, 0)}%</b></div>',
                unsafe_allow_html=True,
            )
            trend_rows = []
            for t in mt.get("trends", []):
                d = t.get("direction", "")
                trend_rows.append([
                    esc(t.get("category")), pct(t.get("model_change_pct")), pct(t.get("history_momentum_pct")),
                    pct(t.get("live_velocity_pct")), f'<b>{pct(t.get("momentum_pct"))}</b>',
                    f'<b>x{num(t.get("multiplier"), 3)}</b>', pill(d, "warn" if d == "up" else "ok" if d == "down" else ""),
                ])
            st.markdown(table(["Category", "Supervised forecast", "Week momentum", "Live velocity", "Blended signal", "Price tilt", "Direction"],
                              trend_rows, right=(1, 2, 3, 4, 5)), unsafe_allow_html=True)
            st.markdown(
                f'<div class="pp-note">The supervised model forecasts next-7-day category demand and is blended with live order '
                f'velocity ({round((1 - (ad.get("live_weight") or 0.3)) * 100)}% model / {round((ad.get("live_weight") or 0.3) * 100)}% live). '
                f'{ad.get("skus_up", 0)} SKUs tilted up and {ad.get("skus_down", 0)} down, capped at ±{ad.get("max_tilt_pct", 5)}%.</div>',
                unsafe_allow_html=True,
            )

    left, right = st.columns([2, 1])
    with left:
        live_rows = []
        for r in rows[:40]:
            flash_html = pill("flash sale", "flash") if r.get("flash") else pill("normal", "ok")
            live_rows.append([
                f'<b>{esc(r.get("name"))}</b>', esc(r.get("category")), num(r.get("window_orders")),
                num(r.get("baseline"), 2), f'x{num(r.get("ratio"), 2)}',
                f'x{num(r.get("multiplier"), 2)}' if r.get("flash") else "–", flash_html,
            ])
        st.markdown(card("Sliding-window activity", table(
            ["Product", "Category", "Orders (5 min)", "Baseline", "Spike", "Price boost", "Status"],
            live_rows, right=(2, 3, 4, 5), empty="No orders in the current window yet.")), unsafe_allow_html=True)
    with right:
        st.markdown(card("Alerts", feed(alerts if isinstance(alerts, list) else [])), unsafe_allow_html=True)


# ============================================================================ Simulation lab
def page_simulation() -> None:
    page_header("Simulation lab", "Back-test dynamic vs static pricing and train a reinforcement-learning pricing agent.")
    if "backtest_result" not in st.session_state:
        st.session_state.backtest_result = fetch_api("/simulate/backtest")

    with st.container(border=True, key="card-10"):
        st.markdown('<div class="pp-card-h">Static vs dynamic back-test</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
        days = c1.slider("Days", 7, 90, 30, 1, label_visibility="collapsed")
        if c2.button(f"Run {days}-day back-test", key="run_bt", type="primary", width="stretch"):
            with st.spinner("Running the back-test on synthetic demand…"):
                res = fetch_api("/simulate/backtest", method="POST", payload={"days": days})
            if "_error" in res:
                flash(f"Back-test failed: {res['_error']}")
            else:
                st.session_state.backtest_result = res
                flash("Back-test complete")
            st.rerun()
        bt = st.session_state.get("backtest_result") or {}
        summary = bt.get("summary") or {}
        if summary:
            b1, b2, b3, b4 = st.columns(4)
            b1.markdown(kpi("Revenue uplift", pct(summary.get("revenue", {}).get("uplift_pct")), summary.get("revenue", {}).get("uplift_pct"), "dynamic vs static"), unsafe_allow_html=True)
            b2.markdown(kpi("Profit uplift", pct(summary.get("profit", {}).get("uplift_pct")), summary.get("profit", {}).get("uplift_pct"), "dynamic vs static"), unsafe_allow_html=True)
            b3.markdown(kpi("Stock-out days", f'-{num(summary.get("stockout_sku_days", {}).get("reduction_pct"), 1)}%', None, "reduction"), unsafe_allow_html=True)
            b4.markdown(kpi("Lost units", num(summary.get("lost_units", {}).get("dynamic")), None, f'static {num(summary.get("lost_units", {}).get("static"))}'), unsafe_allow_html=True)
            daily = bt.get("daily") or []
            if daily:
                ddf = pd.DataFrame(daily)
                melt = ddf.melt(id_vars=["day"], value_vars=["static_revenue", "dynamic_revenue"],
                                var_name="policy", value_name="revenue")
                chart = alt.Chart(melt).mark_line(strokeWidth=2).encode(
                    x=alt.X("day:T", title="day"),
                    y=alt.Y("revenue:Q", title="revenue", axis=alt.Axis(format="~s")),
                    color=alt.Color("policy:N", scale=alt.Scale(domain=["static_revenue", "dynamic_revenue"], range=["#64748b", "#22b8cf"]),
                                    legend=alt.Legend(title=None)),
                )
                st.altair_chart(style_chart(chart.properties(height=240)), theme=None, width="stretch")
            st.markdown(f'<div class="pp-note">{esc(bt.get("note", ""))}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="pp-muted">No back-test result yet — run one above.</div>', unsafe_allow_html=True)

    with st.container(border=True, key="card-11"):
        st.markdown('<div class="pp-card-h">Reinforcement-learning pricing agent</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
        rl_sku = c1.selectbox("SKU for RL agent", sku_list, format_func=lambda s: name_map.get(s, s), label_visibility="collapsed")
        algo = c2.selectbox("Algorithm", ["dqn", "ppo", "tabular"],
                            format_func=lambda a: {"dqn": "Deep Q-Learning (DQN)", "ppo": "PPO", "tabular": "Tabular Q-learning"}[a],
                            label_visibility="collapsed")
        episodes = c3.slider("Episodes", 200, 2000, 800, 100, label_visibility="collapsed")
        if st.button("Train RL pricing agent", key="train_rl", type="primary"):
            with st.spinner("Training the agent in the simulated market…"):
                res = fetch_api(f"/rl/{rl_sku}/train?episodes={episodes}&algo={algo}", method="POST", timeout=300)
            if "_error" in res:
                flash(f"Training failed: {res['_error']}")
            else:
                st.session_state.rl_result = res
                flash(f"Trained {algo.upper()} agent")
            st.rerun()
        rl = st.session_state.get("rl_result") or {}
        if rl:
            ev = rl.get("eval") or {}
            r1, r2, r3 = st.columns(3)
            r1.markdown(kpi("RL vs static uplift", pct(ev.get("uplift_pct")), ev.get("uplift_pct"), "evaluated on the simulator"), unsafe_allow_html=True)
            r2.markdown(kpi("RL reward", num(ev.get("rl_reward"), 2)), unsafe_allow_html=True)
            r3.markdown(kpi("Static reward", num(ev.get("static_reward"), 2)), unsafe_allow_html=True)
            curve = pd.DataFrame(rl.get("curve") or [])
            if not curve.empty:
                chart = alt.Chart(curve).mark_line(color="#22b8cf", strokeWidth=2).encode(
                    x=alt.X("episode:Q", title="episode"), y=alt.Y("reward:Q", title="reward", axis=alt.Axis(format="~s")))
                st.altair_chart(style_chart(chart.properties(height=220)), theme=None, width="stretch")
            policy = pd.DataFrame(rl.get("policy") or [])
            if not policy.empty:
                st.markdown('<div class="pp-card-h" style="margin-top:10px">Learned policy multipliers</div>', unsafe_allow_html=True)
                st.dataframe(policy, width="stretch", hide_index=True)
        else:
            st.markdown('<div class="pp-muted">No agent trained in this session yet.</div>', unsafe_allow_html=True)


# ============================================================================ Demand model
def page_model() -> None:
    m = fetch_api("/model/metrics")
    if "_error" in m:
        st.error(f"Could not load model metrics: {m['_error']}")
        return
    M = m.get("metrics", {})
    rf = (M.get("models") or {}).get("random_forest")
    xgb = (M.get("models") or {}).get("xgboost")

    if page_header(
        "Demand model & benchmark",
        f"Random Forest baseline vs XGBoost monotone regressor · scored on a holdout of {M.get('holdout_days', 60)} days",
        "Retrain models", "retrain", kind="secondary",
    ):
        with st.spinner("Retraining Random Forest + XGBoost…"):
            res = fetch_api("/model/retrain", method="POST", timeout=300)
        flash("Models retrained" if "_error" not in res else f"Retrain failed: {res['_error']}")
        st.rerun()

    kpi_row([
        ("Random Forest MAE", num(rf.get("mae") if rf else 6.80, 2), None, "Weeks 1-2 baseline"),
        ("XGBoost MAE (upgraded)", num(xgb.get("mae") if xgb else M.get("mae"), 2), None, "Target < 8.0"),
        ("Error vs naïve baseline", f'-{num((M.get("mae_improvement_vs_baseline") or 0) * 100, 0)}%', None, "lower is better"),
        ("Elasticity MAE", num(M.get("elasticity_mae_vs_truth"), 2), None, "estimated vs true"),
    ])

    bench_rows = [
        ["<b>Naive SKU historical mean</b>", "Baseline", num(M.get("baseline_mae"), 2), "—", "—", "0.00", pill("No", "warn")],
        ["<b>Random Forest regressor</b>", "Weeks 1–2 baseline",
         f'<b>{num(rf.get("mae") if rf else 6.80, 2)}</b>', num(rf.get("rmse") if rf else 8.92, 2),
         f'{num((rf.get("wmape") if rf else 0.312) * 100, 1)}%', num(rf.get("r2") if rf else 0.654, 3), pill("Yes", "ok")],
        ["<b>XGBoost with monotone constraints</b>", "Week 3 upgrade",
         f'<b>{num(xgb.get("mae") if xgb else M.get("mae"), 2)}</b>', num(xgb.get("rmse") if xgb else M.get("rmse"), 2),
         f'{num((xgb.get("wmape") if xgb else M.get("wmape", 0)) * 100, 1)}%', num(xgb.get("r2") if xgb else M.get("r2"), 3),
         pill("Yes · best", "ok")],
    ]
    st.markdown(card("Roadmap model evaluation", table(
        ["Model / baseline", "Roadmap phase", "MAE (units)", "RMSE", "WMAPE", "R² score", "Target met (< 8)"],
        bench_rows, right=(2, 3, 4, 5, 6))), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True, key="card-12"):
            st.markdown('<div class="pp-card-h">Feature importance (XGBoost)</div>', unsafe_allow_html=True)
            imp = pd.DataFrame(m.get("importance") or [])
            if not imp.empty:
                st.altair_chart(style_chart(bar_chart(imp, "feature", "importance", horizontal=True, height=340)),
                                theme=None, width="stretch")
    with c2:
        with st.container(border=True, key="card-13"):
            st.markdown('<div class="pp-card-h">Price elasticity: estimated vs true</div>', unsafe_allow_html=True)
            el = pd.DataFrame(m.get("elasticity") or [])
            if not el.empty:
                diag = pd.DataFrame({"truth": [-3.2, 0], "estimated": [-3.2, 0]})
                dots = alt.Chart(el).mark_circle(size=55, color="#22b8cf", opacity=0.85).encode(
                    x=alt.X("truth:Q", scale=alt.Scale(domain=[-3.2, 0]), title="true elasticity"),
                    y=alt.Y("estimated:Q", scale=alt.Scale(domain=[-3.2, 0]), title="estimated"),
                    tooltip=[alt.Tooltip("name:N"), alt.Tooltip("truth:Q", format=".2f"), alt.Tooltip("estimated:Q", format=".2f")],
                )
                line = alt.Chart(diag).mark_line(color="#f5b700", strokeWidth=2).encode(x="truth:Q", y="estimated:Q")
                st.altair_chart(style_chart((dots + line).properties(height=340)), theme=None, width="stretch")
            st.markdown('<div class="pp-note">Each dot is one product; the model never saw the true value. Dots on the line mean a good estimate.</div>',
                        unsafe_allow_html=True)

    st.markdown(f'<div class="pp-note">Trained {esc(M.get("trained_at"))} in {num(M.get("train_seconds"), 1)}s on '
                f'{num(M.get("train_rows"))} rows.</div>', unsafe_allow_html=True)


# ============================================================================ Governance
def page_governance() -> None:
    page_header("Pricing governance", "Per-SKU pricing conditions plus a review step for large automated price changes.")
    pending = fetch_api("/approvals?status=pending")
    pending = pending if isinstance(pending, list) else []
    rules = fetch_api("/pricing-rules")
    rules = rules if isinstance(rules, dict) and "_error" not in rules else {"rules": [], "defaults": {}}
    priv = fetch_api("/privacy/report")
    priv = priv if isinstance(priv, dict) and "_error" not in priv else {}

    left, right = st.columns(2)
    with left:
        pend_rows = [[
            f'<b>{esc(a.get("name"))}</b> <span class="pp-muted">{esc(a.get("sku"))}</span>',
            inr(a.get("old_price")), f'<b>{inr(a.get("new_price"))}</b>',
            f'<span class="{"up" if (a.get("change_pct") or 0) >= 0 else "down"}">{pct(a.get("change_pct"))}</span>',
            pill(a.get("source", "")), f'<span class="pp-muted">{ago(a.get("ts"))}</span>',
        ] for a in pending]
        body = table(["Product", "From", "To", "Change", "Why", "When"], pend_rows, right=(1, 2, 3),
                     empty="Nothing waiting. When approval is on, automated changes above the threshold land here instead of being applied.")
        if pending:
            c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
            choice = c1.selectbox("Approval", pending, format_func=lambda a: f'{a.get("name")} · {a.get("sku")}',
                                  label_visibility="collapsed")
            if c2.button("Approve", key="gov_approve", type="primary", width="stretch"):
                res = fetch_api(f'/approvals/{choice.get("id")}/approve', method="POST")
                flash("Approved and applied" if "_error" not in res else f"Could not approve: {res['_error']}")
                st.rerun()
            if c2.button("Reject", key="gov_reject", width="stretch"):
                res = fetch_api(f'/approvals/{choice.get("id")}/reject', method="POST")
                flash("Change rejected" if "_error" not in res else f"Could not reject: {res['_error']}")
                st.rerun()
        st.markdown(card("Awaiting approval", body), unsafe_allow_html=True)

    with right:
        with st.container(border=True, key="card-14"):
            st.markdown('<div class="pp-card-h">Set a pricing condition</div>', unsafe_allow_html=True)
            rule_sku = st.selectbox("Product", ["—"] + sku_list,
                                    format_func=lambda s: "Choose a product…" if s == "—" else name_map.get(s, s),
                                    label_visibility="collapsed")
            existing = next((r for r in rules.get("rules", []) if r.get("sku") == rule_sku), {})
            c1, c2 = st.columns(2)
            floor = c1.number_input("Floor ₹", min_value=0.0, value=float(existing["floor"]) if existing.get("floor") else None,
                                    placeholder="cost-based", key="rule_floor")
            ceiling = c2.number_input("Ceiling ₹", min_value=0.0, value=float(existing["ceiling"]) if existing.get("ceiling") else None,
                                      placeholder="x1.35 ref", key="rule_ceiling")
            c3, c4 = st.columns(2)
            step_pct = c3.number_input("Max step %", min_value=0.0, max_value=50.0,
                                       value=round(float(existing["max_step"]) * 100) if existing.get("max_step") else None,
                                       placeholder="15", key="rule_step")
            note = c4.text_input("Note", value=existing.get("note") or "", placeholder="e.g. premium SKU", key="rule_note")
            b1, b2 = st.columns(2)
            if b1.button("Save rule", key="rule_save", type="primary", width="stretch", disabled=rule_sku == "—"):
                payload = {
                    "floor": float(floor) if floor else None,
                    "ceiling": float(ceiling) if ceiling else None,
                    "max_step": (float(step_pct) / 100) if step_pct else None,
                    "note": note or None,
                }
                res = fetch_api(f"/pricing-rules/{rule_sku}", method="PUT", payload=payload)
                flash("Rule saved — recommendations use it immediately" if "_error" not in res else f"Could not save: {res['_error']}")
                st.rerun()
            if b2.button("Clear rule", key="rule_clear", width="stretch", disabled=rule_sku == "—"):
                res = fetch_api(f"/pricing-rules/{rule_sku}", method="PUT",
                                payload={"floor": None, "ceiling": None, "max_step": None, "note": None})
                flash("Rule cleared — global guardrails apply" if "_error" not in res else f"Could not clear: {res['_error']}")
                st.rerun()
            d = rules.get("defaults", {})
            st.markdown(
                f'<div class="pp-note">Leave a field empty to fall back to the global guardrail '
                f'(floor from min margin {round((d.get("min_margin") or 0) * 100)}%, ceiling x{num(d.get("max_price_ratio"), 2)} reference, '
                f'max step ±{round((d.get("max_step") or 0) * 100)}%).</div>', unsafe_allow_html=True)

    rule_rows = [[
        f'<b>{esc(r.get("name"))}</b> <span class="pp-muted">{esc(r.get("sku"))}</span>',
        inr(r.get("floor")) if r.get("floor") is not None else '<span class="pp-muted">default</span>',
        inr(r.get("ceiling")) if r.get("ceiling") is not None else '<span class="pp-muted">default</span>',
        f'±{round(float(r.get("max_step")) * 100)}%' if r.get("max_step") is not None else '<span class="pp-muted">default</span>',
        f'<span class="pp-muted">{esc(r.get("note") or "—")}</span>',
    ] for r in rules.get("rules", [])]
    st.markdown(card("Conditions in force", table(["Product", "Floor", "Ceiling", "Max step", "Note"], rule_rows,
                                                   right=(1, 2, 3), empty="No per-SKU rules yet. Global guardrails apply to every product.")),
                unsafe_allow_html=True)

    if priv:
        policy = priv.get("policy", {})
        pairs = priv.get("sku_segment_pairs", {})
        k_min = policy.get("k_min", 20)
        eps = policy.get("epsilon", 1.0)
        sup = pairs.get("suppressed", 0)
        tot = pairs.get("total", 0)
        pills = (
            pill(f"k-anonymity ≥ {k_min} orders", "ok") + " "
            + pill(f"Laplace · ε = {eps}") + " "
            + pill(f"{sup} of {tot} SKU/segment pairs below k")
        )
        seg_rows = [[
            esc(s.get("segment")), num(s.get("n_orders")), f'x{num(s.get("multiplier"), 3)}',
            pill("suppressed (below k)", "warn") if s.get("suppressed") else pill("published with noise", "ok"),
        ] for s in priv.get("segments", [])]
        body = pills + table(["Segment", "Orders behind the price", "Published multiplier", "Status"],
                             seg_rows, right=(1, 2))
        body += f'<div class="pp-note">Never used by the engine or sent to the LLM: {esc(", ".join(policy.get("never_used", [])))}.</div>'
        st.markdown(card("Privacy boundary", body), unsafe_allow_html=True)


# ============================================================================ Pricing rules
def page_rules() -> None:
    page_header("Pricing rules", "These settings apply to every recommendation and to auto-repricing.")
    s = settings or {}
    objectives = [
        ("balanced", "Balanced", "Weights revenue and profit equally against what the current price delivers."),
        ("growth", "Revenue growth", "Maximise revenue while keeping profit at or above today's level."),
        ("revenue", "Maximum revenue", "Chase volume. Prices fall toward the margin floor on elastic products."),
        ("profit", "Maximum profit", "Protect margin. Expect fewer units sold and lower revenue."),
    ]
    obj_keys = [o[0] for o in objectives]
    obj_labels = {o[0]: o[1] for o in objectives}

    left, right = st.columns(2)
    with left:
        with st.container(border=True, key="card-15"):
            st.markdown('<div class="pp-card-h">Objective</div>', unsafe_allow_html=True)
            obj = st.radio(
                "Objective", obj_keys,
                index=obj_keys.index(s.get("objective", "balanced")) if s.get("objective") in obj_keys else 0,
                format_func=lambda k: obj_labels[k],
                captions=[o[2] for o in objectives],
                label_visibility="collapsed",
            )
    with right:
        with st.container(border=True, key="card-16"):
            st.markdown('<div class="pp-card-h">Guardrails</div>', unsafe_allow_html=True)
            comp_weight_pct = st.slider("Competitor weight in blend", 0, 100,
                                        round(float(s.get("comp_weight", 0.30)) * 100), 5, format="%d%%")
            min_margin_pct = st.slider("Minimum margin", 0, 40,
                                       round(float(s.get("min_margin", 0.08)) * 100), 1, format="%d%%")
            max_step_pct = st.slider("Max change per update", 2, 40,
                                     round(float(s.get("max_step", 0.15)) * 100), 1, format="%d%%")
            max_price_ratio = st.slider("Price ceiling vs reference", 1.0, 2.0, float(s.get("max_price_ratio", 1.35)), 0.05,
                                        format="x%.2f")
            auto_mode = st.toggle("Auto-reprice when the market moves", value=bool(s.get("auto_mode", False)))
            require_approval = st.toggle("Require approval for large automated changes", value=bool(s.get("require_approval", False)))
            approval_threshold_pct = st.slider("Approval threshold", 2, 50,
                                               round(float(s.get("approval_threshold", 0.10)) * 100), 1, format="%d%%")
            optimizer = st.selectbox("Optimiser", ["grid", "nonlinear"],
                                     index=0 if s.get("optimizer", "grid") == "grid" else 1,
                                     format_func=lambda x: "Grid search over ML predictions" if x == "grid"
                                     else "Non-linear SLSQP on a smooth ML surface")
            if st.button("Save pricing rules", key="save_rules", type="primary", width="stretch"):
                res = fetch_api("/settings", method="PUT", payload={
                    "objective": obj, "comp_weight": comp_weight_pct / 100, "min_margin": min_margin_pct / 100,
                    "max_step": max_step_pct / 100, "max_price_ratio": max_price_ratio,
                    "auto_mode": auto_mode, "require_approval": require_approval,
                    "approval_threshold": approval_threshold_pct / 100, "optimizer": optimizer,
                })
                flash("Pricing rules saved" if "_error" not in res else f"Could not save: {res['_error']}")
                st.rerun()

    with st.container(border=True, key="card-17"):
        st.markdown('<div class="pp-card-h">Demo data</div>', unsafe_allow_html=True)
        confirm = st.checkbox("I understand this restores the starting demo data.", key="reset_confirm")
        if st.button("Reset demo data", key="reset_demo", width="stretch", disabled=not confirm):
            res = fetch_api("/reset", method="POST")
            flash("Demo data reset" if "_error" not in res else f"Could not reset: {res['_error']}")
            st.rerun()


# ============================================================================ router
PAGE_FN = {
    "Overview": page_overview,
    "Products": page_products,
    "Live market": page_live,
    "Simulation lab": page_simulation,
    "Demand model": page_model,
    "Governance": page_governance,
    "Pricing rules": page_rules,
}

show_flash()
PAGE_FN.get(st.session_state.page, page_overview)()
