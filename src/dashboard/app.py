"""Sentinel AI – Streamlit fraud intelligence dashboard.

Run (with the API on port 8000):
    streamlit run src/dashboard/app.py

The dashboard is a pure client: every number and prediction comes from the
FastAPI service, so what you see here is what the API computed.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

API_URL = os.getenv("SENTINEL_API_URL", "http://127.0.0.1:8000").rstrip("/")

# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
NAVY = "#060B18"
CARD = "#0C1526"
BORDER = "#1B2A44"
TEXT = "#E2E8F0"
MUTED = "#8CA0BE"
CYAN = "#22D3EE"
BLUE = "#3B82F6"
GREEN = "#22C55E"
AMBER = "#F59E0B"
RED = "#EF4444"
PURPLE = "#8B5CF6"

RISK_COLORS = {"Low": GREEN, "Medium": AMBER, "High": RED}

st.set_page_config(
    page_title="Sentinel AI · Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    }}
    [data-testid="stAppViewContainer"] {{
        background:
            radial-gradient(1100px 520px at 12% -12%, #0C1F33 0%, transparent 60%),
            radial-gradient(900px 500px at 92% 0%, #101A3A 0%, transparent 55%),
            {NAVY};
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{
        background: #070E1C;
        border-right: 1px solid {BORDER};
    }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color: {MUTED}; }}
    .block-container {{ padding: 1.8rem 2.4rem 3rem 2.4rem; max-width: 1500px; }}

    h1, h2, h3, h4 {{ color: #F8FAFC; letter-spacing: -0.02em; }}
    h1 {{ font-weight: 700; }}
    a {{ color: {CYAN}; }}

    .brand {{
        display: flex; align-items: center; gap: 10px; padding: 4px 0 18px 0;
    }}
    .brand-mark {{
        width: 38px; height: 38px; border-radius: 12px;
        background: linear-gradient(135deg, #0891B2, #2563EB);
        display: flex; align-items: center; justify-content: center;
        font-size: 19px; box-shadow: 0 6px 18px rgba(37,99,235,.35);
    }}
    .brand-name {{ font-size: 1.05rem; font-weight: 700; color: #F8FAFC; letter-spacing: .01em; }}
    .brand-sub {{ font-size: .68rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .18em; }}

    .kpi-card {{
        position: relative; overflow: hidden;
        background: linear-gradient(160deg, rgba(22,35,57,.92), rgba(10,17,30,.94));
        border: 1px solid {BORDER}; border-radius: 18px;
        padding: 18px 20px 16px 22px; min-height: 124px;
        box-shadow: 0 14px 34px rgba(2,6,23,.35);
    }}
    .kpi-card::before {{
        content: ""; position: absolute; left: 0; top: 14px; bottom: 14px;
        width: 3px; border-radius: 3px; background: var(--accent);
    }}
    .kpi-label {{
        font-size: .70rem; font-weight: 600; color: #8296B4;
        text-transform: uppercase; letter-spacing: .13em;
    }}
    .kpi-value {{
        font-size: 1.95rem; font-weight: 700; color: #F8FAFC;
        line-height: 1.15; margin-top: 8px; font-variant-numeric: tabular-nums;
    }}
    .kpi-caption {{ font-size: .76rem; color: #7488A6; margin-top: 6px; }}

    .panel {{
        background: {CARD}; border: 1px solid {BORDER}; border-radius: 18px;
        padding: 20px 22px; box-shadow: 0 14px 34px rgba(2,6,23,.30);
    }}
    .panel-title {{ font-size: .95rem; font-weight: 600; color: #E8EEF9; margin-bottom: 2px; }}
    .panel-sub {{ font-size: .76rem; color: {MUTED}; margin-bottom: 14px; }}

    .badge {{
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-size: .74rem; font-weight: 600; letter-spacing: .04em;
    }}
    .badge-high {{ background: rgba(239,68,68,.13); color: #FCA5A5; border: 1px solid rgba(239,68,68,.38); }}
    .badge-medium {{ background: rgba(245,158,11,.13); color: #FCD34D; border: 1px solid rgba(245,158,11,.38); }}
    .badge-low {{ background: rgba(34,197,94,.13); color: #86EFAC; border: 1px solid rgba(34,197,94,.38); }}
    .badge-neutral {{ background: rgba(148,163,184,.10); color: #CBD5E1; border: 1px solid rgba(148,163,184,.28); }}

    .reason {{
        border-left: 2px solid {AMBER}; padding: 2px 0 2px 12px; margin: 9px 0;
        color: #D3DEEC; font-size: .88rem; line-height: 1.45;
    }}
    .verdict {{
        border-radius: 18px; padding: 20px 22px; border: 1px solid {BORDER};
        background: linear-gradient(160deg, rgba(22,35,57,.9), rgba(10,17,30,.95));
    }}
    .verdict-label {{ font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: #8296B4; }}
    .verdict-value {{ font-size: 1.7rem; font-weight: 700; margin-top: 4px; }}

    .notice {{
        border-radius: 14px; padding: 13px 16px; font-size: .82rem; line-height: 1.5;
        border: 1px solid rgba(245,158,11,.35); background: rgba(245,158,11,.08);
        color: #F7D9A0;
    }}
    .notice-info {{
        border: 1px solid rgba(34,211,238,.28); background: rgba(34,211,238,.06);
        color: #A5E8F5;
    }}
    .notice-error {{
        border: 1px solid rgba(239,68,68,.35); background: rgba(239,68,68,.07);
        color: #FCA5A5;
    }}

    div[data-testid="stForm"] {{
        background: rgba(12,21,38,.75); border: 1px solid {BORDER};
        border-radius: 18px; padding: 18px 20px 8px 20px;
    }}
    .stButton > button {{
        border-radius: 10px; border: 1px solid #22314C; background: #111C2E;
        color: {TEXT}; font-weight: 500; transition: all .15s ease;
    }}
    .stButton > button:hover {{ border-color: {CYAN}; color: #F8FAFC; }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(95deg, #0891B2, #2563EB);
        border: none; color: white; font-weight: 600;
        box-shadow: 0 8px 22px rgba(37,99,235,.30);
    }}
    .stButton > button[kind="primary"]:hover {{ filter: brightness(1.08); }}

    [data-baseweb="select"] > div, [data-baseweb="input"] > div {{
        background-color: #0B1424 !important; border-color: {BORDER} !important;
    }}
    [data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 14px; }}

    .sidebar-meta {{
        font-size: .74rem; color: {MUTED}; line-height: 1.9;
        border-top: 1px solid {BORDER}; padding-top: 12px; margin-top: 8px;
    }}
    .dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 7px; }}
    .footer {{ font-size: .74rem; color: #64748B; padding-top: 26px; line-height: 1.6; }}

    #MainMenu, footer {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# API client
# --------------------------------------------------------------------------- #
def _request(method: str, path: str, **kwargs) -> tuple[dict | None, str | None]:
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=30.0, **kwargs)
    except httpx.RequestError as exc:
        return None, (
            f"No connection to the Sentinel API at {API_URL}. "
            f"Start it with `uvicorn src.api.main:app --port 8000`. ({exc.__class__.__name__})"
        )

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except json.JSONDecodeError:
            detail = response.text
        if isinstance(detail, list):
            detail = "; ".join(
                f"{'.'.join(str(p) for p in item.get('loc', []))}: {item.get('msg', '')}"
                for item in detail
            )
        return None, f"API {response.status_code}: {detail}"

    try:
        return response.json(), None
    except json.JSONDecodeError:
        return None, "API returned a non-JSON response."


@st.cache_data(ttl=5, show_spinner=False)
def _cached_get(path: str, params_json: str) -> tuple[dict | None, str | None]:
    params = json.loads(params_json) if params_json else None
    return _request("GET", path, params=params)


def api_get(path: str, params: dict | None = None) -> tuple[dict | None, str | None]:
    return _cached_get(path, json.dumps(params or {}, sort_keys=True))


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def money(value: float | int | None) -> str:
    if value is None:
        return "—"
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs(value) >= 10_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.2f}"


def kpi(label: str, value: str, caption: str = "", accent: str = CYAN) -> str:
    return (
        f'<div class="kpi-card" style="--accent:{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-caption">{caption}</div>'
        f"</div>"
    )


def badge(level: str) -> str:
    css = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(
        level, "badge-neutral"
    )
    return f'<span class="badge {css}">{level.upper()}</span>'


def style_fig(fig: go.Figure, height: int = 300, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#B9C8DC", size=12),
        margin=dict(l=10, r=10, t=34, b=10),
        height=height,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#101B2E", bordercolor=BORDER, font_color=TEXT),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.10)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)", zeroline=False)
    return fig


def page_header(title: str, subtitle: str, right: str = "") -> None:
    left, right_col = st.columns([0.75, 0.25])
    with left:
        st.markdown(f"## {title}")
        st.markdown(
            f"<div style='color:{MUTED}; font-size:.88rem; margin-top:-8px;'>{subtitle}</div>",
            unsafe_allow_html=True,
        )
    with right_col:
        if right:
            st.markdown(
                f"<div style='text-align:right; padding-top:14px; color:{MUTED}; font-size:.76rem;'>{right}</div>",
                unsafe_allow_html=True,
            )


def warning_banner(tag: str | None) -> None:
    if tag == "SYNTHETIC_DEMO":
        st.markdown(
            '<div class="notice"><strong>Demo mode.</strong> The active model was trained on '
            "generated synthetic data, not PaySim. Numbers here verify that the pipeline works; "
            "they are not PaySim or real-world performance.</div>",
            unsafe_allow_html=True,
        )
        st.write("")


def error_box(message: str) -> None:
    st.markdown(f'<div class="notice-error notice">{message}</div>', unsafe_allow_html=True)


def risk_gauge(score: float, level: str) -> go.Figure:
    color = RISK_COLORS.get(level, CYAN)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 34, "color": color}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#64748B",
                    "tickfont": {"size": 10, "color": "#8296B4"},
                },
                "bar": {"color": color, "thickness": 0.26},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 31], "color": "rgba(34,197,94,.14)"},
                    {"range": [31, 71], "color": "rgba(245,158,11,.14)"},
                    {"range": [71, 100], "color": "rgba(239,68,68,.16)"},
                ],
                "threshold": {
                    "line": {"color": "#E2E8F0", "width": 2},
                    "thickness": 0.72,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#B9C8DC"),
        margin=dict(l=20, r=20, t=18, b=6),
        height=250,
    )
    return fig


def dataset_banner(health: dict | None) -> None:
    if not health:
        return
    tag = health.get("dataset_tag")
    if tag == "SYNTHETIC_DEMO":
        warning_banner(tag)


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def render_overview() -> None:
    page_header(
        "Fraud intelligence overview",
        "Live aggregate of every transaction scored through the Sentinel API.",
    )
    data, error = api_get("/analytics")
    if error:
        error_box(error)
        return

    dataset_banner({"dataset_tag": data.get("dataset_tag")})
    summary = data["summary"]

    row1 = st.columns(4)
    cards = [
        ("Transactions analysed", f"{summary['total_transactions']:,}", "All scored records", CYAN),
        ("Fraud detected", f"{summary['fraud_detected']:,}", "Flagged by the model", RED),
        (
            "Detection rate",
            f"{summary['fraud_detection_rate'] * 100:.2f}%",
            "Share of scored transactions flagged",
            AMBER,
        ),
        ("High-risk alerts", f"{summary['high_risk']:,}", "Risk score ≥ 71", RED),
    ]
    for column, (label, value, caption, accent) in zip(row1, cards):
        with column:
            st.markdown(kpi(label, value, caption, accent), unsafe_allow_html=True)

    st.write("")
    row2 = st.columns(4)
    cards2 = [
        ("Medium risk", f"{summary['medium_risk']:,}", "Scores 31 – 70", AMBER),
        ("Average risk score", f"{summary['avg_risk_score']:.1f}", "Across all records", BLUE),
        ("Volume analysed", money(summary["total_volume"]), "Total transaction value", PURPLE),
        ("Flagged value", money(summary["flagged_volume"]), "Value of flagged transactions", RED),
    ]
    for column, (label, value, caption, accent) in zip(row2, cards2):
        with column:
            st.markdown(kpi(label, value, caption, accent), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([0.62, 0.38])

    with left:
        st.markdown('<div class="panel-title">Transaction activity</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-sub">Daily volume scored, with flagged subset.</div>',
            unsafe_allow_html=True,
        )
        timeline = pd.DataFrame(data["timeline"])
        if timeline.empty:
            st.info("No transactions yet. Score one in **Transaction Analysis**.")
        else:
            # Plotly would parse ISO date strings into a datetime axis and render
            # sub-second ticks; use a readable categorical label instead.
            timeline["label"] = pd.to_datetime(timeline["day"]).dt.strftime("%d %b")
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=timeline["label"],
                    y=timeline["transactions"],
                    name="Scored",
                    marker_color="rgba(59,130,246,.55)",
                    marker_line_width=0,
                )
            )
            fig.add_trace(
                go.Bar(
                    x=timeline["label"],
                    y=timeline["flagged"],
                    name="Flagged",
                    marker_color=RED,
                    marker_line_width=0,
                )
            )
            fig.update_layout(barmode="overlay", hovermode="x unified")
            fig.update_xaxes(type="category", title=None)
            st.plotly_chart(style_fig(fig, 300), config={"displayModeBar": False})

    with right:
        st.markdown('<div class="panel-title">Risk distribution</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-sub">How scores cluster across the 0–100 index.</div>',
            unsafe_allow_html=True,
        )
        distribution = data["score_distribution"]
        bands = list(distribution.keys())
        values = list(distribution.values())
        colors = [GREEN, "#84CC16", AMBER, "#F97316", RED]
        fig = go.Figure(
            go.Bar(
                x=values,
                y=bands,
                orientation="h",
                marker_color=colors,
                marker_line_width=0,
                text=values,
                textposition="outside",
                textfont=dict(color="#B9C8DC", size=11),
                hovertemplate="%{y}: %{x} transactions<extra></extra>",
            )
        )
        fig.update_layout(xaxis_title="Transactions", yaxis_title="")
        st.plotly_chart(style_fig(fig, 300, legend=False), config={"displayModeBar": False})

    st.write("")
    left, right = st.columns([0.45, 0.55])
    with left:
        st.markdown('<div class="panel-title">By transaction type</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-sub">Flag rate per channel.</div>', unsafe_allow_html=True
        )
        by_type = pd.DataFrame(data["by_type"])
        if by_type.empty:
            st.info("No data yet.")
        else:
            by_type["flag_rate"] = (by_type["flagged"] / by_type["transactions"] * 100).round(1)
            fig = go.Figure(
                go.Bar(
                    x=by_type["txn_type"],
                    y=by_type["transactions"],
                    marker_color="rgba(34,211,238,.55)",
                    marker_line_width=0,
                    text=by_type["flag_rate"].astype(str) + "% flagged",
                    textposition="outside",
                    textfont=dict(size=10, color="#8CA0BE"),
                    hovertemplate="%{x}<br>%{y} transactions<extra></extra>",
                )
            )
            fig.update_layout(yaxis_title="Transactions", xaxis_title="")
            st.plotly_chart(style_fig(fig, 290, legend=False), config={"displayModeBar": False})

    with right:
        st.markdown('<div class="panel-title">Recent decisions</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-sub">Latest transactions scored by the API.</div>',
            unsafe_allow_html=True,
        )
        recent = pd.DataFrame(data["recent_transactions"])
        if recent.empty:
            st.info("No transactions yet.")
        else:
            view = recent[
                ["id", "created_at", "txn_type", "amount", "risk_score", "risk_level", "prediction"]
            ].copy()
            view.columns = ["ID", "Scored", "Type", "Amount", "Risk", "Level", "Flag"]
            st.dataframe(
                view,
                hide_index=True,
                height=250,
                column_config={
                    "Amount": st.column_config.NumberColumn(format="$%.2f"),
                    "Risk": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.1f"
                    ),
                    "Flag": st.column_config.CheckboxColumn("Fraud"),
                },
            )

    st.markdown(
        f"<div class='footer'>Risk scores are calibrated model outputs mapped to a 0–100 index. "
        f"Score 50 is the tuned decision threshold. {data.get('disclaimer', '')}</div>",
        unsafe_allow_html=True,
    )


PRESETS = {
    "Suspicious transfer (drains account)": {
        "step": 412,
        "type": "TRANSFER",
        "amount": 250_000.0,
        "oldbalanceOrg": 250_000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "nameOrig": "C1234567890",
        "nameDest": "M987654321",
    },
    "Legitimate card payment": {
        "step": 96,
        "type": "PAYMENT",
        "amount": 129.90,
        "oldbalanceOrg": 8_420.55,
        "newbalanceOrig": 8_290.65,
        "oldbalanceDest": 11_300.00,
        "newbalanceDest": 11_429.90,
        "nameOrig": "C4455667788",
        "nameDest": "M1122334455",
    },
    "Large cash-out": {
        "step": 620,
        "type": "CASH_OUT",
        "amount": 480_000.0,
        "oldbalanceOrg": 480_000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 20_000.0,
        "newbalanceDest": 20_000.0,
        "nameOrig": "C9988776655",
        "nameDest": "M5544332211",
    },
}

FORM_KEYS = ("step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "nameOrig", "nameDest")


def _seed_form() -> None:
    defaults = PRESETS["Suspicious transfer (drains account)"]
    for key in FORM_KEYS:
        st.session_state.setdefault(f"txn_{key}", defaults[key])


def render_transaction_analysis() -> None:
    page_header(
        "Transaction analysis",
        "Score a single transaction. The result includes a calibrated risk index and SHAP reasons.",
    )
    _seed_form()

    with st.expander("Load a scenario", expanded=False):
        columns = st.columns(3)
        for column, (name, values) in zip(columns, PRESETS.items()):
            with column:
                if st.button(name, width="stretch", key=f"preset_{name}"):
                    for key, value in values.items():
                        st.session_state[f"txn_{key}"] = value
                    st.rerun()

    with st.form("transaction_form", border=False):
        st.markdown('<div class="panel-title">Transaction details</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-sub">PaySim-style fields. Amounts are in the dataset’s currency units.</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.selectbox(
                "Transaction type",
                ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
                key="txn_type",
            )
            st.number_input(
                "Amount", min_value=0.01, max_value=1e12, step=100.0, format="%.2f", key="txn_amount"
            )
        with c2:
            st.number_input(
                "Origin balance before",
                min_value=0.0,
                max_value=1e12,
                step=100.0,
                format="%.2f",
                key="txn_oldbalanceOrg",
            )
            st.number_input(
                "Origin balance after",
                min_value=0.0,
                max_value=1e12,
                step=100.0,
                format="%.2f",
                key="txn_newbalanceOrig",
            )
        with c3:
            st.number_input(
                "Destination balance before",
                min_value=0.0,
                max_value=1e12,
                step=100.0,
                format="%.2f",
                key="txn_oldbalanceDest",
            )
            st.number_input(
                "Destination balance after",
                min_value=0.0,
                max_value=1e12,
                step=100.0,
                format="%.2f",
                key="txn_newbalanceDest",
            )

        c4, c5, c6 = st.columns(3)
        with c4:
            st.number_input("Time step (hours)", min_value=0, max_value=10_000, step=1, key="txn_step")
        with c5:
            st.text_input("Origin account (optional)", key="txn_nameOrig")
        with c6:
            st.text_input("Destination account (optional)", key="txn_nameDest")

        submitted = st.form_submit_button("Analyse transaction", type="primary", width="stretch")

    if submitted:
        payload = {
            "step": int(st.session_state["txn_step"]),
            "type": st.session_state["txn_type"],
            "amount": float(st.session_state["txn_amount"]),
            "oldbalanceOrg": float(st.session_state["txn_oldbalanceOrg"]),
            "newbalanceOrig": float(st.session_state["txn_newbalanceOrig"]),
            "oldbalanceDest": float(st.session_state["txn_oldbalanceDest"]),
            "newbalanceDest": float(st.session_state["txn_newbalanceDest"]),
        }
        for key in ("nameOrig", "nameDest"):
            value = (st.session_state.get(f"txn_{key}") or "").strip()
            if value:
                payload[key] = value

        with st.spinner("Scoring transaction…"):
            result, error = _request("POST", "/predict", json=payload)

        if error:
            st.session_state.pop("prediction_result", None)
            error_box(error)
        else:
            st.session_state["prediction_result"] = result
            st.session_state["prediction_payload"] = payload
            st.cache_data.clear()

    result = st.session_state.get("prediction_result")
    if not result:
        st.markdown(
            '<div class="notice notice-info">Submit a transaction to see its risk score, '
            "decision and explanation.</div>",
            unsafe_allow_html=True,
        )
        return

    st.write("")
    dataset_banner({"dataset_tag": result.get("dataset_tag")})
    left, right = st.columns([0.38, 0.62])

    with left:
        level = result["risk_level"]
        color = RISK_COLORS.get(level, CYAN)
        st.plotly_chart(risk_gauge(result["risk_score"], level), config={"displayModeBar": False})
        st.markdown(
            f"<div style='text-align:center; margin-top:-12px;'>{badge(level)}"
            f"<div style='color:{MUTED}; font-size:.76rem; margin-top:8px;'>"
            f"Risk band: {level} · score {result['risk_score']:.1f}</div></div>",
            unsafe_allow_html=True,
        )

    with right:
        is_fraud = result["prediction"] == 1
        verdict_color = RED if is_fraud else GREEN
        st.markdown(
            f"""
            <div class="verdict">
              <div class="verdict-label">Model decision</div>
              <div class="verdict-value" style="color:{verdict_color}">
                {result['prediction_label']}
              </div>
              <div style="color:{MUTED}; font-size:.82rem; margin-top:6px;">
                Calibrated fraud probability
                <strong style="color:{TEXT}">{result['calibrated_probability'] * 100:.2f}%</strong>
                · decision threshold <strong style="color:{TEXT}">{result['decision_threshold']:.2f}</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk score", f"{result['risk_score']:.1f}")
        m2.metric("Confidence", str(result.get("confidence", "—")).title())
        anomaly = result.get("anomaly_score")
        m3.metric("Anomaly score", "—" if anomaly is None else f"{anomaly:.2f}")

    st.write("")
    left, right = st.columns([0.46, 0.54])

    with left:
        st.markdown('<div class="panel-title">Why this score</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-sub">Top risk-increasing model drivers (SHAP).</div>',
            unsafe_allow_html=True,
        )
        for reason in result["reasons"]:
            st.markdown(f'<div class="reason">{reason}</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="notice notice-info" style="margin-top:12px;">Explanations describe model '
            "behaviour, not proven fraud. Confirm any flag through normal review.</div>",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div class="panel-title">Feature contributions</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-sub">Signed SHAP values: right of zero increases risk.</div>',
            unsafe_allow_html=True,
        )
        explanation = pd.DataFrame(result["explanation"])
        if explanation.empty:
            st.info("No explanation available for this model.")
        else:
            explanation = explanation.sort_values("contribution")
            colors = [RED if value > 0 else CYAN for value in explanation["contribution"]]
            fig = go.Figure(
                go.Bar(
                    x=explanation["contribution"],
                    y=explanation["label"],
                    orientation="h",
                    marker_color=colors,
                    marker_line_width=0,
                    hovertemplate="%{y}<br>SHAP %{x:.4f}<extra></extra>",
                )
            )
            fig.update_layout(xaxis_title="Contribution to fraud log-odds", yaxis_title="")
            st.plotly_chart(style_fig(fig, 330, legend=False), config={"displayModeBar": False})

    with st.expander("Raw feature values and contributions"):
        st.dataframe(
            pd.DataFrame(result["explanation"]),
            hide_index=True,
            width="stretch",
        )
        if result.get("transaction_id"):
            st.caption(
                f"Stored as transaction #{result['transaction_id']} · model "
                f"{result.get('model_name')} · {result.get('model_version')}"
            )


def render_monitoring() -> None:
    page_header(
        "Fraud monitoring",
        "Search the stored prediction history and triage suspicious transactions.",
    )
    c1, c2, c3, c4 = st.columns([0.9, 1.5, 0.9, 0.9])
    with c1:
        risk_level = st.selectbox("Risk level", ["All", "High", "Medium", "Low"])
    with c2:
        search = st.text_input("Search (type, masked account, id)", placeholder="e.g. TRANSFER")
    with c3:
        flagged_only = st.toggle("Flagged only", value=False)
    with c4:
        limit = st.selectbox("Rows", [25, 50, 100, 250], index=1)

    params = {"limit": limit, "risk_level": risk_level}
    if search.strip():
        params["search"] = search.strip()
    if flagged_only:
        params["flagged_only"] = True

    data, error = api_get("/transactions", params)
    if error:
        error_box(error)
        return

    items = data["items"]
    st.caption(f"{data['total']:,} matching records · showing {len(items)}")

    if not items:
        st.markdown(
            '<div class="notice notice-info">No transactions match these filters. '
            "Score one first in Transaction Analysis.</div>",
            unsafe_allow_html=True,
        )
        return

    frame = pd.DataFrame(items)
    view = frame[
        [
            "id",
            "created_at",
            "txn_type",
            "amount",
            "risk_score",
            "risk_level",
            "prediction",
            "calibrated_probability",
            "confidence",
            "name_orig_masked",
            "name_dest_masked",
        ]
    ].copy()
    view.columns = [
        "ID",
        "Scored at",
        "Type",
        "Amount",
        "Risk",
        "Level",
        "Fraud flag",
        "Probability",
        "Confidence",
        "Origin",
        "Destination",
    ]

    st.dataframe(
        view,
        hide_index=True,
        height=430,
        column_config={
            "Amount": st.column_config.NumberColumn(format="$%.2f"),
            "Risk": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "Probability": st.column_config.NumberColumn(format="%.3f"),
            "Fraud flag": st.column_config.CheckboxColumn(),
            "Level": st.column_config.TextColumn(),
        },
    )

    st.download_button(
        "Download results as CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name=f"sentinel_transactions_{datetime.now():%Y%m%d_%H%M}.csv",
        mime="text/csv",
    )

    st.write("")
    st.markdown('<div class="panel-title">Inspect a flagged transaction</div>', unsafe_allow_html=True)
    labels = {
        row["id"]: f"#{row['id']} · {row['txn_type']} · {money(row['amount'])} · "
        f"risk {row['risk_score']:.0f} ({row['risk_level']})"
        for row in items
    }
    selected_id = st.selectbox("Transaction", list(labels), format_func=labels.get)
    selected = next(row for row in items if row["id"] == selected_id)

    left, right = st.columns([0.45, 0.55])
    with left:
        st.markdown(
            f"<div class='panel'><div class='panel-title'>Decision #{selected['id']} "
            f"{badge(selected['risk_level'])}</div>"
            f"<div class='panel-sub'>{selected['prediction_label'] if 'prediction_label' in selected else ('Fraudulent' if selected['prediction'] else 'Legitimate')}"
            f" · probability {selected['calibrated_probability']:.3f} · "
            f"{selected['created_at']}</div>",
            unsafe_allow_html=True,
        )
        for reason in selected.get("reasons", []):
            st.markdown(f'<div class="reason">{reason}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        explanation = pd.DataFrame(selected.get("explanation", []))
        if not explanation.empty:
            explanation = explanation.sort_values("contribution")
            colors = [RED if value > 0 else CYAN for value in explanation["contribution"]]
            fig = go.Figure(
                go.Bar(
                    x=explanation["contribution"],
                    y=explanation["label"],
                    orientation="h",
                    marker_color=colors,
                    marker_line_width=0,
                )
            )
            fig.update_layout(xaxis_title="SHAP contribution", yaxis_title="")
            st.plotly_chart(style_fig(fig, 300, legend=False), config={"displayModeBar": False})
        else:
            st.info("This record has no stored explanation.")


def render_model_performance() -> None:
    page_header(
        "Model performance",
        "Held-out evaluation of the supervised models and the unsupervised anomaly detector.",
    )
    data, error = api_get("/model-performance")
    if error:
        error_box(error)
        return

    dataset = data.get("dataset", {})
    dataset_banner(dataset)

    selected = data.get("selected_model", {})
    test = selected.get("test", {})
    if test:
        row = st.columns(6)
        metric_cards = [
            ("Recall", f"{test.get('recall', 0) * 100:.1f}%", "Fraud caught", GREEN),
            ("Precision", f"{test.get('precision', 0) * 100:.1f}%", "Flag accuracy", CYAN),
            ("F1", f"{test.get('f1', 0):.3f}", "Balance", BLUE),
            ("ROC-AUC", f"{test.get('roc_auc', 0):.3f}", "Ranking", PURPLE),
            ("PR-AUC", f"{test.get('pr_auc', 0):.3f}", "Imbalance-aware", AMBER),
            ("Accuracy", f"{test.get('accuracy', 0) * 100:.1f}%", "Secondary", MUTED),
        ]
        for column, (label, value, caption, accent) in zip(row, metric_cards):
            with column:
                st.markdown(kpi(label, value, caption, accent), unsafe_allow_html=True)
        st.caption(
            f"Selected model: **{selected.get('name', data.get('model', '—'))}** · "
            f"test threshold {test.get('threshold', 0):.4f} · "
            f"scored on {test.get('support_total', 0):,} held-out transactions "
            f"({test.get('support_fraud', 0):,} fraudulent)."
        )

    st.write("")
    tabs = st.tabs(["Model comparison", "Confusion matrix", "ROC & PR curves", "Anomaly detection"])

    with tabs[0]:
        comparison = pd.DataFrame(data.get("comparison", []))
        if comparison.empty:
            st.info("No comparison data available.")
        else:
            st.caption(
                "Comparison metrics are computed on the **validation** split, which is also "
                "used for threshold selection. The selected model's test metrics are shown above."
            )
            display = comparison[
                ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "threshold"]
            ].rename(
                columns={
                    "model": "Model",
                    "accuracy": "Accuracy",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1",
                    "roc_auc": "ROC-AUC",
                    "pr_auc": "PR-AUC",
                    "threshold": "Threshold",
                }
            )
            st.dataframe(
                display,
                hide_index=True,
                column_config={
                    "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                    "Precision": st.column_config.NumberColumn(format="%.4f"),
                    "Recall": st.column_config.NumberColumn(format="%.4f"),
                    "F1": st.column_config.NumberColumn(format="%.4f"),
                    "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "Threshold": st.column_config.NumberColumn(format="%.4f"),
                },
            )

            melt = comparison.melt(
                id_vars="model",
                value_vars=["precision", "recall", "f1"],
                var_name="Metric",
                value_name="Score",
            )
            fig = go.Figure()
            for metric, color in (("precision", CYAN), ("recall", GREEN), ("f1", BLUE)):
                subset = melt[melt["Metric"] == metric]
                fig.add_trace(
                    go.Bar(
                        x=subset["model"],
                        y=subset["Score"],
                        name=metric.title(),
                        marker_color=color,
                        marker_line_width=0,
                    )
                )
            fig.update_layout(barmode="group", yaxis_range=[0, 1], yaxis_title="Score")
            st.plotly_chart(style_fig(fig, 330), config={"displayModeBar": False})

    with tabs[1]:
        confusion = selected.get("test_confusion", {})
        if not confusion:
            st.info("No confusion matrix available.")
        else:
            matrix = [
                [confusion.get("true_negatives", 0), confusion.get("false_positives", 0)],
                [confusion.get("false_negatives", 0), confusion.get("true_positives", 0)],
            ]
            fig = go.Figure(
                go.Heatmap(
                    z=matrix,
                    x=["Predicted legitimate", "Predicted fraud"],
                    y=["Actual legitimate", "Actual fraud"],
                    text=[[f"{value:,}" for value in row] for row in matrix],
                    texttemplate="%{text}",
                    colorscale=[[0, "#0B1424"], [1, "#1D4ED8"]],
                    showscale=False,
                    hovertemplate="%{y} → %{x}<br>%{z} transactions<extra></extra>",
                )
            )
            fig.update_layout(height=320, yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_fig(fig, 330, legend=False), config={"displayModeBar": False})

            tn, fp, fn, tp = (
                confusion.get("true_negatives", 0),
                confusion.get("false_positives", 0),
                confusion.get("false_negatives", 0),
                confusion.get("true_positives", 0),
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("False positives", f"{fp:,}", "Legitimate flagged for review")
            c2.metric("False negatives", f"{fn:,}", "Fraud missed")
            c3.metric("Caught fraud", f"{tp:,}", f"of {tp + fn:,} fraudulent")

    with tabs[2]:
        curves = selected.get("test_curves", {})
        roc = pd.DataFrame(curves.get("roc", []))
        pr = pd.DataFrame(curves.get("pr", []))

        left, right = st.columns(2)
        with left:
            st.markdown('<div class="panel-title">ROC curve</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="panel-sub">Test ROC-AUC {test.get("roc_auc", 0):.4f}</div>',
                unsafe_allow_html=True,
            )
            if roc.empty:
                st.info("ROC curve not available.")
            else:
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=roc["fpr"],
                        y=roc["tpr"],
                        mode="lines",
                        name="Model",
                        line=dict(color=CYAN, width=2.5),
                        fill="tozeroy",
                        fillcolor="rgba(34,211,238,.10)",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random",
                        line=dict(color="#475569", dash="dash", width=1),
                    )
                )
                fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
                st.plotly_chart(style_fig(fig, 340), config={"displayModeBar": False})

        with right:
            st.markdown('<div class="panel-title">Precision–recall curve</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="panel-sub">Test PR-AUC {test.get("pr_auc", 0):.4f}</div>',
                unsafe_allow_html=True,
            )
            if pr.empty:
                st.info("PR curve not available.")
            else:
                fig = go.Figure(
                    go.Scatter(
                        x=pr["recall"],
                        y=pr["precision"],
                        mode="lines",
                        line=dict(color=AMBER, width=2.5),
                        fill="tozeroy",
                        fillcolor="rgba(245,158,11,.10)",
                    )
                )
                fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1.02])
                st.plotly_chart(style_fig(fig, 340, legend=False), config={"displayModeBar": False})

        calibration = data.get("calibration", {})
        if calibration:
            st.caption(
                f"Probability calibration: **{calibration.get('method', '—')}** · "
                f"Brier score {calibration.get('brier_before')} → {calibration.get('brier_after')} "
                "(lower is better)."
            )

    with tabs[3]:
        anomaly = data.get("isolation_forest", {})
        metrics = anomaly.get("metrics", {})
        if not metrics:
            st.info("Isolation Forest evaluation not available.")
        else:
            cols = st.columns(4)
            cols[0].metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
            cols[1].metric("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}")
            cols[2].metric("Precision", f"{metrics.get('precision', 0):.3f}")
            cols[3].metric("Recall", f"{metrics.get('recall', 0):.3f}")
            st.markdown(
                f"<div class='notice notice-info'>{anomaly.get('note', '')}</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Isolation Forest is unsupervised: it ranks transactions by how unusual they look "
                "without using labels. It is used as a supporting signal, not the primary decision."
            )


def render_explainable_ai() -> None:
    page_header(
        "Explainable AI",
        "Which behaviours drive fraud risk, and why individual transactions were scored the way they were.",
    )
    data, error = api_get("/model-performance")
    if error:
        error_box(error)
        return

    dataset_banner(data.get("dataset", {}))
    importance = pd.DataFrame(data.get("shap_importance", []))

    left, right = st.columns([0.55, 0.45])
    with left:
        st.markdown('<div class="panel-title">Global fraud indicators</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-sub">Mean absolute SHAP value across held-out transactions.</div>',
            unsafe_allow_html=True,
        )
        if importance.empty:
            st.info("SHAP importance was not computed for this model.")
        else:
            top = importance.head(12).sort_values("importance")
            fig = go.Figure(
                go.Bar(
                    x=top["importance"],
                    y=top["label"],
                    orientation="h",
                    marker_color="rgba(99,102,241,.75)",
                    marker_line_width=0,
                    hovertemplate="%{y}<br>mean |SHAP| %{x:.4f}<extra></extra>",
                )
            )
            fig.update_layout(xaxis_title="Mean |SHAP| (impact on model output)", yaxis_title="")
            st.plotly_chart(style_fig(fig, 420, legend=False), config={"displayModeBar": False})

    with right:
        st.markdown('<div class="panel-title">How to read this</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="panel" style="font-size:.86rem; line-height:1.65; color:#C3D0E2;">
              <p><strong>SHAP</strong> splits the model's output for one transaction into a
              contribution per feature. Positive values push the risk score up; negative values
              push it down.</p>
              <p>The largest signals in this dataset are behavioural rather than personal:
              balance reconciliation gaps, accounts drained to zero, destinations that are never
              credited, and unusually large amounts.</p>
              <p style="color:{AMBER}; margin-bottom:0;">SHAP explains the model, not the world.
              A strong contribution is a reason to review a transaction — never proof of fraud.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="panel-title">Explain a stored prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-sub">Every prediction stores its top SHAP contributions at scoring time.</div>',
        unsafe_allow_html=True,
    )
    history, history_error = api_get("/transactions", {"limit": 100})
    if history_error:
        error_box(history_error)
        return

    items = [row for row in history["items"] if row.get("explanation")]
    if not items:
        st.markdown(
            '<div class="notice notice-info">No explained predictions yet. Score a transaction in '
            "Transaction Analysis first.</div>",
            unsafe_allow_html=True,
        )
        return

    labels = {
        row["id"]: f"#{row['id']} · {row['txn_type']} · {money(row['amount'])} · "
        f"risk {row['risk_score']:.0f} ({row['risk_level']})"
        for row in items
    }
    selected_id = st.selectbox("Prediction", list(labels), format_func=labels.get)
    selected = next(row for row in items if row["id"] == selected_id)

    left, right = st.columns([0.5, 0.5])
    with left:
        st.markdown(
            f"<div class='panel'><div class='panel-title'>Decision #{selected['id']} "
            f"{badge(selected['risk_level'])}</div>"
            f"<div class='panel-sub'>Fraud probability {selected['calibrated_probability']:.3f} · "
            f"threshold {selected.get('decision_threshold') or 0:.2f}</div>",
            unsafe_allow_html=True,
        )
        for reason in selected.get("reasons", []):
            st.markdown(f'<div class="reason">{reason}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        explanation = pd.DataFrame(selected.get("explanation", []))
        if not explanation.empty:
            explanation = explanation.sort_values("contribution")
            colors = [RED if value > 0 else CYAN for value in explanation["contribution"]]
            fig = go.Figure(
                go.Bar(
                    x=explanation["contribution"],
                    y=explanation["label"],
                    orientation="h",
                    marker_color=colors,
                    marker_line_width=0,
                )
            )
            fig.update_layout(xaxis_title="SHAP contribution", yaxis_title="")
            st.plotly_chart(style_fig(fig, 380, legend=False), config={"displayModeBar": False})

    st.caption(
        "Explanations are generated with SHAP on the active model. They describe model reasoning "
        "for this input and are not evidence of criminal activity."
    )


# --------------------------------------------------------------------------- #
# Sidebar + routing
# --------------------------------------------------------------------------- #
def sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
              <div class="brand-mark">🛡️</div>
              <div>
                <div class="brand-name">Sentinel AI</div>
                <div class="brand-sub">Fraud Intelligence</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Transaction Analysis",
                "Fraud Monitoring",
                "Model Performance",
                "Explainable AI",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        health, health_error = api_get("/health")
        if health_error or not health:
            st.markdown(
                f"<div class='sidebar-meta'><span class='dot' style='background:{RED}'></span>"
                "API offline</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Expected at {API_URL}")
        else:
            color = GREEN if health.get("status") == "ok" else AMBER
            model_ok = health.get("model_loaded")
            st.markdown(
                f"""
                <div class="sidebar-meta">
                  <span class="dot" style="background:{color}"></span>
                  {health.get('status', 'unknown').title()} · API online<br>
                  <span style="color:#64748B;">Model</span>
                  {health.get('model') or 'not loaded'}<br>
                  <span style="color:#64748B;">Dataset</span>
                  {health.get('dataset_tag') or '—'}<br>
                  <span style="color:#64748B;">Version</span>
                  {str(health.get('model_version') or '—')[:28]}
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not model_ok:
                st.warning("No model loaded. Train one first.", icon="⚠️")

        st.write("")
        if st.button("Refresh data", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        st.markdown(
            f"""
            <div class="sidebar-meta">
              <a href="{API_URL}/docs" target="_blank">API documentation ↗</a><br>
              Risk bands: 0–30 low · 31–70 medium · 71–100 high<br>
              Educational prototype
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page


def main() -> None:
    page = sidebar()

    if page == "Overview":
        render_overview()
    elif page == "Transaction Analysis":
        render_transaction_analysis()
    elif page == "Fraud Monitoring":
        render_monitoring()
    elif page == "Model Performance":
        render_model_performance()
    elif page == "Explainable AI":
        render_explainable_ai()

    st.markdown(
        "<div class='footer'>Sentinel AI · machine-learning prototype for financial transaction "
        "fraud detection. Trained on the public PaySim simulation (or clearly-labelled synthetic "
        "demo data). Predictions are decision support for human review and must never be treated "
        "as proof of fraud.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
