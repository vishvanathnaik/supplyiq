"""Shared UI helpers: theme, CSS, KPI cards, Plotly template, formatting, cached data access."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import plotly.io as pio  # noqa: E402
import streamlit as st  # noqa: E402

from supplyiq.services import analytics as an  # noqa: E402

# Validated reference palette (dataviz skill) – categorical slots in fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
URGENCY_COLOR = {"Critical": STATUS["critical"], "High": STATUS["serious"], "Medium": STATUS["warning"],
                 "Low": "#9c9c9c"}
URGENCY_ICON = {"Critical": "⛔", "High": "▲", "Medium": "●", "Low": "○"}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"

pio.templates["supplyiq"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, -apple-system, Segoe UI, Roboto, sans-serif", size=13, color=INK),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES,
    xaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=INK2), title_font=dict(color=INK2)),
    yaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=INK2), title_font=dict(color=INK2)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK2)),
    margin=dict(l=10, r=10, t=40, b=10), hoverlabel=dict(bgcolor="white", font_size=12),
    hovermode="x unified", title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
))
pio.templates.default = "supplyiq"

CSS = """
<style>
html, body, [class*="css"] { font-family: Inter, -apple-system, "Segoe UI", Roboto, sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }
h1 { font-size: 1.65rem !important; font-weight: 650 !important; letter-spacing: -0.01em; margin-bottom: 0 !important; }
h2, h3 { font-weight: 600 !important; letter-spacing: -0.005em; }
.siq-sub { color: #666; font-size: 0.92rem; margin: 0.1rem 0 1.1rem 0; }
.siq-card { background: #fff; border: 1px solid #e7e7e7; border-radius: 10px; padding: 14px 16px 12px 16px;
            height: 100%; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.siq-card .lbl { color: #666; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .04em; font-weight: 600; }
.siq-card .val { color: #191919; font-size: 1.55rem; font-weight: 650; margin-top: 4px; line-height: 1.2; }
.siq-card .note { color: #666; font-size: 0.8rem; margin-top: 4px; }
.siq-pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
            border: 1px solid #e7e7e7; color: #191919; background: #f6f7f9; }
.siq-banner { background: #f4f8fe; border: 1px solid #cce3fd; border-radius: 8px; padding: 8px 12px; color: #0e3d7e;
              font-size: 0.85rem; margin-bottom: 0.8rem; }
section[data-testid="stSidebar"] { background: #fafbfc; border-right: 1px solid #eceef1; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid #e7e7e7; border-radius: 10px; padding: 10px 14px; }
div[data-testid="stMetricValue"] > div { font-size: 1.5rem; white-space: normal; overflow-wrap: anywhere; }
div[data-testid="stMetricLabel"] p { white-space: normal; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
</style>
"""


def page_header(title: str, subtitle: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"# {title}")
    st.markdown(f'<div class="siq-sub">{subtitle}</div>', unsafe_allow_html=True)


def synthetic_banner() -> None:
    st.markdown('<div class="siq-banner">Demonstration environment – all figures are calculated from a '
                '<b>synthetic</b>, reproducible dataset (seed 42). They illustrate the method, not real business '
                'results.</div>', unsafe_allow_html=True)


def kpi_card(col, label: str, value: str, note: str = "") -> None:
    col.markdown(f'<div class="siq-card"><div class="lbl">{label}</div><div class="val">{value}</div>'
                 f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


def eur(v, digits: int = 0) -> str:
    if v is None or pd.isna(v):
        return "–"
    sign = "−" if v < 0 else ""
    v = abs(v)
    if v >= 1e6:
        return f"{sign}€{v / 1e6:,.2f}m"
    if v >= 1e4:
        return f"{sign}€{v / 1e3:,.0f}k"
    return f"{sign}€{v:,.{digits}f}"


def pct(v, digits: int = 1) -> str:
    return "–" if v is None or pd.isna(v) else f"{v:.{digits}%}"


def fdate(v, empty: str = "–") -> str:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return empty
    return pd.Timestamp(v).strftime("%Y-%m-%d")


def num(v, digits: int = 0) -> str:
    return "–" if v is None or pd.isna(v) else f"{v:,.{digits}f}"


@st.cache_resource(show_spinner="Loading planning data…")
def _context(run_id: str):
    return an.get_context(force_reload=True)


def context():
    run = an.latest_run()
    if run is None:
        st.error("No planning run found. Run `python -m supplyiq.services.pipeline` (or use Data Management → "
                 "Reset demonstration data).")
        st.stop()
    return _context(run["run_id"])


def fig_style(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height)
    if title:
        has_legend = fig.layout.showlegend is not False and sum(
            1 for t in fig.data if t.showlegend is not False and t.name) > 1
        fig.update_layout(title=dict(text=title, y=0.98, yanchor="top", yref="container"),
                          margin=dict(t=78 if has_legend else 46))
        if has_legend:
            fig.update_layout(legend=dict(y=1.0, yanchor="bottom", yref="paper"))
    return fig


def download_button(df: pd.DataFrame, label: str, filename: str, key: str | None = None) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv", key=key)
