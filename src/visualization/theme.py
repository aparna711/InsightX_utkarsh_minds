"""Single-source Indigo Analytics theme for Streamlit UI and Plotly charts."""

from __future__ import annotations

import html
from dataclasses import dataclass

import plotly.graph_objects as go
import plotly.io as pio


@dataclass(frozen=True)
class IndigoPalette:
    """Centralized Indigo Analytics color tokens."""

    primary: str = "#4F46E5"
    primary_hover: str = "#4338CA"
    page_bg: str = "#F8FAFC"
    card_bg: str = "#FFFFFF"
    card_border: str = "#E2E8F0"
    sidebar_bg: str = "#1E1B4B"
    sidebar_text: str = "#F8FAFC"
    sidebar_muted: str = "#C7D2FE"
    text_primary: str = "#0F172A"
    text_secondary: str = "#475569"
    success: str = "#15803D"
    success_bg: str = "#DCFCE7"
    warning: str = "#B45309"
    warning_bg: str = "#FEF3C7"
    error: str = "#B91C1C"
    error_bg: str = "#FEE2E2"
    grid: str = "#E2E8F0"


PALETTE = IndigoPalette()

CHART_COLORS: tuple[str, ...] = (
    "#4F46E5",
    "#0F766E",
    "#B45309",
    "#BE185D",
    "#0369A1",
    "#6D28D9",
)

# Diverging blue-white-red scale centered at zero for correlations
CORRELATION_COLORSCALE: list[list[object]] = [
    [0.0, "#1D4ED8"],
    [0.25, "#93C5FD"],
    [0.5, "#FFFFFF"],
    [0.75, "#FCA5A5"],
    [1.0, "#B91C1C"],
]

# Single-hue indigo sequential scale for amounts or counts
INDIGO_SEQUENTIAL_COLORSCALE: list[list[object]] = [
    [0.0, "#EEF2FF"],
    [0.25, "#C7D2FE"],
    [0.5, "#818CF8"],
    [0.75, "#4F46E5"],
    [1.0, "#312E81"],
]

INDIGO_TEMPLATE_NAME = "indigo_analytics"


def register_indigo_plotly_template() -> str:
    """Register and activate the Indigo Analytics Plotly template."""
    template = go.layout.Template(
        layout=go.Layout(
            colorway=list(CHART_COLORS),
            font=dict(
                family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
                color=PALETTE.text_primary,
                size=13,
            ),
            paper_bgcolor=PALETTE.card_bg,
            plot_bgcolor=PALETTE.card_bg,
            title=dict(
                font=dict(size=16, color=PALETTE.text_primary),
                x=0.02,
                xanchor="left",
            ),
            xaxis=dict(
                showgrid=True,
                gridcolor=PALETTE.grid,
                zerolinecolor=PALETTE.grid,
                linecolor=PALETTE.card_border,
                tickfont=dict(color=PALETTE.text_secondary),
                title=dict(font=dict(color=PALETTE.text_primary)),
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor=PALETTE.grid,
                zerolinecolor=PALETTE.grid,
                linecolor=PALETTE.card_border,
                tickfont=dict(color=PALETTE.text_secondary),
                title=dict(font=dict(color=PALETTE.text_primary)),
            ),
            legend=dict(
                bgcolor="rgba(255,255,255,0.9)",
                bordercolor=PALETTE.card_border,
                borderwidth=1,
                font=dict(color=PALETTE.text_primary),
            ),
            hoverlabel=dict(
                bgcolor=PALETTE.sidebar_bg,
                font_color=PALETTE.sidebar_text,
            ),
            margin=dict(l=56, r=28, t=72, b=52),
        )
    )
    pio.templates[INDIGO_TEMPLATE_NAME] = template
    pio.templates.default = INDIGO_TEMPLATE_NAME
    return INDIGO_TEMPLATE_NAME


def apply_indigo_layout(
    fig: go.Figure,
    title: str,
    subtitle: str | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 440,
) -> go.Figure:
    """Apply consistent Indigo Analytics styling and title/subtitle to any Plotly figure."""
    register_indigo_plotly_template()
    full_title = (
        f"{title}<br><span style='font-size:12px;color:{PALETTE.text_secondary};'>{subtitle}</span>"
        if subtitle
        else title
    )
    fig.update_layout(
        template=INDIGO_TEMPLATE_NAME,
        title=dict(text=full_title),
        height=height,
        colorway=list(CHART_COLORS),
    )
    if xaxis_title:
        fig.update_xaxes(title_text=xaxis_title)
    if yaxis_title:
        fig.update_yaxes(title_text=yaxis_title)
    return fig


def get_indigo_css() -> str:
    """Return custom CSS implementing the Indigo Analytics design system."""
    p = PALETTE
    return f"""
    <style>
        /* Page background & main typography */
        .stApp {{
            background-color: {p.page_bg};
            color: {p.text_primary};
        }}
        .main .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }}
        h1, h2, h3, h4, p, li, label {{
            color: {p.text_primary};
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {p.sidebar_bg};
            color: {p.sidebar_text};
            border-right: 1px solid #312E81;
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {{
            color: {p.sidebar_text} !important;
        }}
        /* Ensure sidebar inputs/selects stay crisp and readable */
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] textarea {{
            background-color: {p.card_bg} !important;
            color: {p.text_primary} !important;
            border: 1px solid {p.card_border} !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] span,
        section[data-testid="stSidebar"] div[data-baseweb="select"] div {{
            color: {p.text_primary} !important;
        }}

        /* Main area inputs, dropdowns, multiselects */
        .main div[data-baseweb="select"] > div,
        .main input,
        .main textarea {{
            background-color: {p.card_bg} !important;
            color: {p.text_primary} !important;
            border-color: {p.card_border} !important;
        }}

        /* Primary buttons */
        .stButton > button[kind="primary"],
        .stButton > button {{
            background-color: {p.primary};
            color: #FFFFFF !important;
            border: 1px solid {p.primary};
            border-radius: 8px;
            font-weight: 600;
            padding: 0.45rem 1rem;
        }}
        .stButton > button:hover {{
            background-color: {p.primary_hover};
            border-color: {p.primary_hover};
        }}
        .stDownloadButton > button {{
            background-color: {p.card_bg};
            color: {p.primary} !important;
            border: 1px solid {p.primary};
            border-radius: 8px;
            font-weight: 600;
        }}

        /* Cards & KPI containers */
        .ix-card {{
            background-color: {p.card_bg};
            border: 1px solid {p.card_border};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .ix-kpi-label {{
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {p.text_secondary};
            margin-bottom: 0.3rem;
        }}
        .ix-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {p.text_primary};
            line-height: 1.2;
        }}
        .ix-kpi-sub {{
            font-size: 0.82rem;
            color: {p.text_secondary};
            margin-top: 0.35rem;
        }}
        .ix-page-header {{
            border-bottom: 2px solid {p.card_border};
            padding-bottom: 0.65rem;
            margin-bottom: 1.25rem;
        }}
        .ix-page-title {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {p.text_primary};
            margin: 0;
        }}
        .ix-page-subtitle {{
            font-size: 0.95rem;
            color: {p.text_secondary};
            margin-top: 0.25rem;
        }}

        /* Accessible badges with icon + label (never color alone) */
        .ix-badge {{
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            font-size: 0.80rem;
            font-weight: 600;
        }}
        .ix-badge-success {{
            background-color: {p.success_bg};
            color: {p.success};
            border: 1px solid {p.success};
        }}
        .ix-badge-warning {{
            background-color: {p.warning_bg};
            color: {p.warning};
            border: 1px solid {p.warning};
        }}
        .ix-badge-error {{
            background-color: {p.error_bg};
            color: {p.error};
            border: 1px solid {p.error};
        }}
    </style>
    """


def kpi_card_html(label: str, value: str, subtitle: str | None = None) -> str:
    """Build accessible HTML for a styled KPI card."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    sub_html = f'<div class="ix-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    return (
        '<div class="ix-card">'
        f'<div class="ix-kpi-label">{safe_label}</div>'
        f'<div class="ix-kpi-value">{safe_value}</div>'
        f"{sub_html}"
        "</div>"
    )


def status_badge_html(status: str, label: str) -> str:
    """Render an accessible status pill combining icon + text label."""
    status_norm = status.lower()
    if status_norm == "success":
        icon, cls = "✓", "ix-badge-success"
    elif status_norm == "warning":
        icon, cls = "▲", "ix-badge-warning"
    else:
        icon, cls = "✕", "ix-badge-error"
    return f'<span class="ix-badge {cls}">{icon} {html.escape(label)}</span>'


def page_header_html(title: str, subtitle: str) -> str:
    """Render consistent page heading and subtitle."""
    return (
        '<div class="ix-page-header">'
        f'<div class="ix-page-title">{html.escape(title)}</div>'
        f'<div class="ix-page-subtitle">{html.escape(subtitle)}</div>'
        "</div>"
    )
