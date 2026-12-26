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
    sidebar_hover: str = "#312E81"
    sidebar_text: str = "#F8FAFC"
    sidebar_nav_text: str = "#E0E7FF"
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

FONT_FAMILY = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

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


def get_sidebar_logo_svg() -> str:
    """Return an inline SVG logo with InsightX wordmark and tagline for st.logo()."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 58" width="240" height="54">'
        '<rect x="0" y="6" width="42" height="42" rx="10" fill="#4F46E5"/>'
        '<path d="M11 36 V26 M21 36 V18 M31 36 V22" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round"/>'
        '<text x="54" y="29" fill="#F8FAFC" font-family="Inter, Segoe UI, sans-serif" '
        'font-size="24" font-weight="700" letter-spacing="-0.3">InsightX</text>'
        '<text x="54" y="47" fill="#C7D2FE" font-family="Inter, Segoe UI, sans-serif" '
        'font-size="12.5" font-weight="500">AI Business Analytics</text>'
        "</svg>"
    )


def get_sidebar_icon_svg() -> str:
    """Return a compact square SVG icon used when the sidebar is collapsed."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 42 42" width="32" height="32">'
        '<rect x="0" y="0" width="42" height="42" rx="10" fill="#4F46E5"/>'
        '<path d="M11 30 V20 M21 30 V12 M31 30 V16" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round"/>'
        "</svg>"
    )


def register_indigo_plotly_template() -> str:
    """Register and activate the Indigo Analytics Plotly template with readable typography."""
    template = go.layout.Template(
        layout=go.Layout(
            colorway=list(CHART_COLORS),
            font=dict(
                family=FONT_FAMILY,
                color=PALETTE.text_primary,
                size=15,
            ),
            paper_bgcolor=PALETTE.card_bg,
            plot_bgcolor=PALETTE.card_bg,
            title=dict(
                font=dict(size=22, color=PALETTE.text_primary, family=FONT_FAMILY),
                x=0.02,
                xanchor="left",
            ),
            xaxis=dict(
                showgrid=True,
                gridcolor=PALETTE.grid,
                zerolinecolor=PALETTE.grid,
                linecolor=PALETTE.card_border,
                tickfont=dict(size=14, color=PALETTE.text_secondary, family=FONT_FAMILY),
                title=dict(font=dict(size=16, color=PALETTE.text_primary, family=FONT_FAMILY)),
                automargin=True,
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor=PALETTE.grid,
                zerolinecolor=PALETTE.grid,
                linecolor=PALETTE.card_border,
                tickfont=dict(size=14, color=PALETTE.text_secondary, family=FONT_FAMILY),
                title=dict(font=dict(size=16, color=PALETTE.text_primary, family=FONT_FAMILY)),
                automargin=True,
            ),
            legend=dict(
                bgcolor="rgba(255,255,255,0.95)",
                bordercolor=PALETTE.card_border,
                borderwidth=1,
                font=dict(size=14, color=PALETTE.text_primary, family=FONT_FAMILY),
            ),
            hoverlabel=dict(
                bgcolor=PALETTE.sidebar_bg,
                font_color=PALETTE.sidebar_text,
                font_size=14,
                font_family=FONT_FAMILY,
            ),
            margin=dict(l=64, r=32, t=88, b=62),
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
    height: int = 470,
) -> go.Figure:
    """Apply consistent Indigo Analytics styling and title/subtitle to any Plotly figure."""
    register_indigo_plotly_template()
    full_title = (
        f"{title}<br><span style='font-size:14px;color:{PALETTE.text_secondary};font-weight:400;'>{subtitle}</span>"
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
    """Return custom CSS implementing the Indigo Analytics typography, sidebar, and responsive layout."""
    p = PALETTE
    return f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Global Inter typography & 17px body text */
        html, body, .stApp, [class*="css"] {{
            font-family: {FONT_FAMILY};
        }}
        .stApp {{
            background-color: {p.page_bg};
            color: {p.text_primary};
            font-size: 17px;
            line-height: 1.6;
        }}
        .main .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.75rem;
            max-width: 1340px;
        }}
        .main p,
        .main li,
        .main [data-testid="stMarkdownContainer"] p,
        .main [data-testid="stMarkdownContainer"] li,
        .main [data-testid="stText"] {{
            font-size: 17px !important;
            line-height: 1.6;
            color: {p.text_primary};
        }}
        .main label,
        .main [data-testid="stWidgetLabel"] p {{
            font-size: 16px !important;
            font-weight: 600;
            color: {p.text_primary};
        }}
        h1 {{
            font-size: 34px !important;
            font-weight: 700 !important;
            line-height: 1.2 !important;
            color: {p.text_primary};
        }}
        h2, h3,
        .main [data-testid="stHeading"] h2,
        .main [data-testid="stHeading"] h3 {{
            font-size: 24px !important;
            font-weight: 700 !important;
            line-height: 1.3 !important;
            color: {p.text_primary};
            margin-top: 1.15rem;
            margin-bottom: 0.65rem;
        }}

        /* Sidebar container & top header */
        section[data-testid="stSidebar"] {{
            background-color: {p.sidebar_bg};
            color: {p.sidebar_text};
            border-right: 1px solid {p.sidebar_hover};
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
            padding: 1.1rem 1rem 0.65rem 1rem;
            border-bottom: 1px solid rgba(224, 231, 255, 0.14);
            margin-bottom: 0.45rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarLogo"] {{
            height: auto !important;
            max-height: 54px !important;
            width: auto !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg {{
            color: {p.sidebar_nav_text} !important;
            fill: {p.sidebar_nav_text} !important;
        }}

        /* st.navigation grouped headings */
        section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {{
            font-size: 12px !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #A5B4FC !important;
            padding: 0.75rem 0.85rem 0.25rem 0.85rem !important;
            margin-top: 0.2rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavItems"] {{
            padding: 0.25rem 0.65rem !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{
            border-color: rgba(224, 231, 255, 0.14) !important;
            margin: 0.5rem 0.85rem !important;
        }}

        /* st.navigation menu items: 17px, ~44px high, rounded, evenly spaced */
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{
            min-height: 44px !important;
            display: flex !important;
            align-items: center !important;
            gap: 0.65rem !important;
            padding: 0.5rem 0.85rem !important;
            margin: 0.2rem 0 !important;
            border-radius: 10px !important;
            color: {p.sidebar_nav_text} !important;
            font-size: 17px !important;
            font-weight: 500 !important;
            transition: background-color 0.15s ease, color 0.15s ease;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span,
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] p {{
            font-size: 17px !important;
            color: {p.sidebar_nav_text} !important;
            line-height: 1.3 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {{
            background-color: {p.sidebar_hover} !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover span,
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover p {{
            color: #FFFFFF !important;
        }}
        /* Active page state */
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{
            background-color: {p.primary} !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            box-shadow: 0 2px 6px rgba(79, 70, 229, 0.45);
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] span,
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] p {{
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}

        /* Sidebar general text & headings */
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
            color: {p.sidebar_nav_text} !important;
        }}
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {{
            font-size: 18px !important;
            font-weight: 700 !important;
            margin-top: 0.4rem !important;
        }}

        /* Readable sidebar filters, dropdowns, date inputs */
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
        section[data-testid="stSidebar"] [data-testid="stDateInput"] > div > div,
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] textarea {{
            background-color: {p.card_bg} !important;
            color: {p.text_primary} !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-size: 15px !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] span,
        section[data-testid="stSidebar"] div[data-baseweb="select"] div,
        section[data-testid="stSidebar"] [data-testid="stDateInput"] input {{
            color: {p.text_primary} !important;
            font-size: 15px !important;
        }}
        section[data-testid="stSidebar"] span[data-baseweb="tag"] {{
            background-color: #EEF2FF !important;
            color: {p.sidebar_bg} !important;
            border: 1px solid #C7D2FE !important;
        }}
        section[data-testid="stSidebar"] span[data-baseweb="tag"] span {{
            color: {p.sidebar_bg} !important;
            font-size: 13px !important;
            font-weight: 600 !important;
        }}

        /* Dropdown popovers & date-picker menus across the app */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] ul,
        div[data-baseweb="popover"] li,
        [role="listbox"],
        [role="option"] {{
            background-color: {p.card_bg} !important;
            color: {p.text_primary} !important;
            font-size: 15px !important;
        }}
        [role="option"]:hover {{
            background-color: #EEF2FF !important;
            color: {p.primary} !important;
        }}

        /* Main area inputs, dropdowns, multiselects */
        .main div[data-baseweb="select"] > div,
        .main input,
        .main textarea {{
            background-color: {p.card_bg} !important;
            color: {p.text_primary} !important;
            border-color: {p.card_border} !important;
            font-size: 16px !important;
        }}

        /* Primary buttons & download buttons */
        .stButton > button[kind="primary"],
        .stButton > button {{
            background-color: {p.primary};
            color: #FFFFFF !important;
            border: 1px solid {p.primary};
            border-radius: 8px;
            font-size: 16px !important;
            font-weight: 600;
            min-height: 44px;
            padding: 0.5rem 1.1rem;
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
            font-size: 16px !important;
            font-weight: 600;
            min-height: 44px;
        }}

        /* Sidebar DB status footer */
        .ix-sidebar-footer {{
            margin-top: 1.25rem;
            padding: 0.75rem 0.85rem;
            background-color: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(224, 231, 255, 0.18);
            border-radius: 10px;
            font-size: 13.5px;
            line-height: 1.45;
            color: {p.sidebar_nav_text};
        }}
        .ix-sidebar-footer-title {{
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 0.25rem;
            font-size: 13.5px;
        }}
        .ix-sidebar-footer-meta {{
            color: {p.sidebar_muted};
            font-size: 12.5px;
            word-break: break-word;
        }}

        /* Cards & KPI containers */
        .ix-card {{
            background-color: {p.card_bg};
            border: 1px solid {p.card_border};
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }}
        .ix-kpi-label {{
            font-size: 15px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {p.text_secondary};
            margin-bottom: 0.35rem;
        }}
        .ix-kpi-value {{
            font-size: 24px;
            font-weight: 700;
            color: {p.text_primary};
            line-height: 1.25;
            word-break: break-word;
        }}
        .ix-kpi-sub {{
            font-size: 14px;
            color: {p.text_secondary};
            margin-top: 0.4rem;
        }}
        .ix-page-header {{
            border-bottom: 2px solid {p.card_border};
            padding-bottom: 0.85rem;
            margin-bottom: 1.4rem;
        }}
        .ix-page-title {{
            font-size: 34px;
            font-weight: 700;
            color: {p.text_primary};
            line-height: 1.2;
            margin: 0;
        }}
        .ix-page-subtitle {{
            font-size: 17px;
            color: {p.text_secondary};
            margin-top: 0.35rem;
            line-height: 1.5;
        }}

        /* Accessible badges with icon + label (never color alone) */
        .ix-badge {{
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 6px;
            font-size: 14px;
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

        /* Responsive adjustments for small screens */
        @media (max-width: 768px) {{
            .main .block-container {{
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
                padding-top: 1rem !important;
            }}
            .ix-page-title, h1 {{
                font-size: 26px !important;
            }}
            h2, h3 {{
                font-size: 21px !important;
            }}
            .ix-kpi-value {{
                font-size: 22px !important;
            }}
            .ix-kpi-label {{
                font-size: 14px !important;
            }}
            [data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap !important;
                gap: 0.6rem !important;
            }}
            [data-testid="stColumn"] {{
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }}
            .stDataFrame {{
                overflow-x: auto !important;
            }}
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


def sidebar_db_footer_html(
    is_ready: bool,
    db_filename: str,
    row_count: int | None = None,
) -> str:
    """Render a compact database status footer inside the sidebar."""
    status_text = "✓ Connected" if is_ready else "✕ Unavailable"
    status_color = "#86EFAC" if is_ready else "#FCA5A5"
    rows_line = f"{row_count:,} active records" if row_count is not None else "No active records"
    return (
        '<div class="ix-sidebar-footer">'
        '<div class="ix-sidebar-footer-title">Database Status</div>'
        f'<div style="color:{status_color};font-weight:600;margin-bottom:0.2rem;">{status_text}</div>'
        f'<div class="ix-sidebar-footer-meta">{html.escape(db_filename)} · {html.escape(rows_line)}</div>'
        "</div>"
    )
