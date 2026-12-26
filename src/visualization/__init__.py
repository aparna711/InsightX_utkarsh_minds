"""Indigo Analytics theme tokens and Plotly visualization helpers."""

from src.visualization.charts import (
    VisualizationManager,
    build_auto_chart,
    build_bar_chart,
    build_box_chart,
    build_heatmap_chart,
    build_histogram_chart,
    build_line_chart,
    build_scatter_chart,
)
from src.visualization.theme import (
    CHART_COLORS,
    CORRELATION_COLORSCALE,
    INDIGO_SEQUENTIAL_COLORSCALE,
    INDIGO_TEMPLATE_NAME,
    PALETTE,
    IndigoPalette,
    apply_indigo_layout,
    get_indigo_css,
    kpi_card_html,
    page_header_html,
    register_indigo_plotly_template,
    status_badge_html,
)

__all__ = [
    "CHART_COLORS",
    "CORRELATION_COLORSCALE",
    "INDIGO_SEQUENTIAL_COLORSCALE",
    "INDIGO_TEMPLATE_NAME",
    "IndigoPalette",
    "PALETTE",
    "VisualizationManager",
    "apply_indigo_layout",
    "build_auto_chart",
    "build_bar_chart",
    "build_box_chart",
    "build_heatmap_chart",
    "build_histogram_chart",
    "build_line_chart",
    "build_scatter_chart",
    "get_indigo_css",
    "kpi_card_html",
    "page_header_html",
    "register_indigo_plotly_template",
    "status_badge_html",
]
