"""Tests for Indigo Analytics theme, config, Dockerfile, and all 6 Plotly chart builders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.config import PROJECT_ROOT
from src.exceptions import VisualizationError
from src.visualization.charts import (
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
    PALETTE,
    get_indigo_css,
    get_sidebar_logo_svg,
    kpi_card_html,
    register_indigo_plotly_template,
    sidebar_db_footer_html,
    status_badge_html,
)


def test_indigo_theme_palette_and_streamlit_config() -> None:
    assert PALETTE.primary == "#4F46E5"
    assert PALETTE.page_bg == "#F8FAFC"
    assert PALETTE.card_bg == "#FFFFFF"
    assert PALETTE.card_border == "#E2E8F0"
    assert PALETTE.sidebar_bg == "#1E1B4B"
    assert PALETTE.sidebar_hover == "#312E81"
    assert PALETTE.sidebar_nav_text == "#E0E7FF"
    assert PALETTE.sidebar_text == "#F8FAFC"
    assert PALETTE.text_primary == "#0F172A"
    assert PALETTE.text_secondary == "#475569"
    assert PALETTE.success == "#15803D"
    assert PALETTE.warning == "#B45309"
    assert PALETTE.error == "#B91C1C"

    assert CHART_COLORS == (
        "#4F46E5",
        "#0F766E",
        "#B45309",
        "#BE185D",
        "#0369A1",
        "#6D28D9",
    )

    config_text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'primaryColor = "#4F46E5"' in config_text
    assert 'backgroundColor = "#F8FAFC"' in config_text
    assert 'secondaryBackgroundColor = "#FFFFFF"' in config_text
    assert "Inter" in config_text

    css = get_indigo_css()
    for expected_token in (
        "17px",
        "34px",
        "24px",
        "30px",
        "15px",
        "44px",
        "#312E81",
        "#E0E7FF",
        "#4F46E5",
        "Inter",
        "@media (max-width: 768px)",
        "stSidebarNavLink",
        "stNavSectionHeader",
    ):
        assert expected_token in css

    assert "InsightX" in get_sidebar_logo_svg()
    assert "Database Status" in sidebar_db_footer_html(True, "insightx.db", 100)

    dockerfile_text = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert ".streamlit" in dockerfile_text
    assert "app/streamlit_app.py" in dockerfile_text

    # Accessible badges always contain both icon and text label
    badge = status_badge_html("success", "Safe Query")
    assert "✓" in badge and "Safe Query" in badge
    assert "ix-kpi-value" in kpi_card_html("Revenue", "₹1,000.00")

    import plotly.io as pio

    tpl_name = register_indigo_plotly_template()
    tpl_layout = pio.templates[tpl_name].layout
    assert tpl_layout.font.size == 15
    assert tpl_layout.title.font.size == 22
    assert tpl_layout.xaxis.title.font.size == 16
    assert tpl_layout.legend.font.size == 14


def test_all_six_plotly_chart_builders_and_heatmap_scales() -> None:
    df = pd.DataFrame(
        {
            "month": ["2025-01", "2025-02", "2025-03", "2025-04"],
            "category": ["Optics", "Sensors", "Optics", "Sensors"],
            "revenue": [1200.0, 1800.0, 1500.0, 2200.0],
            "age": [25, 34, 41, 29],
        }
    )

    bar_fig = build_bar_chart(df, "category", "revenue", "Which category sells more?")
    assert isinstance(bar_fig, go.Figure)
    assert "Business Question:" in bar_fig.layout.title.text

    line_fig = build_line_chart(df, "month", "revenue", "How does revenue trend?")
    assert isinstance(line_fig, go.Figure)

    hist_fig = build_histogram_chart(df, "revenue", "How is revenue distributed?")
    assert isinstance(hist_fig, go.Figure)

    box_fig = build_box_chart(df, "category", "revenue", "How does spread vary?")
    assert isinstance(box_fig, go.Figure)

    scatter_fig = build_scatter_chart(df, "age", "revenue", "Does age relate to revenue?")
    assert isinstance(scatter_fig, go.Figure)

    corr_matrix = df[["revenue", "age"]].corr()
    corr_hm = build_heatmap_chart(corr_matrix, "Which metrics correlate?", "Correlation", is_correlation=True)
    assert corr_hm.data[0].zmid == 0.0
    assert corr_hm.data[0].zmin == -1.0
    assert corr_hm.data[0].zmax == 1.0
    assert len(corr_hm.data[0].colorscale) == len(CORRELATION_COLORSCALE)

    count_matrix = pd.DataFrame({"Optics": [10, 20], "Sensors": [15, 25]}, index=["North", "South"])
    seq_hm = build_heatmap_chart(count_matrix, "Where are orders concentrated?", "Counts", is_correlation=False)
    assert seq_hm.data[0].zmid is None
    assert len(seq_hm.data[0].colorscale) == len(INDIGO_SEQUENTIAL_COLORSCALE)

    assert build_auto_chart(df[["month", "revenue"]], "Trend?") is not None


def test_chart_builders_raise_on_empty_or_missing_columns() -> None:
    with pytest.raises(VisualizationError):
        build_bar_chart(pd.DataFrame(), "a", "b", "Q?")

    with pytest.raises(VisualizationError, match="Missing column"):
        build_line_chart(pd.DataFrame({"a": [1, 2]}), "a", "missing_y", "Q?")
