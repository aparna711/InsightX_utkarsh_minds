"""Reusable Plotly chart builders styled with the Indigo Analytics theme."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.exceptions import VisualizationError
from src.visualization.theme import (
    CHART_COLORS,
    CORRELATION_COLORSCALE,
    INDIGO_SEQUENTIAL_COLORSCALE,
    apply_indigo_layout,
    register_indigo_plotly_template,
)


def _ensure_columns(df: pd.DataFrame, cols: list[str]) -> None:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise VisualizationError("Cannot build chart from an empty DataFrame.")
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise VisualizationError(f"Missing column(s) for chart: {', '.join(missing)}")


def build_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    business_question: str,
    title: str | None = None,
    color_col: str | None = None,
    horizontal: bool = False,
) -> go.Figure:
    """Build an Indigo-themed bar chart answering a stated business question."""
    req = [x_col, y_col] + ([color_col] if color_col else [])
    _ensure_columns(df, req)
    register_indigo_plotly_template()

    orientation = "h" if horizontal else "v"
    x_arg, y_arg = (y_col, x_col) if horizontal else (x_col, y_col)
    fig = px.bar(
        df,
        x=x_arg,
        y=y_arg,
        color=color_col,
        orientation=orientation,
        color_discrete_sequence=list(CHART_COLORS),
    )
    if color_col is None:
        fig.update_traces(marker_color=CHART_COLORS[0])

    return apply_indigo_layout(
        fig,
        title=title or f"{y_col} by {x_col}",
        subtitle=f"Business Question: {business_question}",
        xaxis_title=y_col if horizontal else x_col,
        yaxis_title=x_col if horizontal else y_col,
    )


def build_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    business_question: str,
    title: str | None = None,
    color_col: str | None = None,
    markers: bool = True,
) -> go.Figure:
    """Build an Indigo-themed line chart answering a stated business question."""
    req = [x_col, y_col] + ([color_col] if color_col else [])
    _ensure_columns(df, req)
    register_indigo_plotly_template()

    fig = px.line(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        markers=markers,
        color_discrete_sequence=list(CHART_COLORS),
    )
    if color_col is None:
        fig.update_traces(line=dict(color=CHART_COLORS[0], width=3))

    return apply_indigo_layout(
        fig,
        title=title or f"{y_col} over {x_col}",
        subtitle=f"Business Question: {business_question}",
        xaxis_title=x_col,
        yaxis_title=y_col,
    )


def build_histogram_chart(
    df: pd.DataFrame,
    x_col: str,
    business_question: str,
    title: str | None = None,
    color_col: str | None = None,
    nbins: int = 30,
) -> go.Figure:
    """Build an Indigo-themed histogram answering a stated business question."""
    req = [x_col] + ([color_col] if color_col else [])
    _ensure_columns(df, req)
    register_indigo_plotly_template()

    fig = px.histogram(
        df,
        x=x_col,
        color=color_col,
        nbins=nbins,
        color_discrete_sequence=list(CHART_COLORS),
        opacity=0.88,
    )
    if color_col is None:
        fig.update_traces(marker_color=CHART_COLORS[0])

    return apply_indigo_layout(
        fig,
        title=title or f"Distribution of {x_col}",
        subtitle=f"Business Question: {business_question}",
        xaxis_title=x_col,
        yaxis_title="Count",
    )


def build_box_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    business_question: str,
    title: str | None = None,
    color_col: str | None = None,
) -> go.Figure:
    """Build an Indigo-themed box plot answering a stated business question."""
    req = [x_col, y_col] + ([color_col] if color_col else [])
    _ensure_columns(df, req)
    register_indigo_plotly_template()

    fig = px.box(
        df,
        x=x_col,
        y=y_col,
        color=color_col or x_col,
        color_discrete_sequence=list(CHART_COLORS),
    )

    return apply_indigo_layout(
        fig,
        title=title or f"{y_col} Spread across {x_col}",
        subtitle=f"Business Question: {business_question}",
        xaxis_title=x_col,
        yaxis_title=y_col,
    )


def build_scatter_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    business_question: str,
    title: str | None = None,
    color_col: str | None = None,
    size_col: str | None = None,
) -> go.Figure:
    """Build an Indigo-themed scatter plot answering a stated business question."""
    req = [x_col, y_col] + ([color_col] if color_col else []) + ([size_col] if size_col else [])
    _ensure_columns(df, req)
    register_indigo_plotly_template()

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        size=size_col,
        color_discrete_sequence=list(CHART_COLORS),
        opacity=0.82,
    )
    if color_col is None:
        fig.update_traces(marker=dict(color=CHART_COLORS[0]))

    return apply_indigo_layout(
        fig,
        title=title or f"{y_col} vs {x_col}",
        subtitle=f"Business Question: {business_question}",
        xaxis_title=x_col,
        yaxis_title=y_col,
    )


def build_heatmap_chart(
    matrix_df: pd.DataFrame,
    business_question: str,
    title: str,
    is_correlation: bool = False,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    value_format: str = ".2f",
) -> go.Figure:
    """Build an Indigo-themed heatmap.

    Uses diverging blue-white-red centered at 0 for correlations, and
    single-hue indigo sequential scale for amounts or counts.
    """
    if not isinstance(matrix_df, pd.DataFrame) or matrix_df.empty:
        raise VisualizationError("Cannot build heatmap from an empty matrix.")

    register_indigo_plotly_template()
    z_vals = matrix_df.to_numpy(dtype=float)

    heatmap_kwargs: dict[str, object] = {
        "z": z_vals,
        "x": [str(c) for c in matrix_df.columns],
        "y": [str(i) for i in matrix_df.index],
        "colorscale": CORRELATION_COLORSCALE if is_correlation else INDIGO_SEQUENTIAL_COLORSCALE,
        "texttemplate": f"%{{z:{value_format}}}",
        "hoverongaps": False,
    }
    if is_correlation:
        heatmap_kwargs["zmid"] = 0.0
        heatmap_kwargs["zmin"] = -1.0
        heatmap_kwargs["zmax"] = 1.0

    fig = go.Figure(data=go.Heatmap(**heatmap_kwargs))
    return apply_indigo_layout(
        fig,
        title=title,
        subtitle=f"Business Question: {business_question}",
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
    )


def build_auto_chart(df: pd.DataFrame, business_question: str) -> go.Figure | None:
    """Automatically choose an appropriate Indigo chart for a SQL query result."""
    if not isinstance(df, pd.DataFrame) or df.empty or len(df) < 2:
        return None

    numeric_cols = [
        str(c)
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    non_numeric_cols = [str(c) for c in df.columns if str(c) not in numeric_cols]

    if not numeric_cols:
        return None

    if non_numeric_cols:
        x_col = non_numeric_cols[0]
        y_col = numeric_cols[0]
        if any(tok in x_col.lower() for tok in ("month", "date", "week", "year")):
            return build_line_chart(
                df.sort_values(x_col),
                x_col=x_col,
                y_col=y_col,
                business_question=business_question,
                title=f"{y_col} Trend by {x_col}",
            )
        return build_bar_chart(
            df.head(20),
            x_col=x_col,
            y_col=y_col,
            business_question=business_question,
            title=f"{y_col} by {x_col}",
        )

    if len(numeric_cols) >= 2:
        return build_scatter_chart(
            df,
            x_col=numeric_cols[0],
            y_col=numeric_cols[1],
            business_question=business_question,
            title=f"{numeric_cols[1]} vs {numeric_cols[0]}",
        )

    return build_histogram_chart(
        df,
        x_col=numeric_cols[0],
        business_question=business_question,
        title=f"Distribution of {numeric_cols[0]}",
    )
