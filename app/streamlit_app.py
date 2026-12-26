"""InsightX: AI-Powered Business Analytics Platform (Streamlit Application)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.config import DEFAULT_CONFIG
from src.data.generate_dummy_data import generate_dummy_dataset
from src.data.loader import DataLoader
from src.data.processor import DataProcessor
from src.data.validator import DataValidator
from src.database.db_manager import DatabaseManager
from src.database.pipeline import DatabasePipeline
from src.exceptions import InsightXError
from src.genai.analyst import AIDataAnalyst, AskYourDataEngine, resolve_gemini_api_key
from src.statistics.descriptive import StatisticalAnalyzer
from src.statistics.hypothesis import HypothesisTester
from src.statistics.report import ReportGenerator
from src.visualization.charts import (
    VisualizationManager,
    build_bar_chart,
    build_box_chart,
    build_heatmap_chart,
    build_histogram_chart,
    build_line_chart,
    build_scatter_chart,
)
from src.visualization.theme import (
    get_indigo_css,
    get_sidebar_icon_svg,
    get_sidebar_logo_svg,
    kpi_card_html,
    page_header_html,
    register_indigo_plotly_template,
    sidebar_db_footer_html,
    status_badge_html,
)


PAGES: tuple[str, ...] = (
    "Home",
    "Executive Dashboard",
    "Data Explorer",
    "Statistical Analysis",
    "Hypothesis Testing",
    "Visualization",
    "AI Data Analyst",
    "Ask Your Data",
)

PAGE_GROUPS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "Overview",
        (
            ("Home", ":material/home:", "home"),
            ("Executive Dashboard", ":material/dashboard:", "executive-dashboard"),
        ),
    ),
    (
        "Analysis",
        (
            ("Data Explorer", ":material/table_view:", "data-explorer"),
            ("Statistical Analysis", ":material/analytics:", "statistical-analysis"),
            ("Hypothesis Testing", ":material/science:", "hypothesis-testing"),
            ("Visualization", ":material/bar_chart:", "visualization"),
        ),
    ),
    (
        "AI Tools",
        (
            ("AI Data Analyst", ":material/psychology:", "ai-data-analyst"),
            ("Ask Your Data", ":material/chat:", "ask-your-data"),
        ),
    ),
)


def _format_inr(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"₹{float(value):,.2f}"


def _ensure_default_database() -> Path:
    """Ensure the default SQLite database exists, bootstrapping from raw/seeded data if needed."""
    db_path = DEFAULT_CONFIG.database_path
    if db_path.exists():
        return db_path

    raw_dir = DEFAULT_CONFIG.raw_data_dir
    csv_files = list(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    if len(csv_files) < 6:
        generate_dummy_dataset(
            output_dir=raw_dir,
            seed=DEFAULT_CONFIG.dummy_data_seed,
            months=DEFAULT_CONFIG.dummy_data_months,
        )
    pipeline = DatabasePipeline(db_path=db_path)
    pipeline.run_from_directory(raw_dir=raw_dir, run_id="auto_bootstrap")
    return db_path


def _init_session_state() -> None:
    if "active_db_path" not in st.session_state:
        with st.spinner("Initializing InsightX database..."):
            st.session_state.active_db_path = str(_ensure_default_database())
    if "active_source_label" not in st.session_state:
        st.session_state.active_source_label = "Default Seeded Dataset"
    if "active_primary_table" not in st.session_state:
        st.session_state.active_primary_table = "vw_transaction_analytics"
    if "last_validation_summary" not in st.session_state:
        st.session_state.last_validation_summary = None
    if "last_cleaning_summary" not in st.session_state:
        st.session_state.last_cleaning_summary = None
    if "alpha" not in st.session_state:
        st.session_state.alpha = 0.05


def _get_db_manager() -> DatabaseManager:
    return DatabaseManager(st.session_state.active_db_path)


def _list_db_objects(db: DatabaseManager) -> list[str]:
    rows = db.fetch_all(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY type DESC, name ASC;"
    )
    return [str(r["name"]) for r in rows]


@st.cache_data(show_spinner=False)
def _load_table_cached(db_path_str: str, table_name: str, mtime: float) -> pd.DataFrame:
    _ = mtime  # cache key invalidation on DB update
    db = DatabaseManager(db_path_str)
    cols = db.get_table_columns(table_name)
    _ = cols
    return db.fetch_dataframe(f"SELECT * FROM {table_name};")


def _load_active_analytics_df() -> pd.DataFrame:
    db_path = Path(st.session_state.active_db_path)
    mtime = db_path.stat().st_mtime if db_path.exists() else 0.0
    return _load_table_cached(str(db_path), st.session_state.active_primary_table, mtime)


def _apply_common_filters(df: pd.DataFrame, key_prefix: str) -> pd.DataFrame:
    """Render dynamic sidebar/inline filters based on columns present in df."""
    filtered = df.copy()
    with st.sidebar:
        st.markdown("---")
        st.subheader("Data Filters")

        # Dynamic date range filter
        date_col = next(
            (c for c in ("transaction_date", "order_date", "date") if c in filtered.columns),
            None,
        )
        if date_col:
            parsed = pd.to_datetime(filtered[date_col], errors="coerce")
            valid_dates = parsed.dropna()
            if not valid_dates.empty:
                min_d = valid_dates.min().date()
                max_d = valid_dates.max().date()
                date_range = st.date_input(
                    "Date range",
                    value=(min_d, max_d),
                    min_value=min_d,
                    max_value=max_d,
                    key=f"{key_prefix}_date_range",
                )
                if isinstance(date_range, tuple) and len(date_range) == 2:
                    start_d, end_d = date_range
                    mask = (parsed.dt.date >= start_d) & (parsed.dt.date <= end_d)
                    filtered = filtered.loc[mask]

        for col, label in (
            ("region", "Region"),
            ("city", "City"),
            ("category", "Category"),
            ("customer_segment", "Customer Segment"),
            ("segment", "Segment"),
        ):
            if col in filtered.columns:
                options = sorted(filtered[col].dropna().astype(str).unique().tolist())
                if options:
                    selected = st.multiselect(
                        label,
                        options=options,
                        default=options,
                        key=f"{key_prefix}_{col}",
                    )
                    if selected:
                        filtered = filtered[filtered[col].astype(str).isin(selected)]

    return filtered


def _ingest_uploaded_files(uploaded_files: list[Any]) -> None:
    """Process uploaded CSV file(s) through Step 1–2 validation, cleaning, and SQLite load."""
    upload_dir = PROJECT_ROOT / "data" / "uploaded"
    upload_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader()
    raw_tables: dict[str, pd.DataFrame] = {}

    for f in uploaded_files:
        target = upload_dir / f.name
        target.write_bytes(f.getvalue())
        raw_tables[Path(f.name).stem.lower()] = loader.load_file(target)

    core_set = {"locations", "customers", "products", "discounts", "transactions"}
    uploaded_db_path = PROJECT_ROOT / "database" / "insightx_uploaded.db"

    if core_set.issubset(raw_tables.keys()):
        if uploaded_db_path.exists():
            uploaded_db_path.unlink()
        pipeline = DatabasePipeline(db_path=uploaded_db_path)
        res = pipeline.run_from_dataframes(raw_tables, run_id="ui_upload")
        st.session_state.active_db_path = str(uploaded_db_path)
        st.session_state.active_primary_table = "vw_transaction_analytics"
        st.session_state.active_source_label = f"Uploaded Multi-Table Dataset ({len(raw_tables)} files)"
        st.session_state.last_validation_summary = res.raw_validation.summary()
        st.session_state.last_cleaning_summary = res.cleaning_log.summary()
    else:
        # Generic single/multi arbitrary CSV ingestion using inferred schema
        if uploaded_db_path.exists():
            uploaded_db_path.unlink()
        validator = DataValidator()
        processor = DataProcessor()
        report = validator.validate_dataset(raw_tables, schemas={})
        cleaned, log = processor.process_dataset(raw_tables, schemas={})

        db = DatabaseManager(uploaded_db_path)
        with db.connection() as conn:
            for tbl_name, df in cleaned.items():
                safe_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in tbl_name)
                df.to_sql(safe_name, conn, if_exists="replace", index=False)

        first_table = next(iter(cleaned.keys()))
        safe_first = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in first_table)
        st.session_state.active_db_path = str(uploaded_db_path)
        st.session_state.active_primary_table = safe_first
        st.session_state.active_source_label = f"Uploaded Custom Dataset ({', '.join(cleaned.keys())})"
        st.session_state.last_validation_summary = report.summary()
        st.session_state.last_cleaning_summary = log.summary()

    _load_table_cached.clear()


def _render_home_page(db: DatabaseManager) -> None:
    st.markdown(
        page_header_html(
            "InsightX Analytics Platform",
            "End-to-end data quality, SQLite analytics, statistical testing, and grounded AI insights.",
        ),
        unsafe_allow_html=True,
    )

    api_ready = resolve_gemini_api_key() is not None
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            kpi_card_html("Active Data Source", st.session_state.active_source_label, f"Primary table: {st.session_state.active_primary_table}"),
            unsafe_allow_html=True,
        )
    with col2:
        try:
            df_active = _load_active_analytics_df()
            row_cnt = f"{len(df_active):,}"
            col_cnt = f"{len(df_active.columns)} columns"
        except Exception:
            row_cnt, col_cnt = "0", "N/A"
        st.markdown(
            kpi_card_html("Active Analytical Records", row_cnt, col_cnt),
            unsafe_allow_html=True,
        )
    with col3:
        badge = (
            status_badge_html("success", "Gemini API Configured")
            if api_ready
            else status_badge_html("warning", "API Key Not Set (Core App Active)")
        )
        st.markdown(
            '<div class="ix-card">'
            '<div class="ix-kpi-label">GenAI Status</div>'
            f'<div style="margin-top:0.45rem;">{badge}</div>'
            '<div class="ix-kpi-sub">Set GEMINI_API_KEY in .env to enable LLM features.</div>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Upload a New Dataset")
    st.write(
        "Upload either all 6 relational CSV tables (`locations.csv`, `customers.csv`, `products.csv`, "
        "`discounts.csv`, `marketing_campaigns.csv`, `transactions.csv`) or any custom CSV file. "
        "InsightX automatically validates, cleans, logs decisions, and loads the data into SQLite."
    )

    uploaded = st.file_uploader(
        "Select CSV dataset file(s)",
        type=["csv"],
        accept_multiple_files=True,
        key="home_uploader",
    )
    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        if st.button("Process & Load Uploaded Dataset", disabled=not uploaded):
            try:
                with st.spinner("Validating, cleaning, and loading uploaded dataset into SQLite..."):
                    _ingest_uploaded_files(uploaded)
                st.success("Dataset validated, cleaned, and loaded successfully.")
                st.rerun()
            except InsightXError as exc:
                st.error(f"Dataset ingestion failed: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error while processing uploaded files: {exc}")

    with btn_col2:
        if st.button("Reset to Default Sample Dataset"):
            with st.spinner("Restoring default SQLite dataset..."):
                default_db = _ensure_default_database()
                st.session_state.active_db_path = str(default_db)
                st.session_state.active_primary_table = "vw_transaction_analytics"
                st.session_state.active_source_label = "Default Seeded Dataset"
                st.session_state.last_validation_summary = None
                st.session_state.last_cleaning_summary = None
                _load_table_cached.clear()
            st.success("Default dataset restored.")
            st.rerun()

    if st.session_state.last_validation_summary or st.session_state.last_cleaning_summary:
        st.subheader("Latest Upload Quality Summary")
        c1, c2 = st.columns(2)
        with c1:
            st.write("Validation Summary")
            st.json(st.session_state.last_validation_summary or {})
        with c2:
            st.write("Cleaning Log Summary")
            st.json(st.session_state.last_cleaning_summary or {})

    st.subheader("Database Tables & Views")
    objects = _list_db_objects(db)
    summary_rows = []
    for obj in objects:
        try:
            cnt_df = db.fetch_dataframe(f"SELECT COUNT(*) AS row_count FROM {obj};")
            summary_rows.append({"object_name": obj, "row_count": int(cnt_df["row_count"].iloc[0])})
        except Exception:
            continue
    if summary_rows:
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


def _render_executive_dashboard(db: DatabaseManager, raw_df: pd.DataFrame) -> None:
    st.markdown(
        page_header_html(
            "Executive Dashboard",
            "Key commercial KPIs, revenue trends, category mix, and regional performance.",
        ),
        unsafe_allow_html=True,
    )

    filtered = _apply_common_filters(raw_df, "exec")
    if filtered.empty:
        st.warning("No records match the selected filters. Adjust sidebar filters to view results.")
        return

    amount_col = next(
        (c for c in ("total_amount_inr", "net_amount_inr", "amount", "revenue") if c in filtered.columns),
        None,
    )
    numeric_cols = [c for c in filtered.columns if pd.api.types.is_numeric_dtype(filtered[c])]
    if amount_col is None and numeric_cols:
        amount_col = numeric_cols[0]

    total_rev = float(filtered[amount_col].sum()) if amount_col else 0.0
    total_orders = len(filtered)
    aov = total_rev / total_orders if total_orders > 0 else 0.0
    total_profit = float(filtered["estimated_profit_inr"].sum()) if "estimated_profit_inr" in filtered.columns else None
    margin_pct = (total_profit / total_rev * 100.0) if (total_profit is not None and total_rev > 0) else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(kpi_card_html("Total Revenue", _format_inr(total_rev), f"Metric: {amount_col or 'N/A'}"), unsafe_allow_html=True)
    with k2:
        st.markdown(kpi_card_html("Total Orders", f"{total_orders:,}", "Filtered records"), unsafe_allow_html=True)
    with k3:
        st.markdown(kpi_card_html("Average Order Value", _format_inr(aov), "Mean per record"), unsafe_allow_html=True)
    with k4:
        sub = f"Margin: {margin_pct:.1f}%" if margin_pct is not None else f"Columns: {len(filtered.columns)}"
        val = _format_inr(total_profit) if total_profit is not None else f"{filtered['customer_id'].nunique() if 'customer_id' in filtered.columns else len(filtered):,}"
        lbl = "Estimated Profit" if total_profit is not None else "Unique Customers / Rows"
        st.markdown(kpi_card_html(lbl, val, sub), unsafe_allow_html=True)

    c_left, c_right = st.columns(2)
    with c_left:
        if "category" in filtered.columns and amount_col:
            cat_df = (
                filtered.groupby("category", as_index=False)[amount_col]
                .sum()
                .sort_values(amount_col, ascending=False)
            )
            st.plotly_chart(
                build_bar_chart(
                    cat_df,
                    x_col="category",
                    y_col=amount_col,
                    title="Revenue by Product Category",
                    business_question="Which product categories generate the highest revenue (₹)?",
                ),
                width="stretch",
            )

    with c_right:
        month_col = "transaction_month" if "transaction_month" in filtered.columns else None
        if month_col and amount_col:
            m_df = (
                filtered.groupby(month_col, as_index=False)[amount_col]
                .sum()
                .sort_values(month_col)
            )
            st.plotly_chart(
                build_line_chart(
                    m_df,
                    x_col=month_col,
                    y_col=amount_col,
                    title="Monthly Revenue Trend",
                    business_question="How has total revenue (₹) evolved month over month?",
                ),
                width="stretch",
            )

    if {"region", "category"}.issubset(filtered.columns) and amount_col:
        pivot = filtered.pivot_table(
            index="region",
            columns="category",
            values=amount_col,
            aggfunc="sum",
            fill_value=0.0,
        )
        st.plotly_chart(
            build_heatmap_chart(
                pivot,
                title="Revenue Matrix: Region vs Category (₹)",
                business_question="Which region and product category combinations generate the largest revenue?",
                is_correlation=False,
                xaxis_title="Product Category",
                yaxis_title="Region",
                value_format=",.0f",
            ),
            width="stretch",
        )

    # SQL-backed Campaign & Regional Tables when available
    try:
        t1, t2 = st.columns(2)
        with t1:
            st.subheader("Top Regional Markets")
            st.dataframe(db.run_named_query("regional_revenue_summary").head(10), width="stretch", hide_index=True)
        with t2:
            st.subheader("Campaign Attribution & ROI")
            st.dataframe(db.run_named_query("campaign_roi_and_attribution"), width="stretch", hide_index=True)
    except Exception:
        st.subheader("Filtered Preview")
        st.dataframe(filtered.head(50), width="stretch", hide_index=True)


def _render_data_explorer(db: DatabaseManager) -> None:
    st.markdown(
        page_header_html(
            "Data Explorer",
            "Inspect database tables, run search filters, export CSVs, and audit cleaning logs.",
        ),
        unsafe_allow_html=True,
    )

    objects = _list_db_objects(db)
    if not objects:
        st.error("No tables or views found in active SQLite database.")
        return

    default_idx = objects.index(st.session_state.active_primary_table) if st.session_state.active_primary_table in objects else 0
    selected_obj = st.selectbox("Select table or view", options=objects, index=default_idx)

    with st.spinner(f"Loading '{selected_obj}'..."):
        df = db.fetch_dataframe(f"SELECT * FROM {selected_obj};")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(kpi_card_html("Rows", f"{len(df):,}", selected_obj), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card_html("Columns", f"{len(df.columns)}", "Schema width"), unsafe_allow_html=True)
    with c3:
        null_cells = int(df.isna().sum().sum()) if not df.empty else 0
        st.markdown(kpi_card_html("Missing Cells", f"{null_cells:,}", "Across all columns"), unsafe_allow_html=True)

    search_col, limit_col = st.columns([2, 1])
    with search_col:
        search_term = st.text_input("Filter rows (case-insensitive substring match)", "")
    with limit_col:
        max_display = st.slider("Rows to display", min_value=25, max_value=1000, value=200, step=25)

    display_df = df
    if search_term.strip() and not df.empty:
        mask = df.astype(str).apply(lambda col: col.str.contains(search_term.strip(), case=False, na=False)).any(axis=1)
        display_df = df[mask]

    st.dataframe(display_df.head(max_display), width="stretch", hide_index=True)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download '{selected_obj}' as CSV",
        data=csv_bytes,
        file_name=f"{selected_obj}.csv",
        mime="text/csv",
    )

    with st.expander("Column Schema & Missingness Summary", expanded=False):
        schema_df = pd.DataFrame(
            {
                "column": df.columns.astype(str),
                "dtype": [str(df[c].dtype) for c in df.columns],
                "non_null": [int(df[c].notna().sum()) for c in df.columns],
                "missing": [int(df[c].isna().sum()) for c in df.columns],
                "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)


def _render_statistical_analysis(raw_df: pd.DataFrame) -> None:
    st.markdown(
        page_header_html(
            "Statistical Analysis",
            "Descriptive metrics, quartiles, percentiles, covariance, Pearson & Spearman correlations.",
        ),
        unsafe_allow_html=True,
    )

    filtered = _apply_common_filters(raw_df, "stats")
    numeric_cols = [
        str(c)
        for c in filtered.columns
        if pd.api.types.is_numeric_dtype(filtered[c]) and not pd.api.types.is_bool_dtype(filtered[c])
    ]
    if not numeric_cols:
        st.warning("No numeric columns available for statistical analysis.")
        return

    selected_cols = st.multiselect(
        "Select numeric variables to summarize",
        options=numeric_cols,
        default=numeric_cols[: min(5, len(numeric_cols))],
    )
    if not selected_cols:
        st.info("Select at least one numeric column.")
        return

    analyzer = StatisticalAnalyzer()
    try:
        with st.spinner("Computing descriptive statistics..."):
            summaries = analyzer.describe_dataframe(filtered, columns=selected_cols)
    except InsightXError as exc:
        st.error(f"Statistical calculation failed: {exc}")
        return

    summary_table = pd.DataFrame(
        [
            {
                "Variable": s.name,
                "Count": s.count,
                "Mean": round(s.mean, 2),
                "Median": round(s.median, 2),
                "Mode": ", ".join(f"{m:.2f}" for m in s.modes[:3]),
                "Range": round(s.value_range, 2),
                "Variance": round(s.variance, 2),
                "Std Dev": round(s.std_dev, 2),
                "IQR": round(s.iqr, 2),
                "CV": round(s.coefficient_of_variation, 4) if s.coefficient_of_variation is not None else None,
                "Q1 (25%)": round(s.quartiles["q1"], 2),
                "Q3 (75%)": round(s.quartiles["q3"], 2),
            }
            for s in summaries.values()
        ]
    )
    st.subheader("Univariate Summary Table")
    st.dataframe(summary_table, width="stretch", hide_index=True)

    focus_var = st.selectbox("Inspect percentiles for variable", options=selected_cols)
    pct_items = [{"Percentile": f"{int(p)}th", "Value": round(v, 4)} for p, v in summaries[focus_var].percentiles.items()]
    st.dataframe(pd.DataFrame(pct_items), width="stretch", hide_index=True)

    if len(selected_cols) >= 2:
        st.subheader("Bivariate Covariance & Correlation")
        b1, b2 = st.columns(2)
        with b1:
            x_var = st.selectbox("Variable X", options=selected_cols, index=0)
        with b2:
            y_var = st.selectbox("Variable Y", options=selected_cols, index=1)

        try:
            biv = analyzer.analyze_bivariate(filtered[x_var], filtered[y_var], x_var, y_var)
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(kpi_card_html("Sample Covariance", f"{biv.covariance:,.4f}", f"n = {biv.sample_size:,}"), unsafe_allow_html=True)
            with m2:
                pr_str = f"{biv.pearson_r:.4f}" if biv.pearson_r is not None else "N/A"
                pr_sub = f"p = {biv.pearson_p_value:.4g}" if biv.pearson_p_value is not None else "Constant input"
                st.markdown(kpi_card_html("Pearson r", pr_str, pr_sub), unsafe_allow_html=True)
            with m3:
                sr_str = f"{biv.spearman_rho:.4f}" if biv.spearman_rho is not None else "N/A"
                sr_sub = f"p = {biv.spearman_p_value:.4g}" if biv.spearman_p_value is not None else "Constant input"
                st.markdown(kpi_card_html("Spearman rho", sr_str, sr_sub), unsafe_allow_html=True)

            matrices = analyzer.correlation_matrices(filtered, columns=selected_cols)
            st.plotly_chart(
                build_heatmap_chart(
                    matrices["pearson"],
                    title="Pearson Correlation Matrix",
                    business_question="Which numeric metrics move together linearly (blue = negative, red = positive)?",
                    is_correlation=True,
                ),
                width="stretch",
            )
        except InsightXError as exc:
            st.error(f"Bivariate analysis failed: {exc}")


def _render_hypothesis_testing(raw_df: pd.DataFrame) -> None:
    st.markdown(
        page_header_html(
            "Hypothesis Testing",
            "Assumption-checked parametric and non-parametric tests with customer-level independence.",
        ),
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        alpha = st.slider(
            "Significance level (alpha)",
            min_value=0.005,
            max_value=0.20,
            value=float(st.session_state.alpha),
            step=0.005,
            format="%.3f",
        )
        st.session_state.alpha = alpha

    campaign_col = next((c for c in ("campaign_name", "campaign_id") if c in raw_df.columns), None)
    camp_a, camp_b = None, None
    if campaign_col:
        available_campaigns = sorted(raw_df[campaign_col].dropna().astype(str).unique().tolist())
        if len(available_campaigns) >= 2:
            with c2:
                ca_col, cb_col = st.columns(2)
                with ca_col:
                    camp_a = st.selectbox("Campaign A", options=available_campaigns, index=0)
                with cb_col:
                    camp_b = st.selectbox(
                        "Campaign B",
                        options=[c for c in available_campaigns if c != camp_a],
                        index=0,
                    )

    tester = HypothesisTester(alpha=alpha)
    tests_to_run = [
        ("Campaign Spending Comparison", lambda: tester.test_campaign_spending(raw_df, camp_a, camp_b, alpha=alpha)),
        ("Gender vs Product Category", lambda: tester.test_gender_vs_category(raw_df, alpha=alpha)),
        ("Spending Across Cities", lambda: tester.test_city_spending(raw_df, alpha=alpha)),
        ("Customer Age vs Spending", lambda: tester.test_age_vs_spending(raw_df, alpha=alpha)),
    ]

    with st.spinner("Checking assumptions and running hypothesis tests..."):
        for label, runner in tests_to_run:
            try:
                res = runner()
                badge = (
                    status_badge_html("success", f"Reject H0 (p < {res.alpha})")
                    if res.reject_null
                    else status_badge_html("warning", f"Fail to Reject H0 (p >= {res.alpha})")
                )
                with st.expander(f"{label} — {res.test_name}", expanded=True):
                    st.markdown(badge, unsafe_allow_html=True)
                    st.markdown(f"**Research Question:** {res.research_question}")
                    st.markdown(f"**H0:** {res.null_hypothesis}  \n**H1:** {res.alternative_hypothesis}")
                    m1, m2, m3, m4 = st.columns(4)
                    with m1:
                        st.markdown(kpi_card_html("Test Selected", res.test_name, f"alpha = {res.alpha}"), unsafe_allow_html=True)
                    with m2:
                        st.markdown(kpi_card_html("Test Statistic", f"{res.statistic:.4f}", res.decision), unsafe_allow_html=True)
                    with m3:
                        st.markdown(kpi_card_html("p-value", f"{res.p_value:.4g}", "Two-sided"), unsafe_allow_html=True)
                    with m4:
                        st.markdown(
                            kpi_card_html(res.effect_size_name, f"{res.effect_size:.4f}", f"Magnitude: {res.effect_size_interpretation}"),
                            unsafe_allow_html=True,
                        )
                    st.info(f"**Selection & Independence Reason:** {res.reason}")
                    st.write(f"**Statistical Interpretation:** {res.statistical_interpretation}")
                    st.write(f"**Business Interpretation (Associative Only):** {res.business_interpretation}")
            except InsightXError as exc:
                st.warning(f"{label}: {exc}")


def _render_visualization_page(raw_df: pd.DataFrame) -> None:
    st.markdown(
        page_header_html(
            "Visualizations",
            "Interactive Indigo Analytics charts, each built to answer a specific business question.",
        ),
        unsafe_allow_html=True,
    )

    filtered = _apply_common_filters(raw_df, "viz")
    if filtered.empty:
        st.warning("No records match the selected filters.")
        return

    numeric_cols = [
        str(c)
        for c in filtered.columns
        if pd.api.types.is_numeric_dtype(filtered[c]) and not pd.api.types.is_bool_dtype(filtered[c])
    ]
    cat_cols = [str(c) for c in filtered.columns if str(c) not in numeric_cols]
    amount_col = "total_amount_inr" if "total_amount_inr" in numeric_cols else (numeric_cols[0] if numeric_cols else None)

    tab_gallery, tab_custom = st.tabs(["Standard 6-Chart Gallery", "Custom Chart Builder"])

    with tab_gallery:
        # 1. Bar Chart
        if cat_cols and amount_col:
            bar_dim = "city" if "city" in cat_cols else cat_cols[0]
            bar_df = filtered.groupby(bar_dim, as_index=False)[amount_col].sum().sort_values(amount_col, ascending=False).head(15)
            st.plotly_chart(
                build_bar_chart(
                    bar_df,
                    x_col=bar_dim,
                    y_col=amount_col,
                    title=f"Top {bar_dim.title()} Markets by {amount_col}",
                    business_question=f"Which {bar_dim} values contribute the highest total {amount_col}?",
                ),
                width="stretch",
            )

        # 2. Line Chart
        time_col = next((c for c in ("transaction_month", "transaction_date") if c in filtered.columns), None)
        if time_col and amount_col:
            line_df = filtered.groupby(time_col, as_index=False)[amount_col].sum().sort_values(time_col)
            st.plotly_chart(
                build_line_chart(
                    line_df,
                    x_col=time_col,
                    y_col=amount_col,
                    title=f"Revenue Trend Over {time_col}",
                    business_question=f"How does {amount_col} change across {time_col}?",
                ),
                width="stretch",
            )

        c1, c2 = st.columns(2)
        with c1:
            # 3. Histogram
            if amount_col:
                st.plotly_chart(
                    build_histogram_chart(
                        filtered,
                        x_col=amount_col,
                        title=f"Order Value Distribution ({amount_col})",
                        business_question=f"How are {amount_col} values distributed across orders?",
                    ),
                    width="stretch",
                )
        with c2:
            # 4. Box Plot
            if cat_cols and amount_col:
                box_dim = "category" if "category" in cat_cols else cat_cols[0]
                st.plotly_chart(
                    build_box_chart(
                        filtered,
                        x_col=box_dim,
                        y_col=amount_col,
                        title=f"{amount_col} Spread by {box_dim}",
                        business_question=f"How do median and spread of {amount_col} vary across {box_dim}?",
                    ),
                    width="stretch",
                )

        # 5. Scatter Plot
        if len(numeric_cols) >= 2:
            sx = "customer_age" if "customer_age" in numeric_cols else numeric_cols[0]
            sy = amount_col if amount_col and amount_col != sx else numeric_cols[1]
            sc_color = "customer_segment" if "customer_segment" in cat_cols else (cat_cols[0] if cat_cols else None)
            st.plotly_chart(
                build_scatter_chart(
                    filtered.head(1500),
                    x_col=sx,
                    y_col=sy,
                    color_col=sc_color,
                    title=f"{sy} vs {sx}",
                    business_question=f"What relationship exists between {sx} and {sy}?",
                ),
                width="stretch",
            )

        # 6. Heatmaps (Correlation Diverging + Sequential Count/Amount)
        if len(numeric_cols) >= 2:
            corr_df = filtered[numeric_cols[: min(6, len(numeric_cols))]].corr()
            st.plotly_chart(
                build_heatmap_chart(
                    corr_df,
                    title="Numeric Metrics Correlation Heatmap",
                    business_question="Which numeric metrics exhibit positive or negative linear correlation?",
                    is_correlation=True,
                ),
                width="stretch",
            )
        if len(cat_cols) >= 2 and amount_col:
            r_dim = "region" if "region" in cat_cols else cat_cols[0]
            c_dim = "payment_method" if "payment_method" in cat_cols and r_dim != "payment_method" else next(c for c in cat_cols if c != r_dim)
            count_pivot = filtered.pivot_table(index=r_dim, columns=c_dim, values=amount_col, aggfunc="count", fill_value=0)
            st.plotly_chart(
                build_heatmap_chart(
                    count_pivot,
                    title=f"Order Count Heatmap: {r_dim} vs {c_dim}",
                    business_question=f"Where are order counts concentrated across {r_dim} and {c_dim}?",
                    is_correlation=False,
                    xaxis_title=c_dim,
                    yaxis_title=r_dim,
                    value_format=".0f",
                ),
                width="stretch",
            )

    with tab_custom:
        chart_type = st.selectbox("Chart Type", ["Bar", "Line", "Histogram", "Box", "Scatter"])
        x_choice = st.selectbox("X Axis", options=list(filtered.columns))
        y_choice = st.selectbox("Y Axis", options=numeric_cols) if chart_type != "Histogram" and numeric_cols else None
        color_choice = st.selectbox("Group / Color (optional)", options=["None"] + cat_cols)
        color_arg = None if color_choice == "None" else color_choice
        bq = st.text_input("Stated Business Question", value=f"How does {y_choice or x_choice} vary by {x_choice}?")

        try:
            if chart_type == "Bar" and y_choice:
                agg = filtered.groupby([x_choice] + ([color_arg] if color_arg and color_arg != x_choice else []), as_index=False)[y_choice].sum()
                fig = build_bar_chart(agg.head(25), x_choice, y_choice, bq, color_col=color_arg if color_arg != x_choice else None)
            elif chart_type == "Line" and y_choice:
                agg = filtered.groupby([x_choice] + ([color_arg] if color_arg and color_arg != x_choice else []), as_index=False)[y_choice].sum().sort_values(x_choice)
                fig = build_line_chart(agg, x_choice, y_choice, bq, color_col=color_arg if color_arg != x_choice else None)
            elif chart_type == "Histogram":
                fig = build_histogram_chart(filtered, x_choice, bq, color_col=color_arg)
            elif chart_type == "Box" and y_choice:
                fig = build_box_chart(filtered, x_choice, y_choice, bq, color_col=color_arg)
            elif chart_type == "Scatter" and y_choice:
                fig = build_scatter_chart(filtered.head(1500), x_choice, y_choice, bq, color_col=color_arg)
            else:
                fig = None

            if fig is not None:
                st.plotly_chart(fig, width="stretch")
        except InsightXError as exc:
            st.error(f"Could not build custom chart: {exc}")


def _render_ai_data_analyst(db: DatabaseManager, raw_df: pd.DataFrame) -> None:
    st.markdown(
        page_header_html(
            "AI Data Analyst",
            "Python and SQLite compute every metric first; the LLM explains only verified numbers.",
        ),
        unsafe_allow_html=True,
    )

    analyst = AIDataAnalyst()
    with st.spinner("Computing verified Python and SQL metrics..."):
        brief = analyst.build_verified_brief(db, raw_df, alpha=st.session_state.alpha)

    if analyst.is_configured:
        st.markdown(status_badge_html("success", "Gemini Grounded Mode Active"), unsafe_allow_html=True)
    else:
        st.markdown(
            status_badge_html("warning", "GEMINI_API_KEY Not Set — Verified Metrics Displayed Locally"),
            unsafe_allow_html=True,
        )

    st.subheader("Verified KPIs & Statistical Brief (Computed by Python & SQLite)")
    kpis = brief.kpis
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(kpi_card_html("Verified Revenue", _format_inr(kpis.get("total_revenue_inr"))), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card_html("Verified Orders", f"{kpis.get('total_orders', 0):,}"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card_html("Verified AOV", _format_inr(kpis.get("average_order_value_inr"))), unsafe_allow_html=True)

    with st.expander("Inspect Verified JSON Context Sent to LLM", expanded=False):
        st.code(brief.to_json(), language="json")

    reporter = ReportGenerator()
    report_md = reporter.generate_markdown(brief)
    st.download_button(
        label="Download Verified Analytics Report (Markdown)",
        data=report_md.encode("utf-8"),
        file_name="insightx_verified_report.md",
        mime="text/markdown",
    )

    sample_questions = [
        "Custom question...",
        "What was the total revenue last month?",
        "Which city generated the highest revenue?",
        "What are the top five products?",
        "Did top campaigns differ significantly in spending?",
        "Explain the major factors contributing to recent monthly revenue changes.",
    ]
    chosen_prompt = st.selectbox("Quick business question (optional)", options=sample_questions)
    default_q = "" if chosen_prompt == "Custom question..." else chosen_prompt
    focus_q = st.text_input(
        "Focus question for AI explanation",
        value=default_q,
        placeholder="e.g., Summarize regional performance, monthly trends, and statistical findings.",
    )
    if st.button("Generate Verified AI Narrative", disabled=not analyst.is_configured):
        try:
            with st.spinner("Generating grounded explanation from verified numbers..."):
                narrative = analyst.explain_verified_brief(brief, focus_question=focus_q)
            st.markdown('<div class="ix-card">', unsafe_allow_html=True)
            st.markdown(narrative)
            st.markdown("</div>", unsafe_allow_html=True)
        except InsightXError as exc:
            st.error(f"AI narrative generation failed: {exc}")


def _render_ask_your_data() -> None:
    st.markdown(
        page_header_html(
            "Ask Your Data",
            "Natural language -> LLM SQL -> Read-only validation & SQLite authorizer -> Table & Chart.",
        ),
        unsafe_allow_html=True,
    )

    engine = AskYourDataEngine(db_path=st.session_state.active_db_path, max_rows=200, timeout_seconds=2.0)

    if engine.is_configured:
        st.markdown(status_badge_html("success", "NL-to-SQL Ready (Read-Only Authorizer Enforced)"), unsafe_allow_html=True)
    else:
        st.markdown(
            status_badge_html("warning", "GEMINI_API_KEY Not Set — Direct Read-Only SQL Mode Available"),
            unsafe_allow_html=True,
        )

    tab_nl, tab_sql = st.tabs(["Ask in Natural Language", "Direct Read-Only SQL Sandbox"])

    with tab_nl:
        question = st.text_area(
            "Ask a business question about the active dataset",
            placeholder="e.g., Show monthly revenue and order count sorted by month",
            height=90,
        )
        if st.button("Run Ask Your Data", disabled=not engine.is_configured):
            try:
                with st.spinner("Generating SQL, validating safety, and querying read-only SQLite..."):
                    result = engine.ask(question)
                st.markdown(status_badge_html("success", "Safe Single SELECT Verified"), unsafe_allow_html=True)
                st.code(result.generated_sql, language="sql")
                st.info(result.explanation)
                st.dataframe(result.execution.dataframe, width="stretch", hide_index=True)
                if result.chart is not None:
                    st.plotly_chart(result.chart, width="stretch")
            except InsightXError as exc:
                st.markdown(status_badge_html("error", "Query Blocked or Failed"), unsafe_allow_html=True)
                st.error(str(exc))

    with tab_sql:
        default_sql = (
            f"SELECT * FROM {st.session_state.active_primary_table} LIMIT 25;"
        )
        manual_sql = st.text_area(
            "Test a read-only SELECT or CTE query (DROP / DELETE / UPDATE / stacked queries are blocked)",
            value=default_sql,
            height=120,
        )
        if st.button("Execute Read-Only SQL"):
            try:
                with st.spinner("Validating and running read-only SQLite query..."):
                    res = engine.run_sql_and_chart(manual_sql, question="Custom Read-Only SQL Query")
                st.markdown(
                    status_badge_html("success", f"Safe SELECT Executed ({res.execution.row_count} rows in {res.execution.elapsed_ms} ms)"),
                    unsafe_allow_html=True,
                )
                st.dataframe(res.execution.dataframe, width="stretch", hide_index=True)
                if res.chart is not None:
                    st.plotly_chart(res.chart, width="stretch")
            except InsightXError as exc:
                st.markdown(status_badge_html("error", "Blocked by SQL Safety Guard"), unsafe_allow_html=True)
                st.error(str(exc))


def _render_sidebar_footer(analytics_df: pd.DataFrame) -> None:
    db_path = Path(st.session_state.active_db_path)
    is_ready = db_path.exists()
    row_count = len(analytics_df) if isinstance(analytics_df, pd.DataFrame) else None
    with st.sidebar:
        st.markdown(
            sidebar_db_footer_html(
                is_ready=is_ready,
                db_filename=db_path.name,
                row_count=row_count,
            ),
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="InsightX — Indigo Analytics",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    register_indigo_plotly_template()
    st.markdown(get_indigo_css(), unsafe_allow_html=True)

    _init_session_state()
    db = _get_db_manager()

    st.logo(
        get_sidebar_logo_svg(),
        size="large",
        icon_image=get_sidebar_icon_svg(),
    )

    try:
        analytics_df = _load_active_analytics_df()
    except Exception as exc:
        st.error(f"Failed to load active dataset from SQLite: {exc}")
        analytics_df = pd.DataFrame()

    page_handlers = {
        "home": lambda: _render_home_page(db),
        "executive-dashboard": lambda: _render_executive_dashboard(db, analytics_df),
        "data-explorer": lambda: _render_data_explorer(db),
        "statistical-analysis": lambda: _render_statistical_analysis(analytics_df),
        "hypothesis-testing": lambda: _render_hypothesis_testing(analytics_df),
        "visualization": lambda: _render_visualization_page(analytics_df),
        "ai-data-analyst": lambda: _render_ai_data_analyst(db, analytics_df),
        "ask-your-data": _render_ask_your_data,
    }

    nav_sections: dict[str, list[Any]] = {}
    for section_title, items in PAGE_GROUPS:
        nav_sections[section_title] = [
            st.Page(
                page_handlers[url_path],
                title=title,
                icon=icon,
                url_path=url_path,
                default=(url_path == "home"),
            )
            for title, icon, url_path in items
        ]

    current_page = st.navigation(nav_sections, position="sidebar", expanded=True)
    current_page.run()
    _render_sidebar_footer(analytics_df)


if __name__ == "__main__":
    main()
