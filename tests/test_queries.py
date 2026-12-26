"""Tests verifying all business queries in sql/queries.sql and vw_transaction_analytics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.database.db_manager import DEFAULT_QUERIES_PATH, DatabaseManager
from src.database.pipeline import DatabasePipeline


@pytest.fixture()
def populated_db(generated_dataset_dir: Path, tmp_path: Path) -> DatabaseManager:
    db_path = tmp_path / "analytics.db"
    pipeline = DatabasePipeline(db_path=db_path)
    pipeline.run_from_directory(raw_dir=generated_dataset_dir, run_id="query_test")
    return pipeline.db_manager


def test_analytical_view_returns_expected_derived_columns(populated_db: DatabaseManager) -> None:
    df = populated_db.fetch_dataframe("SELECT * FROM vw_transaction_analytics LIMIT 10;")
    assert len(df) == 10
    expected_cols = {
        "transaction_id",
        "transaction_month",
        "customer_name",
        "product_name",
        "city",
        "region",
        "gross_amount_inr",
        "discount_amount_inr",
        "total_amount_inr",
        "estimated_cost_inr",
        "estimated_profit_inr",
    }
    assert expected_cols.issubset(df.columns)
    assert ((df["gross_amount_inr"] - df["discount_amount_inr"] - df["total_amount_inr"]).abs() <= 0.05).all()


def test_all_named_queries_in_queries_sql_execute_cleanly(populated_db: DatabaseManager) -> None:
    queries = populated_db.load_named_queries(DEFAULT_QUERIES_PATH)
    expected_names = {
        "regional_revenue_summary",
        "category_profitability_analysis",
        "monthly_revenue_growth_and_running_total",
        "top_products_per_category",
        "high_value_customers_above_average",
        "products_priced_above_category_average",
        "campaign_roi_and_attribution",
        "discount_effectiveness_and_payment_mix",
    }
    assert expected_names.issubset(queries.keys())

    for name in expected_names:
        df = populated_db.run_named_query(name)
        assert not df.empty, f"Query '{name}' unexpectedly returned 0 rows."


def test_monthly_running_total_and_top_products_window_functions(
    populated_db: DatabaseManager,
) -> None:
    monthly_df = populated_db.run_named_query("monthly_revenue_growth_and_running_total")
    assert len(monthly_df) >= 12
    assert pd.isna(monthly_df["prev_month_revenue_inr"].iloc[0])
    # Running cumulative revenue must be strictly non-decreasing
    assert (monthly_df["cumulative_revenue_inr"].diff().dropna() >= 0).all()

    top_products_df = populated_db.run_named_query("top_products_per_category")
    # Every category should have rank 1
    min_ranks = top_products_df.groupby("category")["category_revenue_rank"].min()
    assert (min_ranks == 1).all()

    # Category revenue share percentages should sum to ~100% per category
    share_sums = top_products_df.groupby("category")["category_revenue_share_pct"].sum()
    assert ((share_sums - 100.0).abs() <= 0.5).all()


def test_queries_work_on_novel_dataset_without_hardcoded_values(
    novel_unseen_dataset: dict[str, pd.DataFrame],
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "novel_queries.db"
    pipeline = DatabasePipeline(db_path=db_path)
    pipeline.run_from_dataframes(novel_unseen_dataset, run_id="novel_queries")

    regional = pipeline.db_manager.run_named_query("regional_revenue_summary")
    assert set(regional["city"].tolist()) == {"Reykjavik", "Austin", "Kyoto"}

    campaigns = pipeline.db_manager.run_named_query("campaign_roi_and_attribution")
    assert set(campaigns["campaign_name"].tolist()) == {"Aurora Launch", "Solstice Blitz"}
