"""Database schema, DatabaseManager, and ETL pipeline tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.database.db_manager import DatabaseManager
from src.database.pipeline import DatabasePipeline
from src.exceptions import DatabaseError


def test_schema_creation_and_constraints_enforced(tmp_path: Path) -> None:
    db_path = tmp_path / "test_constraints.db"
    db = DatabaseManager(db_path)
    db.initialize_schema()

    counts = db.get_table_counts()
    assert set(counts.keys()) == {
        "locations",
        "customers",
        "products",
        "discounts",
        "campaigns",
        "transactions",
        "cleaning_logs",
    }
    assert all(v == 0 for v in counts.values())

    # Insert valid parent location
    db.execute(
        """
        INSERT INTO locations (location_id, city, state, region, tier, delivery_hub_active)
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        ("LOC-1", "Pune", "Maharashtra", "West", "Tier 1", 1),
    )

    # Foreign key constraint rejects orphan customer location_id
    with pytest.raises(DatabaseError, match="FOREIGN KEY constraint failed"):
        db.execute(
            """
            INSERT INTO customers (customer_id, customer_name, email, segment, location_id, signup_date, loyalty_points)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            ("CUST-1", "Test User", "t@example.com", "Retail", "LOC-MISSING", "2025-01-01", 10),
        )

    # CHECK constraint rejects non-positive product unit_price_inr
    with pytest.raises(DatabaseError, match="CHECK constraint failed"):
        db.execute(
            """
            INSERT INTO products (product_id, product_name, category, sub_category, unit_cost_inr, unit_price_inr, stock_qty)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            ("PROD-1", "Widget", "Gadgets", "Mini", 50.0, 0.0, 10),
        )

    # CHECK constraint rejects inverted discount date range
    with pytest.raises(DatabaseError, match="CHECK constraint failed"):
        db.execute(
            """
            INSERT INTO discounts (discount_id, discount_code, discount_type, discount_value, min_order_inr, start_date, end_date, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            ("DISC-1", "BADDATE", "Percentage", 10.0, 100.0, "2025-12-01", "2025-01-01", 1),
        )


def test_parameterized_queries_prevent_sql_injection(tmp_path: Path) -> None:
    db_path = tmp_path / "test_injection.db"
    db = DatabaseManager(db_path)
    db.initialize_schema()

    malicious_city = "TestCity'); DROP TABLE locations; --"
    db.execute(
        """
        INSERT INTO locations (location_id, city, state, region, tier, delivery_hub_active)
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        ("LOC-99", malicious_city, "StateX", "RegionY", "Tier 2", 1),
    )

    rows = db.fetch_all("SELECT city FROM locations WHERE location_id = ?;", ("LOC-99",))
    assert len(rows) == 1
    assert rows[0]["city"] == malicious_city

    with pytest.raises(DatabaseError, match="Unsafe SQL identifier"):
        db.get_table_columns("locations; DROP TABLE locations")


def test_pipeline_loads_cleans_and_is_safe_on_repeated_runs(
    generated_dataset_dir: Path,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "insightx.db"
    processed_dir = tmp_path / "processed"

    pipeline = DatabasePipeline(db_path=db_path)
    first_run = pipeline.run_from_directory(
        raw_dir=generated_dataset_dir,
        processed_dir=processed_dir,
        run_id="run_001",
    )

    assert first_run.db_table_counts["locations"] > 0
    assert first_run.db_table_counts["customers"] > 0
    assert first_run.db_table_counts["products"] > 0
    assert first_run.db_table_counts["discounts"] > 0
    assert first_run.db_table_counts["campaigns"] > 0
    assert first_run.db_table_counts["transactions"] > 0
    assert first_run.db_table_counts["cleaning_logs"] > 0
    assert (processed_dir / "cleaning_log.json").exists()

    # Run a second time with the same run_id and verify zero duplication / errors
    second_run = pipeline.run_from_directory(
        raw_dir=generated_dataset_dir,
        processed_dir=processed_dir,
        run_id="run_001",
    )
    assert second_run.db_table_counts == first_run.db_table_counts


def test_pipeline_upserts_updates_and_works_on_novel_dataset(
    novel_unseen_dataset: dict[str, pd.DataFrame],
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "novel.db"
    pipeline = DatabasePipeline(db_path=db_path)
    result = pipeline.run_from_dataframes(novel_unseen_dataset, run_id="novel_1")

    assert result.db_table_counts["locations"] == 3
    assert result.db_table_counts["campaigns"] == 2
    assert result.db_table_counts["transactions"] == 8

    # Update a product price and re-run to verify ON CONFLICT UPDATE behavior
    updated_dataset = {k: v.copy() for k, v in novel_unseen_dataset.items()}
    updated_dataset["products"].loc[0, "unit_price_inr"] = 5400.0

    second_result = pipeline.run_from_dataframes(updated_dataset, run_id="novel_1")
    assert second_result.db_table_counts == result.db_table_counts

    price_df = pipeline.db_manager.fetch_dataframe(
        "SELECT unit_price_inr FROM products WHERE product_id = ?;",
        ("P1",),
    )
    assert price_df["unit_price_inr"].iloc[0] == 5400.0
