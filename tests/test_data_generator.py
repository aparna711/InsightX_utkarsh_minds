"""Tests for the seeded dummy data generator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.generate_dummy_data import generate_dummy_dataset
from src.data.validator import DataValidator


def test_generator_creates_all_six_tables_and_is_reproducible(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    tables_a = generate_dummy_dataset(output_dir=dir_a, seed=99, months=12, n_transactions=300)
    tables_b = generate_dummy_dataset(output_dir=dir_b, seed=99, months=12, n_transactions=300)

    expected_tables = {
        "locations",
        "customers",
        "products",
        "discounts",
        "marketing_campaigns",
        "transactions",
    }
    assert set(tables_a.keys()) == expected_tables
    for name in expected_tables:
        assert (dir_a / f"{name}.csv").exists()
        pd.testing.assert_frame_equal(tables_a[name], tables_b[name])


def test_generator_spans_many_months_and_injects_all_anomaly_types(
    generated_dataset_dir: Path,
) -> None:
    txns = pd.read_csv(generated_dataset_dir / "transactions.csv")
    parsed_dates = pd.to_datetime(txns["transaction_date"], errors="coerce", format="mixed").dropna()
    distinct_months = parsed_dates.dt.to_period("M").nunique()
    assert distinct_months >= 12

    validator = DataValidator()
    loaded = {
        p.stem: pd.read_csv(p)
        for p in generated_dataset_dir.glob("*.csv")
    }
    report = validator.validate_dataset(loaded)
    detected_types = {issue.issue_type for issue in report.all_issues()}

    assert "missing_values" in detected_types
    assert "exact_duplicates" in detected_types
    assert "primary_key_duplicates" in detected_types
    assert "wrong_data_type" in detected_types
    assert "invalid_value" in detected_types
    assert "invalid_date_order" in detected_types
    assert "outliers" in detected_types
    assert "inconsistent_category_names" in detected_types
    assert "orphan_foreign_key" in detected_types
