"""Tests for DataValidator detection across standard and unseen datasets."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.schemas import ColumnRule, TableSchema
from src.data.validator import DataValidator
from src.exceptions import DataValidationError, SchemaValidationError


def test_validator_detects_all_table_level_anomalies() -> None:
    schema = TableSchema(
        name="orders",
        primary_key="order_id",
        columns={
            "order_id": ColumnRule("order_id", "string", nullable=False),
            "order_date": ColumnRule("order_date", "date", nullable=False),
            "category": ColumnRule("category", "category", nullable=False),
            "qty": ColumnRule("qty", "int", min_value=1, allow_negative=False, detect_outliers=True),
            "amount": ColumnRule("amount", "float", min_value=0.0, allow_negative=False, detect_outliers=True),
        },
    )

    df = pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O3", "O4", "O5", "O6", "O7", "O7", "O8", "O9"],
            "order_date": [
                "2025-01-01",
                "2025-01-02",
                "not_a_date",
                "2025-01-04",
                "2025-01-05",
                "2025-01-06",
                "2025-01-07",
                "2025-01-07",
                "2025-01-08",
                "2025-01-09",
            ],
            "category": [
                "Widgets",
                "widgets",
                "  Widgets  ",
                "Gadgets",
                "Gadgets",
                "Gadgets",
                "Gadgets",
                "Gadgets",
                "N/A",
                "Gadgets",
            ],
            "qty": [1, 2, 1, -5, 2, 1, 2, 2, "two", 85],
            "amount": [100.0, "₹200.00", 150.0, 180.0, -50.0, 120.0, 130.0, 130.0, 140.0, 25000.0],
        }
    )

    validator = DataValidator()
    res = validator.validate_table(df, "orders", schema=schema)
    issue_types = res.issue_types

    assert "exact_duplicates" in issue_types
    assert "primary_key_duplicates" in issue_types
    assert "missing_values" in issue_types
    assert "wrong_data_type" in issue_types
    assert "invalid_value" in issue_types
    assert "outliers" in issue_types
    assert "inconsistent_category_names" in issue_types


def test_validator_strict_mode_raises_on_missing_required_column_and_errors() -> None:
    validator = DataValidator()
    df_missing_col = pd.DataFrame({"location_id": ["L1"]})

    with pytest.raises(SchemaValidationError, match="Missing required column"):
        validator.validate_table(df_missing_col, "locations", strict=True)

    df_bad_data = pd.DataFrame(
        {
            "location_id": ["L1", "L1"],
            "city": ["Alpha", "Alpha"],
            "state": ["S1", "S1"],
            "region": ["R1", "R1"],
            "tier": ["T1", "T1"],
            "delivery_hub_active": [True, True],
        }
    )
    with pytest.raises(DataValidationError, match="duplicate primary key"):
        validator.validate_table(df_bad_data, "locations", strict=True)


def test_validator_works_on_novel_dataset_and_inferred_schema(
    novel_unseen_dataset: dict[str, pd.DataFrame],
) -> None:
    validator = DataValidator()
    report = validator.validate_dataset(novel_unseen_dataset)

    assert report.has_errors
    assert "invalid_date_order" in {i.issue_type for i in report.all_issues()}
    assert "inconsistent_category_names" in {i.issue_type for i in report.all_issues()}
    assert "outliers" in {i.issue_type for i in report.all_issues()}

    # Completely unfamiliar custom table using inferred schema
    custom_df = pd.DataFrame(
        {
            "sensor_id": ["S1", "S2", "S3", "S4", "S5"],
            "zone": ["North Wing", "north wing", "NORTH WING", "South Wing", "South Wing"],
            "reading": [10.2, 10.5, 10.1, 10.4, 999.0],
        }
    )
    custom_result = validator.validate_table(custom_df, "iot_readings")
    assert "inconsistent_category_names" in custom_result.issue_types
    assert "outliers" in custom_result.issue_types
