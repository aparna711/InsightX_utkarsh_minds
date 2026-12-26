"""Tests for DataProcessor transformations, CleaningLog, and dataset agnosticism."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import DataLoader
from src.data.processor import DataProcessor
from src.data.schemas import ColumnRule, TableSchema
from src.data.validator import DataValidator
from src.exceptions import DataProcessingError, SchemaValidationError


def test_processor_handles_all_anomalies_and_logs_every_decision(
    generated_dataset_dir: Path,
    tmp_path: Path,
) -> None:
    loader = DataLoader()
    raw_tables = loader.load_directory(generated_dataset_dir)

    processor = DataProcessor(outlier_method="iqr", add_outlier_flags=True)
    cleaned_tables, log = processor.process_dataset(raw_tables, drop_orphan_fks=True)

    # Every table should be non-empty and cleaner
    assert set(cleaned_tables.keys()) == set(raw_tables.keys())
    assert len(log) > 0

    log_df = log.to_dataframe()
    assert not log_df.empty
    assert log_df["reason"].str.len().gt(10).all()

    txns = cleaned_tables["transactions"]
    # Primary keys must be unique & non-null
    assert txns["transaction_id"].is_unique
    assert txns["transaction_id"].isna().sum() == 0

    # Numeric constraints enforced
    assert (txns["quantity"] >= 1).all()
    assert (txns["unit_price_inr"] > 0).all()
    assert (txns["discount_pct"] >= 0).all() and (txns["discount_pct"] <= 100).all()

    # Derived columns calculated dynamically
    assert {"gross_amount_inr", "discount_amount_inr", "net_amount_inr", "transaction_month"}.issubset(
        txns.columns
    )
    expected_gross = (txns["quantity"].astype(float) * txns["unit_price_inr"].astype(float)).round(2)
    pd.testing.assert_series_equal(txns["gross_amount_inr"], expected_gross, check_names=False)

    # Outlier flag column exists and outliers were handled
    assert "is_outlier_unit_price_inr" in txns.columns
    assert txns["is_outlier_unit_price_inr"].sum() > 0

    # Re-validation should find zero structural errors and zero duplicate PKs / inconsistent categories
    validator = DataValidator()
    post_report = validator.validate_dataset(cleaned_tables)
    remaining_types = {issue.issue_type for issue in post_report.all_issues()}
    assert "exact_duplicates" not in remaining_types
    assert "primary_key_duplicates" not in remaining_types
    assert "inconsistent_category_names" not in remaining_types
    assert "invalid_date_order" not in remaining_types
    assert "orphan_foreign_key" not in remaining_types

    # Save processed outputs and cleaning_log.json
    saved = processor.save_processed(cleaned_tables, tmp_path / "processed")
    assert saved["cleaning_log"].exists()
    assert (tmp_path / "processed" / "transactions.csv").exists()


def test_processor_works_on_novel_dataset_without_hardcoded_entities(
    novel_unseen_dataset: dict[str, pd.DataFrame],
) -> None:
    processor = DataProcessor()
    cleaned, log = processor.process_dataset(novel_unseen_dataset)

    # New unseen cities, categories, channels, payment methods normalized dynamically
    cities = set(cleaned["locations"]["city"].tolist())
    assert cities == {"Reykjavik", "Austin", "Kyoto"}
    assert cleaned["locations"]["location_id"].is_unique

    categories = set(cleaned["products"]["category"].tolist())
    assert categories == {"Photonics", "Clean-Tech"} or categories == {"Photonics", "Clean Tech"}
    assert len(categories) == 2  # "Clean-Tech" and "clean tech " merged dynamically

    channels = set(cleaned["marketing_campaigns"]["channel"].tolist())
    assert len(channels) == 1  # "Podcast & Audio" and "podcast and audio" merged dynamically

    payments = set(cleaned["transactions"]["payment_method"].tolist())
    assert payments == {"Wire"}

    # Inverted date in marketing_campaigns fixed/nullified and logged
    camp_m2 = cleaned["marketing_campaigns"].loc[cleaned["marketing_campaigns"]["campaign_id"] == "M2"]
    assert pd.isna(camp_m2["end_date"].iloc[0])

    # Formatted currency "₹2,800.00" parsed, negative quantity fixed, outlier capped
    txns = cleaned["transactions"]
    assert (txns["quantity"] >= 1).all()
    assert txns["unit_price_inr"].max() < 450000.0
    assert any(e.issue_type == "inconsistent_category_names" for e in log.entries)


def test_processor_deduplicates_primary_key_keeping_most_complete_row() -> None:
    schema = TableSchema(
        name="items",
        primary_key="id",
        columns={
            "id": ColumnRule("id", "string", nullable=False, missing_strategy="drop_row"),
            "label": ColumnRule("label", "category", nullable=True, missing_strategy="keep"),
            "notes": ColumnRule("notes", "string", nullable=True, missing_strategy="keep"),
        },
    )
    df = pd.DataFrame(
        {
            "id": ["I1", "I1"],
            "label": ["Alpha", "alpha"],
            "notes": [None, "Complete record"],
        }
    )

    processor = DataProcessor()
    cleaned = processor.process_table(df, "items", schema=schema)
    assert len(cleaned) == 1
    assert cleaned["notes"].iloc[0] == "Complete record"


def test_processor_outlier_cap_never_produces_negative_values() -> None:
    schema = TableSchema(
        name="sales",
        columns={
            "amount": ColumnRule(
                "amount",
                "float",
                min_value=0.0,
                allow_negative=False,
                detect_outliers=True,
                outlier_strategy="cap",
            )
        },
    )
    df = pd.DataFrame({"amount": [10.0, 12.0, 11.0, 13.0, 10000.0]})
    processor = DataProcessor()
    cleaned = processor.process_table(df, "sales", schema=schema)
    assert (cleaned["amount"] >= 0.0).all()
    assert cleaned["is_outlier_amount"].iloc[-1]


def test_processor_raises_on_invalid_input_or_missing_required_column() -> None:
    processor = DataProcessor()
    with pytest.raises(DataProcessingError, match="Expected pandas DataFrame"):
        processor.process_table(["not", "a", "df"], "bad")  # type: ignore[arg-type]

    with pytest.raises(SchemaValidationError, match="Missing required column"):
        processor.process_table(pd.DataFrame({"wrong_col": [1, 2]}), "locations")
