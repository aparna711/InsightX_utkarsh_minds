"""Idempotent ETL pipeline: Load raw data -> Validate -> Clean -> Upsert into SQLite."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from src.config import DEFAULT_CONFIG
from src.data.cleaning_log import CleaningLog
from src.data.loader import DataLoader
from src.data.processor import DataProcessor
from src.data.schemas import DEFAULT_DATASET_SCHEMAS, TableSchema
from src.data.validator import DataValidator, ValidationReport
from src.database.db_manager import DEFAULT_SCHEMA_PATH, DatabaseManager


# Ordered parent-before-child loading sequence to satisfy SQLite foreign key constraints
_TABLE_LOAD_ORDER: tuple[tuple[str, str, str], ...] = (
    ("locations", "locations", "location_id"),
    ("discounts", "discounts", "discount_id"),
    ("marketing_campaigns", "campaigns", "campaign_id"),
    ("products", "products", "product_id"),
    ("customers", "customers", "customer_id"),
    ("transactions", "transactions", "transaction_id"),
)


@dataclass
class PipelineResult:
    """Summary returned after an ETL pipeline run."""

    run_id: str
    raw_validation: ValidationReport
    cleaning_log: CleaningLog
    upserted_rows: dict[str, int]
    db_table_counts: dict[str, int]
    cleaned_tables: dict[str, pd.DataFrame]

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "raw_validation": self.raw_validation.summary(),
            "cleaning_log": self.cleaning_log.summary(),
            "upserted_rows": self.upserted_rows,
            "db_table_counts": self.db_table_counts,
        }


class DatabasePipeline:
    """Orchestrates loading, validation, cleaning, and idempotent SQLite loading."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_CONFIG.database_path,
        schema_path: str | Path = DEFAULT_SCHEMA_PATH,
        outlier_method: Literal["iqr", "mad"] = "iqr",
    ) -> None:
        self.db_manager = DatabaseManager(db_path=db_path)
        self.schema_path = Path(schema_path)
        self.loader = DataLoader()
        self.validator = DataValidator(outlier_method=outlier_method)
        self.processor = DataProcessor(outlier_method=outlier_method, add_outlier_flags=True)

    def run_from_directory(
        self,
        raw_dir: str | Path = DEFAULT_CONFIG.raw_data_dir,
        processed_dir: str | Path | None = None,
        file_format: str = "csv",
        run_id: str = "default_run",
    ) -> PipelineResult:
        """Load raw files from a directory, clean them, and upsert into SQLite."""
        raw_tables = self.loader.load_directory(raw_dir, file_format=file_format)
        return self.run_from_dataframes(
            raw_tables=raw_tables,
            processed_dir=processed_dir,
            run_id=run_id,
        )

    def run_from_dataframes(
        self,
        raw_tables: dict[str, pd.DataFrame],
        processed_dir: str | Path | None = None,
        run_id: str = "default_run",
    ) -> PipelineResult:
        """Validate, clean, and upsert a dictionary of DataFrames into SQLite."""
        normalized_input = self._normalize_input_table_keys(raw_tables)
        schemas = self._build_schema_map(normalized_input)

        raw_report = self.validator.validate_dataset(normalized_input, schemas=schemas, strict=False)
        cleaned_tables, cleaning_log = self.processor.process_dataset(
            normalized_input,
            schemas=schemas,
            drop_orphan_fks=True,
        )

        self.db_manager.initialize_schema(self.schema_path)

        upserted_rows: dict[str, int] = {}
        for source_key, db_table, pk_col in _TABLE_LOAD_ORDER:
            if source_key not in cleaned_tables:
                continue
            df = cleaned_tables[source_key]
            count = self.db_manager.upsert_dataframe(
                table_name=db_table,
                df=df,
                conflict_column=pk_col,
            )
            upserted_rows[db_table] = count

        upserted_rows["cleaning_logs"] = self.db_manager.save_cleaning_log(
            cleaning_log=cleaning_log,
            run_id=run_id,
        )

        if processed_dir is not None:
            self.processor.save_processed(cleaned_tables, processed_dir)

        db_counts = self.db_manager.get_table_counts()
        return PipelineResult(
            run_id=run_id,
            raw_validation=raw_report,
            cleaning_log=cleaning_log,
            upserted_rows=upserted_rows,
            db_table_counts=db_counts,
            cleaned_tables=cleaned_tables,
        )

    @staticmethod
    def _normalize_input_table_keys(raw_tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        normalized = dict(raw_tables)
        if "campaigns" in normalized and "marketing_campaigns" not in normalized:
            normalized["marketing_campaigns"] = normalized.pop("campaigns")
        return normalized

    @staticmethod
    def _build_schema_map(raw_tables: dict[str, pd.DataFrame]) -> dict[str, TableSchema]:
        return {
            name: DEFAULT_DATASET_SCHEMAS[name]
            for name in raw_tables
            if name in DEFAULT_DATASET_SCHEMAS
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run InsightX ETL pipeline into SQLite.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_CONFIG.raw_data_dir)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_CONFIG.database_path)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_CONFIG.processed_data_dir)
    parser.add_argument("--run-id", type=str, default="cli_run")
    args = parser.parse_args()

    pipeline = DatabasePipeline(db_path=args.db_path)
    result = pipeline.run_from_directory(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        run_id=args.run_id,
    )
    print("ETL Pipeline Summary:", result.summary())


if __name__ == "__main__":
    main()
