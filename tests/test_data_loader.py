"""Tests for DataLoader file/directory ingestion and error handling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import DataLoader
from src.exceptions import DataLoadError


def test_load_file_supports_csv_json_and_parquet(tmp_path: Path) -> None:
    sample = pd.DataFrame({"id": ["A1", "A2"], "amount": [100.0, 250.5]})
    csv_path = tmp_path / "sample.csv"
    json_path = tmp_path / "sample.json"
    parquet_path = tmp_path / "sample.parquet"

    sample.to_csv(csv_path, index=False)
    sample.to_json(json_path, orient="records")
    sample.to_parquet(parquet_path, index=False)

    loader = DataLoader()
    pd.testing.assert_frame_equal(loader.load_file(csv_path), sample)
    pd.testing.assert_frame_equal(loader.load_file(json_path), sample)
    pd.testing.assert_frame_equal(loader.load_file(parquet_path), sample)


def test_load_directory_loads_all_or_requested_tables(generated_dataset_dir: Path) -> None:
    loader = DataLoader()
    all_tables = loader.load_directory(generated_dataset_dir)
    assert len(all_tables) == 6
    assert "transactions" in all_tables

    subset = loader.load_directory(generated_dataset_dir, table_names=["locations", "products"])
    assert set(subset.keys()) == {"locations", "products"}


def test_load_file_raises_data_load_error_for_invalid_inputs(tmp_path: Path) -> None:
    loader = DataLoader()

    with pytest.raises(DataLoadError, match="does not exist"):
        loader.load_file(tmp_path / "missing.csv")

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(DataLoadError, match="empty"):
        loader.load_file(empty_file)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(DataLoadError, match="Unsupported file format"):
        loader.load_file(bad_ext)

    with pytest.raises(DataLoadError, match="Expected a file"):
        loader.load_file(tmp_path)


def test_load_directory_raises_when_expected_table_missing(tmp_path: Path) -> None:
    loader = DataLoader()
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "locations.csv", index=False)

    with pytest.raises(DataLoadError, match="Missing expected dataset file"):
        loader.load_directory(tmp_path, table_names=["locations", "transactions"])

    with pytest.raises(DataLoadError, match="does not exist"):
        loader.load_directory(tmp_path / "nonexistent_dir")
