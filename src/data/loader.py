"""Dataset loading utilities with robust format support and exception handling."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.exceptions import DataLoadError


class DataLoader:
    """Loads single tabular files or multi-table directories into pandas DataFrames."""

    SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".csv", ".json", ".parquet", ".xlsx", ".xls"})
    CSV_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "latin-1")

    def load_file(self, file_path: str | Path, **kwargs: Any) -> pd.DataFrame:
        """Load a single file into a DataFrame with encoding and error handling."""
        path = Path(file_path)
        if not path.exists():
            raise DataLoadError(f"File does not exist: {path}")
        if not path.is_file():
            raise DataLoadError(f"Expected a file but got directory/non-file: {path}")
        if path.stat().st_size == 0:
            raise DataLoadError(f"File is empty (0 bytes): {path}")

        suffix = path.suffix.lower()
        if suffix not in self.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(self.SUPPORTED_EXTENSIONS))
            raise DataLoadError(
                f"Unsupported file format '{suffix}' for '{path.name}'. Supported: {supported}"
            )

        try:
            if suffix == ".csv":
                df = self._read_csv_with_fallback(path, **kwargs)
            elif suffix == ".json":
                df = pd.read_json(path, **kwargs)
            elif suffix == ".parquet":
                df = pd.read_parquet(path, **kwargs)
            else:
                df = pd.read_excel(path, **kwargs)
        except DataLoadError:
            raise
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError(f"File contains no tabular data: {path}") from exc
        except Exception as exc:
            raise DataLoadError(f"Failed to parse '{path}': {exc}") from exc

        if df.empty and len(df.columns) == 0:
            raise DataLoadError(f"Loaded DataFrame from '{path}' has no columns.")

        return df

    def load_directory(
        self,
        directory: str | Path,
        table_names: Sequence[str] | None = None,
        file_format: str = "csv",
    ) -> dict[str, pd.DataFrame]:
        """Load all matching tables (or specified table_names) from a directory."""
        dir_path = Path(directory)
        if not dir_path.exists():
            raise DataLoadError(f"Data directory does not exist: {dir_path}")
        if not dir_path.is_dir():
            raise DataLoadError(f"Expected a directory path, got: {dir_path}")

        ext = file_format if file_format.startswith(".") else f".{file_format}"
        ext = ext.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise DataLoadError(f"Unsupported file format '{ext}' for directory loading.")

        tables: dict[str, pd.DataFrame] = {}

        if table_names is not None:
            missing_files: list[str] = []
            for name in table_names:
                candidate = dir_path / f"{name}{ext}"
                if not candidate.exists():
                    missing_files.append(candidate.name)
                else:
                    tables[name] = self.load_file(candidate)
            if missing_files:
                raise DataLoadError(
                    f"Missing expected dataset file(s) in '{dir_path}': {', '.join(missing_files)}"
                )
            return tables

        matched_files = sorted(p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() == ext)
        if not matched_files:
            raise DataLoadError(f"No '{ext}' files found in directory: {dir_path}")

        for file_path in matched_files:
            tables[file_path.stem] = self.load_file(file_path)

        return tables

    def _read_csv_with_fallback(self, path: Path, **kwargs: Any) -> pd.DataFrame:
        if "encoding" in kwargs:
            return pd.read_csv(path, **kwargs)

        last_exc: Exception | None = None
        for encoding in self.CSV_ENCODINGS:
            try:
                return pd.read_csv(path, encoding=encoding, **kwargs)
            except UnicodeDecodeError as exc:
                last_exc = exc
                continue
        raise DataLoadError(
            f"Unable to decode CSV '{path}' with encodings {self.CSV_ENCODINGS}: {last_exc}"
        )
