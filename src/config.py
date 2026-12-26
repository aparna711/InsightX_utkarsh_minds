"""Configuration helpers for InsightX."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    """Runtime path and pipeline settings loaded from environment variables."""

    raw_data_dir: Path = PROJECT_ROOT / os.getenv("DATA_RAW_DIR", "data/raw")
    processed_data_dir: Path = PROJECT_ROOT / os.getenv("DATA_PROCESSED_DIR", "data/processed")
    database_path: Path = PROJECT_ROOT / os.getenv("DATABASE_PATH", "database/insightx.db")
    dummy_data_seed: int = int(os.getenv("DUMMY_DATA_SEED", "42"))
    dummy_data_months: int = int(os.getenv("DUMMY_DATA_MONTHS", "12"))


DEFAULT_CONFIG = AppConfig()
