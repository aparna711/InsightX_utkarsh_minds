"""SQLite database manager using parameterized queries and idempotent upserts."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PROJECT_ROOT
from src.data.cleaning_log import CleaningLog
from src.exceptions import DatabaseError


DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"
DEFAULT_QUERIES_PATH = PROJECT_ROOT / "sql" / "queries.sql"

_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NAMED_QUERY_RE = re.compile(r"^--\s*name:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")


def _validate_identifier(identifier: str) -> str:
    if not _SAFE_IDENTIFIER_RE.match(identifier):
        raise DatabaseError(f"Unsafe SQL identifier rejected: '{identifier}'")
    return identifier


def _to_sqlite_value(value: Any) -> Any:
    """Convert pandas/numpy/datetime values into SQLite-compatible Python primitives."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


class DatabaseManager:
    """Manages SQLite connections, schema initialization, parameterized queries, and upserts."""

    def __init__(self, db_path: str | Path = DEFAULT_CONFIG.database_path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with foreign keys enabled and automatic commit/rollback."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(f"SQLite operation failed: {exc}") from exc
        finally:
            conn.close()

    def initialize_schema(self, schema_path: str | Path = DEFAULT_SCHEMA_PATH) -> None:
        """Create normalized tables, constraints, indexes, and analytical views."""
        path = Path(schema_path)
        if not path.exists():
            raise DatabaseError(f"Schema SQL file not found: {path}")

        sql_script = path.read_text(encoding="utf-8")
        try:
            with self.connection() as conn:
                conn.executescript(sql_script)
        except DatabaseError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to initialize SQLite schema from '{path}': {exc}") from exc

    def get_table_columns(self, table_name: str) -> list[str]:
        """Return ordered column names for an existing table."""
        safe_table = _validate_identifier(table_name)
        with self.connection() as conn:
            rows = conn.execute(f"PRAGMA table_info({safe_table});").fetchall()
        if not rows:
            raise DatabaseError(f"Table '{safe_table}' does not exist in database '{self.db_path}'.")
        return [str(row["name"]) for row in rows]

    def execute(
        self,
        query: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
    ) -> int:
        """Execute a parameterized DML/DDL statement and return affected row count."""
        with self.connection() as conn:
            cursor = conn.execute(query, params or ())
            return cursor.rowcount

    def fetch_all(
        self,
        query: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a parameterized SELECT query and return rows as dictionaries."""
        with self.connection() as conn:
            rows = conn.execute(query, params or ()).fetchall()
        return [dict(row) for row in rows]

    def fetch_dataframe(
        self,
        query: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Execute a parameterized SELECT query and return results as a pandas DataFrame."""
        with self.connection() as conn:
            cursor = conn.execute(query, params or ())
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
        if not columns:
            return pd.DataFrame()
        return pd.DataFrame([tuple(row) for row in rows], columns=columns)

    def upsert_dataframe(
        self,
        table_name: str,
        df: pd.DataFrame,
        conflict_column: str,
    ) -> int:
        """Idempotently insert or update DataFrame rows using parameterized ON CONFLICT."""
        safe_table = _validate_identifier(table_name)
        safe_pk = _validate_identifier(conflict_column)
        if df.empty:
            return 0

        table_cols = self.get_table_columns(safe_table)
        target_cols = [col for col in table_cols if col in df.columns]
        if safe_pk not in target_cols:
            raise DatabaseError(
                f"Conflict column '{safe_pk}' missing from DataFrame for table '{safe_table}'."
            )

        quoted_cols = ", ".join(target_cols)
        placeholders = ", ".join("?" for _ in target_cols)
        update_cols = [col for col in target_cols if col != safe_pk]

        if update_cols:
            assignments = ", ".join(f"{col} = excluded.{col}" for col in update_cols)
            sql = (
                f"INSERT INTO {safe_table} ({quoted_cols}) VALUES ({placeholders}) "
                f"ON CONFLICT({safe_pk}) DO UPDATE SET {assignments};"
            )
        else:
            sql = (
                f"INSERT INTO {safe_table} ({quoted_cols}) VALUES ({placeholders}) "
                f"ON CONFLICT({safe_pk}) DO NOTHING;"
            )

        records = [
            tuple(_to_sqlite_value(val) for val in row)
            for row in df[target_cols].itertuples(index=False, name=None)
        ]

        with self.connection() as conn:
            conn.executemany(sql, records)
        return len(records)

    def save_cleaning_log(self, cleaning_log: CleaningLog, run_id: str) -> int:
        """Persist CleaningLog entries idempotently for a given run_id."""
        with self.connection() as conn:
            conn.execute("DELETE FROM cleaning_logs WHERE run_id = ?;", (run_id,))
            if len(cleaning_log) == 0:
                return 0
            records = [
                (
                    run_id,
                    entry.timestamp,
                    entry.table_name,
                    entry.column_name,
                    entry.issue_type,
                    entry.action_taken,
                    entry.rows_affected,
                    entry.reason,
                    json.dumps(entry.details, default=str),
                )
                for entry in cleaning_log.entries
            ]
            conn.executemany(
                """
                INSERT INTO cleaning_logs (
                    run_id, logged_at, table_name, column_name,
                    issue_type, action_taken, rows_affected, reason, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                records,
            )
            return len(records)

    def get_table_counts(
        self,
        table_names: Sequence[str] = (
            "locations",
            "customers",
            "products",
            "discounts",
            "campaigns",
            "transactions",
            "cleaning_logs",
        ),
    ) -> dict[str, int]:
        """Return row counts for core database tables."""
        counts: dict[str, int] = {}
        with self.connection() as conn:
            for name in table_names:
                safe_name = _validate_identifier(name)
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {safe_name};").fetchone()
                counts[safe_name] = int(row["cnt"])
        return counts

    @staticmethod
    def load_named_queries(sql_path: str | Path = DEFAULT_QUERIES_PATH) -> dict[str, str]:
        """Parse `-- name: <query_name>` blocks from a SQL file."""
        path = Path(sql_path)
        if not path.exists():
            raise DatabaseError(f"Queries SQL file not found: {path}")

        queries: dict[str, str] = {}
        current_name: str | None = None
        buffer: list[str] = []

        for line in path.read_text(encoding="utf-8").splitlines():
            match = _NAMED_QUERY_RE.match(line.strip())
            if match:
                if current_name is not None:
                    sql_text = "\n".join(buffer).strip()
                    if sql_text:
                        queries[current_name] = sql_text
                current_name = match.group(1)
                buffer = []
            elif current_name is not None:
                buffer.append(line)

        if current_name is not None:
            sql_text = "\n".join(buffer).strip()
            if sql_text:
                queries[current_name] = sql_text

        return queries

    def run_named_query(
        self,
        query_name: str,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
        sql_path: str | Path = DEFAULT_QUERIES_PATH,
    ) -> pd.DataFrame:
        """Execute a named query from sql/queries.sql using parameterized bindings."""
        queries = self.load_named_queries(sql_path)
        if query_name not in queries:
            available = ", ".join(sorted(queries))
            raise DatabaseError(
                f"Named query '{query_name}' not found in '{sql_path}'. Available: {available}"
            )
        return self.fetch_dataframe(queries[query_name], params=params)
