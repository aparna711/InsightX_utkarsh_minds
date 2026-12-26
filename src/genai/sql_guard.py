"""Strict read-only SQL validation and SQLite authorizer execution guard."""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.exceptions import GenAIError


_MARKDOWN_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_SINGLE_QUOTED_RE = re.compile(r"'(?:''|[^'])*'")
_DOUBLE_QUOTED_RE = re.compile(r'"(?:""|[^"])*"')
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")

_FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "EXPLAIN",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "TRIGGER",
        "INDEX",
        "VIEW",
        "GRANT",
        "REVOKE",
    }
)

_ALLOWED_AUTHORIZER_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    }
)

_BLOCKED_SQL_FUNCTIONS: frozenset[str] = frozenset(
    {
        "load_extension",
        "fts3_tokenizer",
    }
)


@dataclass(frozen=True)
class QueryExecutionResult:
    """Result from executing a validated read-only SELECT query."""

    sql: str
    executed_sql: str
    dataframe: pd.DataFrame
    row_count: int
    truncated: bool
    elapsed_ms: float


class SQLSafetyValidator:
    """Validates that generated SQL is a single read-only SELECT (or CTE) statement."""

    @staticmethod
    def _strip_comments_and_literals(sql: str) -> str:
        """Replace string/identifier literals and comments with spaces for safe token checks."""
        no_block = _BLOCK_COMMENT_RE.sub(" ", sql)
        no_line = _LINE_COMMENT_RE.sub(" ", no_block)
        no_single = _SINGLE_QUOTED_RE.sub(" '' ", no_line)
        return _DOUBLE_QUOTED_RE.sub(' "" ', no_single)

    @classmethod
    def validate_select_sql(cls, raw_sql: str) -> str:
        """Return sanitized single-SELECT SQL or raise GenAIError if unsafe."""
        if not isinstance(raw_sql, str) or not raw_sql.strip():
            raise GenAIError("SQL query is empty.")

        cleaned = _MARKDOWN_FENCE_RE.sub("", raw_sql).strip()
        if cleaned.endswith(";"):
            cleaned = cleaned[:-1].strip()

        if not cleaned:
            raise GenAIError("SQL query is empty after stripping formatting.")

        # Strip comments and string literals before scanning for semicolons/keywords
        scrubbed = cls._strip_comments_and_literals(cleaned)

        if ";" in scrubbed:
            raise GenAIError("Stacked or multiple SQL statements (semicolons) are not allowed.")

        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", scrubbed.upper())
        if not tokens:
            raise GenAIError("No valid SQL keywords detected.")

        first_keyword = tokens[0]
        if first_keyword not in {"SELECT", "WITH"}:
            raise GenAIError(
                f"Only a single SELECT query (including WITH CTEs) is allowed; got '{first_keyword}'."
            )

        if first_keyword == "WITH" and "SELECT" not in tokens[1:]:
            raise GenAIError("CTE (WITH) query must contain a SELECT statement.")

        forbidden_found = [tok for tok in tokens if tok in _FORBIDDEN_KEYWORDS]
        if forbidden_found:
            raise GenAIError(
                f"Forbidden SQL operation(s) detected and rejected: {', '.join(sorted(set(forbidden_found)))}."
            )

        # Strip comments from the returned SQL as well to avoid hidden comment payloads
        no_comments = _BLOCK_COMMENT_RE.sub(" ", cleaned)
        no_comments = _LINE_COMMENT_RE.sub(" ", no_comments).strip()
        return no_comments


def _read_only_authorizer(
    action_code: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """SQLite authorizer callback permitting ONLY read/select/safe-function operations."""
    if action_code not in _ALLOWED_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action_code == sqlite3.SQLITE_FUNCTION and arg1 and arg1.lower() in _BLOCKED_SQL_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


class ReadOnlySQLExecutor:
    """Executes validated SELECT queries against SQLite in read-only mode with limits."""

    def __init__(
        self,
        db_path: str | Path,
        max_rows: int = 200,
        timeout_seconds: float = 2.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_rows = max(1, int(max_rows))
        self.timeout_seconds = max(0.05, float(timeout_seconds))

    def open_readonly_connection(self) -> sqlite3.Connection:
        """Open a strict URI mode=ro SQLite connection with the read-only authorizer."""
        if not self.db_path.exists():
            raise GenAIError(f"SQLite database does not exist: {self.db_path}")

        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.set_authorizer(_read_only_authorizer)
        return conn

    def execute_select(
        self,
        raw_sql: str,
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
    ) -> QueryExecutionResult:
        """Validate SQL, enforce row/time limits, and run via read-only authorizer."""
        clean_sql = SQLSafetyValidator.validate_select_sql(raw_sql)
        row_cap = max(1, int(max_rows)) if max_rows is not None else self.max_rows
        timeout = max(0.05, float(timeout_seconds)) if timeout_seconds is not None else self.timeout_seconds

        # Wrap query to guarantee a strict row limit even if inner SQL has a higher LIMIT or none
        bounded_sql = f"SELECT * FROM ({clean_sql}) AS _insightx_q LIMIT {row_cap + 1};"

        conn = self.open_readonly_connection()
        start_time = time.monotonic()

        def _progress_handler() -> int:
            if (time.monotonic() - start_time) > timeout:
                return 1  # Interrupt long-running query
            return 0

        conn.set_progress_handler(_progress_handler, 1000)

        try:
            cursor = conn.execute(bounded_sql)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchmany(row_cap + 1)
            elapsed_ms = round((time.monotonic() - start_time) * 1000.0, 2)
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                raise GenAIError(f"Query exceeded runtime limit of {timeout:.2f}s and was stopped.") from exc
            raise GenAIError(f"Query execution rejected or failed: {msg}") from exc
        except sqlite3.DatabaseError as exc:
            raise GenAIError(f"Read-only SQLite execution blocked: {exc}") from exc
        finally:
            conn.close()

        truncated = len(rows) > row_cap
        final_rows = rows[:row_cap]
        df = pd.DataFrame([tuple(r) for r in final_rows], columns=columns) if columns else pd.DataFrame()

        return QueryExecutionResult(
            sql=clean_sql,
            executed_sql=bounded_sql,
            dataframe=df,
            row_count=len(df),
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )
