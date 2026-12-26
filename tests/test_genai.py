"""Tests for SQL safety validation, read-only SQLite authorizer, limits, and GenAI services."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.data.generate_dummy_data import generate_dummy_dataset
from src.database.pipeline import DatabasePipeline
from src.exceptions import GenAIError
from src.genai.analyst import AIDataAnalyst, AskYourDataEngine, resolve_gemini_api_key
from src.genai.sql_guard import ReadOnlySQLExecutor, SQLSafetyValidator


class _FakeLLMClient:
    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.last_prompt: str = ""

    def generate_text(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.response_text


@pytest.fixture()
def sample_sqlite_db(tmp_path: Path) -> Path:
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "readonly_test.db"
    generate_dummy_dataset(output_dir=raw_dir, seed=7, months=12, n_customers=40, n_transactions=150)
    DatabasePipeline(db_path=db_path).run_from_directory(raw_dir=raw_dir, run_id="genai_test")
    return db_path


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DROP TABLE transactions;",
        "DELETE FROM transactions WHERE quantity > 0;",
        "UPDATE transactions SET total_amount_inr = 0;",
        "INSERT INTO locations (location_id, city, state, region) VALUES ('X', 'A', 'B', 'C');",
        "ALTER TABLE customers ADD COLUMN foo TEXT;",
        "PRAGMA table_info(transactions);",
        "SELECT * FROM transactions; DROP TABLE transactions;",
        "WITH c AS (SELECT 1) SELECT * FROM c; DELETE FROM customers;",
        "/* sneaky */ DROP TABLE products",
    ],
)
def test_sql_validator_rejects_drop_delete_update_and_stacked_queries(unsafe_sql: str) -> None:
    with pytest.raises(GenAIError):
        SQLSafetyValidator.validate_select_sql(unsafe_sql)


def test_sql_validator_allows_single_select_and_ctes() -> None:
    simple = SQLSafetyValidator.validate_select_sql("```sql\nSELECT city, region FROM locations;\n```")
    assert simple == "SELECT city, region FROM locations"

    cte = SQLSafetyValidator.validate_select_sql(
        "WITH cte AS (SELECT category, COUNT(*) AS n FROM products GROUP BY category) SELECT * FROM cte;"
    )
    assert cte.startswith("WITH cte AS")


def test_readonly_authorizer_blocks_writes_even_directly(sample_sqlite_db: Path) -> None:
    executor = ReadOnlySQLExecutor(sample_sqlite_db, max_rows=50, timeout_seconds=2.0)
    conn = executor.open_readonly_connection()
    try:
        for stmt in (
            "DROP TABLE transactions;",
            "DELETE FROM transactions;",
            "UPDATE products SET unit_price_inr = 1.0;",
            "INSERT INTO locations (location_id, city, state, region) VALUES ('X', 'A', 'B', 'C');",
            "PRAGMA foreign_keys = OFF;",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(stmt)
    finally:
        conn.close()


def test_readonly_executor_enforces_row_limit_and_timeout(sample_sqlite_db: Path) -> None:
    executor = ReadOnlySQLExecutor(sample_sqlite_db, max_rows=5, timeout_seconds=2.0)
    res = executor.execute_select("SELECT transaction_id, total_amount_inr FROM transactions;")
    assert res.row_count == 5
    assert res.truncated is True

    # Timeout check using a deliberately heavy Cartesian cross-join
    slow_executor = ReadOnlySQLExecutor(sample_sqlite_db, max_rows=100, timeout_seconds=0.05)
    with pytest.raises(GenAIError, match="runtime limit"):
        slow_executor.execute_select(
            "SELECT COUNT(*) FROM transactions t1 CROSS JOIN transactions t2 CROSS JOIN transactions t3;"
        )


def test_ai_analyst_works_without_api_key_and_grounds_on_verified_data(
    sample_sqlite_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert resolve_gemini_api_key() is None

    analyst_no_key = AIDataAnalyst()
    assert analyst_no_key.is_configured is False

    from src.database.db_manager import DatabaseManager

    db = DatabaseManager(sample_sqlite_db)
    df = db.fetch_dataframe("SELECT * FROM vw_transaction_analytics;")
    brief = analyst_no_key.build_verified_brief(db, df)
    assert brief.kpis["total_orders"] == len(df)
    assert brief.kpis["total_revenue_inr"] > 0

    with pytest.raises(GenAIError, match="GEMINI_API_KEY"):
        analyst_no_key.explain_verified_brief(brief)

    # With injected LLM client, verify prompt includes ONLY verified JSON and non-causation instruction
    fake_llm = _FakeLLMClient("Verified summary citing ₹ revenue.")
    analyst_with_llm = AIDataAnalyst(llm_client=fake_llm)
    out = analyst_with_llm.explain_verified_brief(brief)
    assert "Verified summary" in out
    assert str(brief.kpis["total_orders"]) in fake_llm.last_prompt
    assert "NEVER claim causation" in fake_llm.last_prompt


def test_ask_your_data_end_to_end_and_rejects_unsafe_llm_sql(sample_sqlite_db: Path) -> None:
    safe_sql = (
        "WITH cat_rev AS (SELECT category, ROUND(SUM(total_amount_inr), 2) AS revenue_inr "
        "FROM vw_transaction_analytics GROUP BY category) "
        "SELECT * FROM cat_rev ORDER BY revenue_inr DESC"
    )
    fake_llm = _FakeLLMClient(safe_sql)
    engine = AskYourDataEngine(db_path=sample_sqlite_db, llm_client=fake_llm, max_rows=50)
    result = engine.ask("What is total revenue by category?")

    assert not result.execution.dataframe.empty
    assert "category" in result.execution.dataframe.columns
    assert result.chart is not None

    # Unsafe LLM SQL must be blocked before execution
    unsafe_engine = AskYourDataEngine(
        db_path=sample_sqlite_db,
        llm_client=_FakeLLMClient("DELETE FROM transactions;"),
    )
    with pytest.raises(GenAIError, match="Forbidden|Only a single SELECT"):
        unsafe_engine.ask("Delete all transactions")
