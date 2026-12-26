"""GenAI services: verified AI Data Analyst and NL-to-SQL Ask Your Data engine."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import plotly.graph_objects as go

from src.database.db_manager import DatabaseManager
from src.exceptions import GenAIError
from src.genai.sql_guard import QueryExecutionResult, ReadOnlySQLExecutor
from src.statistics.descriptive import StatisticalAnalyzer
from src.statistics.hypothesis import HypothesisTester
from src.visualization.charts import build_auto_chart


_PLACEHOLDER_API_KEYS = frozenset({"", "your_gemini_api_key_here", "none", "null"})


class LLMClientProtocol(Protocol):
    """Minimal protocol for injectable LLM clients (Gemini or test doubles)."""

    def generate_text(self, prompt: str) -> str:
        """Generate text from a prompt."""


class BaseLLMClient(ABC):
    """Abstract base class for LLM text generation backends."""

    @abstractmethod
    def generate_text(self, prompt: str) -> str:
        """Generate text from a prompt."""


class GeminiLLMClient(BaseLLMClient):
    """Concrete LLM client wrapping the google-genai SDK."""

    def __init__(self, api_key: str, model_name: str | None = None) -> None:
        self.api_key = api_key
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def generate_text(self, prompt: str) -> str:
        try:
            from google import genai
        except ImportError as exc:
            raise GenAIError("google-genai package is not installed.") from exc

        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            text = getattr(response, "text", None)
            if not text:
                raise GenAIError("Gemini returned an empty response.")
            return str(text).strip()
        except GenAIError:
            raise
        except Exception as exc:
            raise GenAIError(f"Gemini API call failed: {exc}") from exc


def resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    """Read Gemini API key from environment without exposing placeholder strings."""
    raw = explicit_key if explicit_key is not None else os.getenv("GEMINI_API_KEY", "")
    cleaned = raw.strip()
    if cleaned.lower() in _PLACEHOLDER_API_KEYS:
        return None
    return cleaned


class BaseGenAIService(ABC):
    """Shared base class for GenAI-powered analytics components."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        llm_client: LLMClientProtocol | None = None,
    ) -> None:
        self._api_key = resolve_gemini_api_key(api_key)
        self._model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._llm_client = llm_client

    @property
    def is_configured(self) -> bool:
        return self._llm_client is not None or self._api_key is not None

    def _get_client(self, missing_key_message: str) -> LLMClientProtocol:
        if self._llm_client is not None:
            return self._llm_client
        if self._api_key is None:
            raise GenAIError(missing_key_message)
        return GeminiLLMClient(api_key=self._api_key, model_name=self._model_name)


@dataclass(frozen=True)
class VerifiedAnalyticsBrief:
    """Python/SQL-verified facts sent to the AI Data Analyst."""

    kpis: dict[str, Any]
    top_regions: list[dict[str, Any]]
    top_categories: list[dict[str, Any]]
    monthly_trend: list[dict[str, Any]]
    campaign_roi: list[dict[str, Any]]
    descriptive_stats: dict[str, Any]
    hypothesis_tests: list[dict[str, Any]]
    top_products: list[dict[str, Any]] = field(default_factory=list)
    latest_month_comparison: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kpis": self.kpis,
            "latest_month_comparison": self.latest_month_comparison,
            "top_regions": self.top_regions,
            "top_products": self.top_products,
            "top_categories": self.top_categories,
            "monthly_trend": self.monthly_trend,
            "campaign_roi": self.campaign_roi,
            "descriptive_stats": self.descriptive_stats,
            "hypothesis_tests": self.hypothesis_tests,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


@dataclass(frozen=True)
class AskYourDataResult:
    """End-to-end result of Ask Your Data: NL -> SQL -> SQLite -> Table + Chart."""

    question: str
    generated_sql: str
    execution: QueryExecutionResult
    chart: go.Figure | None
    explanation: str


class AIDataAnalyst(BaseGenAIService):
    """Explains ONLY verified Python/SQL metrics; never fabricates numbers or causes."""

    def build_verified_brief(
        self,
        db_manager: DatabaseManager,
        analytics_df: pd.DataFrame,
        alpha: float = 0.05,
    ) -> VerifiedAnalyticsBrief:
        """Compute every metric in Python and SQLite before any LLM call."""
        if analytics_df.empty:
            raise GenAIError("Cannot build verified brief from an empty dataset.")

        amount_col = next(
            (c for c in ("total_amount_inr", "net_amount_inr", "amount", "revenue") if c in analytics_df.columns),
            None,
        )
        if amount_col is None:
            numeric_candidates = [
                c
                for c in analytics_df.columns
                if pd.api.types.is_numeric_dtype(analytics_df[c]) and not pd.api.types.is_bool_dtype(analytics_df[c])
            ]
            amount_col = numeric_candidates[0] if numeric_candidates else None

        total_revenue = (
            float(pd.to_numeric(analytics_df[amount_col], errors="coerce").sum())
            if amount_col
            else 0.0
        )
        total_orders = int(len(analytics_df))
        aov = total_revenue / total_orders if total_orders > 0 else 0.0
        total_profit = (
            float(pd.to_numeric(analytics_df["estimated_profit_inr"], errors="coerce").sum())
            if "estimated_profit_inr" in analytics_df.columns
            else None
        )

        kpis: dict[str, Any] = {
            "total_revenue_inr": round(total_revenue, 2),
            "total_orders": total_orders,
            "average_order_value_inr": round(aov, 2),
            "unique_customers": int(analytics_df["customer_id"].nunique()) if "customer_id" in analytics_df.columns else None,
            "estimated_profit_inr": round(total_profit, 2) if total_profit is not None else None,
        }

        top_regions: list[dict[str, Any]] = []
        top_categories: list[dict[str, Any]] = []
        monthly_trend: list[dict[str, Any]] = []
        campaign_roi: list[dict[str, Any]] = []
        top_products: list[dict[str, Any]] = []
        latest_month_comparison: dict[str, Any] = {}

        try:
            top_regions = db_manager.run_named_query("regional_revenue_summary").head(10).to_dict("records")
            top_categories = db_manager.run_named_query("category_profitability_analysis").head(10).to_dict("records")
            monthly_df = db_manager.run_named_query("monthly_revenue_growth_and_running_total")
            monthly_trend = monthly_df.to_dict("records")
            campaign_roi = db_manager.run_named_query("campaign_roi_and_attribution").to_dict("records")
            top_products_df = db_manager.run_named_query("top_products_per_category")
            if not top_products_df.empty:
                top_products = (
                    top_products_df.sort_values("product_revenue_inr", ascending=False)
                    .head(10)
                    .to_dict("records")
                )
            if not monthly_df.empty:
                last_row = monthly_df.iloc[-1].to_dict()
                latest_month_comparison = {
                    "latest_month": last_row.get("sales_month"),
                    "latest_month_revenue_inr": last_row.get("monthly_revenue_inr"),
                    "prev_month_revenue_inr": last_row.get("prev_month_revenue_inr"),
                    "mom_growth_pct": last_row.get("mom_growth_pct"),
                    "latest_month_orders": last_row.get("order_count"),
                }
        except Exception:
            # Custom uploaded single-table datasets fall back cleanly to DataFrame summaries
            pass

        analyzer = StatisticalAnalyzer()
        numeric_cols = [
            c
            for c in ("total_amount_inr", "quantity", "customer_age")
            if c in analytics_df.columns and analytics_df[c].dropna().shape[0] > 0
        ]
        if not numeric_cols:
            numeric_cols = [
                str(c)
                for c in analytics_df.columns
                if pd.api.types.is_numeric_dtype(analytics_df[c]) and not pd.api.types.is_bool_dtype(analytics_df[c])
            ][:5]

        desc_stats = (
            {k: v.to_dict() for k, v in analyzer.describe_dataframe(analytics_df, columns=numeric_cols).items()}
            if numeric_cols
            else {}
        )

        hypothesis_results: list[dict[str, Any]] = []
        tester = HypothesisTester(alpha=alpha)
        for runner in (
            tester.test_campaign_spending,
            tester.test_gender_vs_category,
            tester.test_city_spending,
            tester.test_age_vs_spending,
        ):
            try:
                res = runner(analytics_df, alpha=alpha)
                hypothesis_results.append(
                    {
                        "test_key": res.test_key,
                        "test": res.test_name,
                        "alpha": res.alpha,
                        "statistic": round(res.statistic, 4),
                        "p_value": round(res.p_value, 6),
                        "effect_size": round(res.effect_size, 4),
                        "effect_size_name": res.effect_size_name,
                        "decision": res.decision,
                        "business_interpretation": res.business_interpretation,
                    }
                )
            except Exception:
                continue

        return VerifiedAnalyticsBrief(
            kpis=kpis,
            top_regions=top_regions,
            top_categories=top_categories,
            monthly_trend=monthly_trend,
            campaign_roi=campaign_roi,
            descriptive_stats=desc_stats,
            hypothesis_tests=hypothesis_results,
            top_products=top_products,
            latest_month_comparison=latest_month_comparison,
        )

    def explain_verified_brief(
        self,
        brief: VerifiedAnalyticsBrief,
        focus_question: str | None = None,
    ) -> str:
        """Ask the LLM to narrate ONLY the verified JSON numbers without inventing figures or causes."""
        client = self._get_client(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your environment to enable AI explanations."
        )
        question_line = (
            f"User focus question: {focus_question.strip()}\n"
            if focus_question and focus_question.strip()
            else ""
        )
        prompt = (
            "You are InsightX's senior analytics narrator.\n"
            "STRICT RULES:\n"
            "1. Use ONLY the verified numbers present in the JSON data below.\n"
            "2. NEVER invent, extrapolate, or estimate any new totals, percentages, or counts.\n"
            "3. NEVER claim causation from observational metrics or hypothesis tests; describe associations only.\n"
            "4. Format Indian Rupee values clearly with ₹.\n\n"
            f"{question_line}"
            f"VERIFIED_DATA_JSON:\n{brief.to_json()}"
        )
        return client.generate_text(prompt)


AIAnalyst = AIDataAnalyst


class AskYourDataEngine(BaseGenAIService):
    """Translates natural language questions into validated read-only SQLite SELECT queries."""

    def __init__(
        self,
        db_path: str | Path,
        api_key: str | None = None,
        model_name: str | None = None,
        llm_client: LLMClientProtocol | None = None,
        max_rows: int = 200,
        timeout_seconds: float = 2.0,
    ) -> None:
        super().__init__(api_key=api_key, model_name=model_name, llm_client=llm_client)
        self.db_path = Path(db_path)
        self.executor = ReadOnlySQLExecutor(
            db_path=self.db_path,
            max_rows=max_rows,
            timeout_seconds=timeout_seconds,
        )

    def get_schema_context(self) -> str:
        """Inspect live SQLite tables and views dynamically via read-only connection."""
        conn = self.executor.open_readonly_connection()
        try:
            rows = conn.execute(
                "SELECT type, name, sql FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        finally:
            conn.close()

        parts = [f"-- {row['type'].upper()}: {row['name']}\n{row['sql']};" for row in rows if row["sql"]]
        return "\n\n".join(parts)

    def generate_sql(self, question: str) -> str:
        """Use the LLM to produce a single SQLite SELECT query for the user's question."""
        if not question or not question.strip():
            raise GenAIError("Please enter a non-empty analytical question.")

        client = self._get_client(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY to translate natural language questions into SQL."
        )
        schema_ddl = self.get_schema_context()
        prompt = (
            "You are a senior SQLite analytics engineer.\n"
            "Write ONE valid SQLite SELECT query (WITH CTEs allowed) that answers the user's question.\n"
            "RULES:\n"
            "- Output ONLY raw SQL (no prose, no explanations).\n"
            "- Use ONLY a single SELECT statement (no DROP, DELETE, UPDATE, INSERT, ALTER, PRAGMA, or multiple statements).\n"
            "- Use only the exact table, view, and column names shown in the schema below.\n"
            "- Prefer vw_transaction_analytics when joining transaction dimensions if available.\n\n"
            f"SQLITE_SCHEMA:\n{schema_ddl}\n\n"
            f"QUESTION: {question.strip()}"
        )
        return client.generate_text(prompt)

    def run_sql_and_chart(
        self,
        raw_sql: str,
        question: str,
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
    ) -> AskYourDataResult:
        """Validate and execute SQL in read-only mode, then build an Indigo chart."""
        exec_res = self.executor.execute_select(
            raw_sql=raw_sql,
            max_rows=max_rows,
            timeout_seconds=timeout_seconds,
        )
        chart = build_auto_chart(exec_res.dataframe, business_question=question)
        explanation = self._explain_query_result(question, exec_res)
        return AskYourDataResult(
            question=question,
            generated_sql=exec_res.sql,
            execution=exec_res,
            chart=chart,
            explanation=explanation,
        )

    def ask(
        self,
        question: str,
        max_rows: int | None = None,
        timeout_seconds: float | None = None,
    ) -> AskYourDataResult:
        """Full Ask Your Data pipeline: question -> LLM SQL -> validation -> SQLite -> table & chart."""
        raw_sql = self.generate_sql(question)
        return self.run_sql_and_chart(
            raw_sql=raw_sql,
            question=question,
            max_rows=max_rows,
            timeout_seconds=timeout_seconds,
        )

    def _explain_query_result(self, question: str, exec_res: QueryExecutionResult) -> str:
        if exec_res.dataframe.empty:
            return "The query executed safely and returned 0 matching rows."

        if not self.is_configured:
            return (
                f"Returned {exec_res.row_count} row(s) in {exec_res.elapsed_ms:.1f} ms"
                f"{' (display capped at row limit)' if exec_res.truncated else ''}."
            )

        preview_json = exec_res.dataframe.head(25).to_json(orient="records", date_format="iso")
        prompt = (
            "Summarize the SQL query result below in 2–4 concise sentences.\n"
            "STRICT RULES: Cite ONLY numbers present in QUERY_RESULT_JSON. Do not invent figures or claim causation.\n\n"
            f"QUESTION: {question}\n"
            f"SQL_EXECUTED: {exec_res.sql}\n"
            f"ROW_COUNT: {exec_res.row_count} (truncated={exec_res.truncated})\n"
            f"QUERY_RESULT_JSON:\n{preview_json}"
        )
        try:
            client = self._get_client("GEMINI_API_KEY is not configured.")
            return client.generate_text(prompt)
        except GenAIError:
            return f"Returned {exec_res.row_count} row(s) in {exec_res.elapsed_ms:.1f} ms."
