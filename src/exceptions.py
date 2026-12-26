"""Custom exception hierarchy for InsightX."""

from __future__ import annotations


class InsightXError(Exception):
    """Base exception for all InsightX application errors."""


class DataLoadError(InsightXError):
    """Raised when a dataset file or directory cannot be loaded or parsed."""


class SchemaValidationError(InsightXError):
    """Raised when a table fails critical structural/schema checks."""


class DataValidationError(InsightXError):
    """Raised when strict validation fails on data quality rules."""


class DataProcessingError(InsightXError):
    """Raised when cleaning or transformation fails unexpectedly."""


class DatabaseError(InsightXError):
    """Raised when a SQLite schema, connection, or query operation fails."""


class StatisticsError(InsightXError):
    """Raised when statistical analysis or hypothesis testing inputs are invalid."""


class VisualizationError(InsightXError):
    """Raised when chart construction receives invalid columns or empty data."""


class GenAIError(InsightXError):
    """Raised when SQL safety validation, read-only execution, or LLM generation fails."""
