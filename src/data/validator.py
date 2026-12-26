"""Schema-driven and statistical data quality validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from src.data._utils import (
    category_fingerprint,
    clean_whitespace,
    compute_outlier_bounds,
    is_placeholder_mask,
    parse_bool_series,
    parse_date_series,
    parse_numeric_series,
)
from src.data.schemas import DEFAULT_DATASET_SCHEMAS, ColumnRule, TableSchema, infer_table_schema
from src.exceptions import DataValidationError, SchemaValidationError


IssueSeverity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class ValidationIssue:
    """Single data quality issue detected during validation."""

    table_name: str
    column_name: str | None
    issue_type: str
    severity: IssueSeverity
    count: int
    message: str
    sample_values: list[Any] = field(default_factory=list)


@dataclass
class TableValidationResult:
    """Validation outcome for a single table."""

    table_name: str
    row_count: int
    column_count: int
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)

    @property
    def is_valid(self) -> bool:
        return len(self.issues) == 0

    @property
    def issue_types(self) -> set[str]:
        return {issue.issue_type for issue in self.issues}


@dataclass
class ValidationReport:
    """Aggregated validation outcome across one or more tables."""

    tables: dict[str, TableValidationResult]
    cross_table_issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def total_issues(self) -> int:
        return sum(len(res.issues) for res in self.tables.values()) + len(self.cross_table_issues)

    @property
    def has_errors(self) -> bool:
        return any(res.has_errors for res in self.tables.values()) or any(
            issue.severity == "error" for issue in self.cross_table_issues
        )

    @property
    def is_valid(self) -> bool:
        return self.total_issues == 0

    def all_issues(self) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for res in self.tables.values():
            issues.extend(res.issues)
        issues.extend(self.cross_table_issues)
        return issues

    def summary(self) -> dict[str, Any]:
        by_type: dict[str, int] = {}
        for issue in self.all_issues():
            by_type[issue.issue_type] = by_type.get(issue.issue_type, 0) + 1
        return {
            "tables_checked": len(self.tables),
            "is_valid": self.is_valid,
            "has_errors": self.has_errors,
            "total_issues": self.total_issues,
            "issues_by_type": by_type,
        }


class DataValidator:
    """Detects structural, type, missing, duplicate, domain, outlier, and category issues."""

    def __init__(
        self,
        outlier_method: Literal["iqr", "mad"] = "iqr",
        iqr_multiplier: float = 1.5,
        mad_threshold: float = 3.5,
    ) -> None:
        self.outlier_method = outlier_method
        self.iqr_multiplier = iqr_multiplier
        self.mad_threshold = mad_threshold

    def validate_table(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema | None = None,
        strict: bool = False,
    ) -> TableValidationResult:
        """Validate a single DataFrame against a schema (or inferred rules)."""
        if not isinstance(df, pd.DataFrame):
            raise SchemaValidationError(f"Expected pandas DataFrame for '{table_name}', got {type(df).__name__}.")

        active_schema = schema or DEFAULT_DATASET_SCHEMAS.get(table_name) or infer_table_schema(df, table_name)
        result = TableValidationResult(
            table_name=table_name,
            row_count=len(df),
            column_count=len(df.columns),
        )

        if len(df.columns) == 0:
            issue = ValidationIssue(
                table_name=table_name,
                column_name=None,
                issue_type="empty_schema",
                severity="error",
                count=1,
                message=f"Table '{table_name}' has zero columns.",
            )
            result.issues.append(issue)
            if strict:
                raise SchemaValidationError(issue.message)
            return result

        if df.empty:
            result.issues.append(
                ValidationIssue(
                    table_name=table_name,
                    column_name=None,
                    issue_type="empty_table",
                    severity="warning",
                    count=0,
                    message=f"Table '{table_name}' has 0 rows.",
                )
            )

        # 1. Check missing required columns
        trimmed_col_map = {str(col).strip(): col for col in df.columns}
        missing_required = [
            col_name
            for col_name, rule in active_schema.columns.items()
            if rule.required and col_name not in trimmed_col_map
        ]
        if missing_required:
            issue = ValidationIssue(
                table_name=table_name,
                column_name=", ".join(missing_required),
                issue_type="missing_required_column",
                severity="error",
                count=len(missing_required),
                message=f"Missing required column(s) in '{table_name}': {', '.join(missing_required)}.",
                sample_values=missing_required,
            )
            result.issues.append(issue)
            if strict:
                raise SchemaValidationError(issue.message)

        # 2. Exact row duplicates
        exact_dup_count = int(df.duplicated(keep="first").sum())
        if exact_dup_count > 0:
            result.issues.append(
                ValidationIssue(
                    table_name=table_name,
                    column_name=None,
                    issue_type="exact_duplicates",
                    severity="warning",
                    count=exact_dup_count,
                    message=f"Found {exact_dup_count} exact duplicate row(s) in '{table_name}'.",
                )
            )

        # 3. Primary key duplicates
        pk = active_schema.primary_key
        if pk and pk in trimmed_col_map:
            pk_series = df[trimmed_col_map[pk]]
            non_missing = pk_series[~is_placeholder_mask(pk_series)].astype(str).str.strip()
            pk_dup_mask = non_missing.duplicated(keep="first")
            pk_dup_count = int(pk_dup_mask.sum())
            if pk_dup_count > 0:
                samples = non_missing[pk_dup_mask].head(5).tolist()
                result.issues.append(
                    ValidationIssue(
                        table_name=table_name,
                        column_name=pk,
                        issue_type="primary_key_duplicates",
                        severity="error",
                        count=pk_dup_count,
                        message=f"Found {pk_dup_count} duplicate primary key value(s) in '{table_name}.{pk}'.",
                        sample_values=samples,
                    )
                )

        # 4. Per-column checks
        parsed_cache: dict[str, pd.Series] = {}
        for col_name, rule in active_schema.columns.items():
            if col_name not in trimmed_col_map:
                continue
            actual_col = trimmed_col_map[col_name]
            series = df[actual_col]
            col_issues, parsed_series = self._validate_column(table_name, col_name, series, rule)
            result.issues.extend(col_issues)
            if parsed_series is not None:
                parsed_cache[col_name] = parsed_series

        # 5. Conditional percentage discount rule (table-level generic check)
        if "discount_type" in trimmed_col_map and "discount_value" in parsed_cache:
            dtype_series = df[trimmed_col_map["discount_type"]]
            dval_series = parsed_cache["discount_value"]
            is_pct = dtype_series.fillna("").astype(str).str.strip().str.lower().isin(
                {"percentage", "percent", "pct", "%"}
            )
            bad_pct = is_pct & dval_series.notna() & ((dval_series < 0) | (dval_series > 100))
            bad_count = int(bad_pct.sum())
            if bad_count > 0:
                result.issues.append(
                    ValidationIssue(
                        table_name=table_name,
                        column_name="discount_value",
                        issue_type="invalid_value",
                        severity="error",
                        count=bad_count,
                        message=(
                            f"Found {bad_count} percentage discount row(s) outside [0, 100] in '{table_name}'."
                        ),
                        sample_values=dval_series[bad_pct].head(5).tolist(),
                    )
                )

        # 6. Date order rules (e.g., end_date >= start_date)
        for date_rule in active_schema.date_order_rules:
            if date_rule.start_col in parsed_cache and date_rule.end_col in parsed_cache:
                start_dt = parsed_cache[date_rule.start_col]
                end_dt = parsed_cache[date_rule.end_col]
                invalid_order = start_dt.notna() & end_dt.notna() & (end_dt < start_dt)
                bad_count = int(invalid_order.sum())
                if bad_count > 0:
                    result.issues.append(
                        ValidationIssue(
                            table_name=table_name,
                            column_name=f"{date_rule.start_col}->{date_rule.end_col}",
                            issue_type="invalid_date_order",
                            severity="error",
                            count=bad_count,
                            message=(
                                f"Found {bad_count} row(s) where '{date_rule.end_col}' precedes "
                                f"'{date_rule.start_col}' in '{table_name}'."
                            ),
                        )
                    )

        if strict and result.has_errors:
            messages = "; ".join(i.message for i in result.issues if i.severity == "error")
            raise DataValidationError(f"Validation failed for '{table_name}': {messages}")

        return result

    def validate_dataset(
        self,
        tables: dict[str, pd.DataFrame],
        schemas: dict[str, TableSchema] | None = None,
        strict: bool = False,
    ) -> ValidationReport:
        """Validate a dictionary of tables including cross-table foreign key checks."""
        if not tables:
            raise SchemaValidationError("Cannot validate an empty dataset dictionary.")

        schema_map = schemas or DEFAULT_DATASET_SCHEMAS
        table_results: dict[str, TableValidationResult] = {}

        for table_name, df in tables.items():
            table_schema = schema_map.get(table_name)
            table_results[table_name] = self.validate_table(
                df=df,
                table_name=table_name,
                schema=table_schema,
                strict=False,
            )

        cross_issues: list[ValidationIssue] = []
        for table_name, df in tables.items():
            active_schema = schema_map.get(table_name)
            if not active_schema:
                continue
            for fk in active_schema.foreign_keys:
                if fk.column not in df.columns or fk.ref_table not in tables:
                    continue
                ref_df = tables[fk.ref_table]
                if fk.ref_column not in ref_df.columns:
                    continue

                ref_keys = set(
                    ref_df[fk.ref_column][~is_placeholder_mask(ref_df[fk.ref_column])]
                    .astype(str)
                    .str.strip()
                )
                fk_series = df[fk.column]
                non_missing = ~is_placeholder_mask(fk_series)
                fk_clean = fk_series.astype(str).str.strip()
                orphan_mask = non_missing & (~fk_clean.isin(ref_keys))
                orphan_count = int(orphan_mask.sum())

                if orphan_count > 0:
                    cross_issues.append(
                        ValidationIssue(
                            table_name=table_name,
                            column_name=fk.column,
                            issue_type="orphan_foreign_key",
                            severity="error" if not fk.allow_null else "warning",
                            count=orphan_count,
                            message=(
                                f"Found {orphan_count} orphan foreign key(s) in "
                                f"'{table_name}.{fk.column}' missing from '{fk.ref_table}.{fk.ref_column}'."
                            ),
                            sample_values=fk_clean[orphan_mask].head(5).tolist(),
                        )
                    )

        report = ValidationReport(tables=table_results, cross_table_issues=cross_issues)
        if strict and report.has_errors:
            error_msgs = "; ".join(i.message for i in report.all_issues() if i.severity == "error")
            raise DataValidationError(f"Dataset validation failed: {error_msgs}")
        return report

    def _validate_column(
        self,
        table_name: str,
        col_name: str,
        series: pd.Series,
        rule: ColumnRule,
    ) -> tuple[list[ValidationIssue], pd.Series | None]:
        issues: list[ValidationIssue] = []
        placeholder_mask = is_placeholder_mask(series)
        missing_count = int(placeholder_mask.sum())

        if missing_count > 0:
            severity: IssueSeverity = "error" if not rule.nullable else "warning"
            issues.append(
                ValidationIssue(
                    table_name=table_name,
                    column_name=col_name,
                    issue_type="missing_values",
                    severity=severity,
                    count=missing_count,
                    message=f"Found {missing_count} missing/placeholder value(s) in '{table_name}.{col_name}'.",
                )
            )

        parsed_series: pd.Series | None = None

        if rule.dtype in ("int", "float"):
            numeric, formatted_mask, unparseable_mask = parse_numeric_series(series)
            parsed_series = numeric

            formatted_count = int(formatted_mask.sum())
            unparseable_count = int(unparseable_mask.sum())
            wrong_type_count = formatted_count + unparseable_count

            if wrong_type_count > 0:
                samples = series[formatted_mask | unparseable_mask].astype(str).head(5).tolist()
                issues.append(
                    ValidationIssue(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="wrong_data_type",
                        severity="error" if unparseable_count > 0 else "warning",
                        count=wrong_type_count,
                        message=(
                            f"Found {wrong_type_count} non-numeric or string-formatted value(s) in "
                            f"numeric column '{table_name}.{col_name}' "
                            f"({formatted_count} formatted, {unparseable_count} unparseable)."
                        ),
                        sample_values=samples,
                    )
                )

            if rule.dtype == "int":
                non_int_mask = numeric.notna() & (numeric % 1 != 0)
                non_int_count = int(non_int_mask.sum())
                if non_int_count > 0:
                    issues.append(
                        ValidationIssue(
                            table_name=table_name,
                            column_name=col_name,
                            issue_type="wrong_data_type",
                            severity="warning",
                            count=non_int_count,
                            message=(
                                f"Found {non_int_count} fractional value(s) in integer column "
                                f"'{table_name}.{col_name}'."
                            ),
                            sample_values=numeric[non_int_mask].head(5).tolist(),
                        )
                    )

            # Domain range / sign checks
            invalid_mask = pd.Series(False, index=series.index)
            if not rule.allow_negative:
                invalid_mask = invalid_mask | (numeric.notna() & (numeric < 0))
            if rule.min_value is not None:
                invalid_mask = invalid_mask | (numeric.notna() & (numeric < rule.min_value))
            if rule.max_value is not None:
                invalid_mask = invalid_mask | (numeric.notna() & (numeric > rule.max_value))

            invalid_count = int(invalid_mask.sum())
            if invalid_count > 0:
                issues.append(
                    ValidationIssue(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="invalid_value",
                        severity="error",
                        count=invalid_count,
                        message=(
                            f"Found {invalid_count} out-of-range/invalid value(s) in "
                            f"'{table_name}.{col_name}'."
                        ),
                        sample_values=numeric[invalid_mask].head(5).tolist(),
                    )
                )

            # Statistical outlier check on valid domain values
            if rule.detect_outliers:
                valid_for_outliers = numeric[numeric.notna() & (~invalid_mask)]
                bounds = compute_outlier_bounds(
                    valid_for_outliers,
                    method=self.outlier_method,
                    iqr_multiplier=self.iqr_multiplier,
                    mad_threshold=self.mad_threshold,
                )
                if bounds is not None:
                    lower, upper = bounds
                    outlier_mask = (
                        numeric.notna()
                        & (~invalid_mask)
                        & ((numeric < lower) | (numeric > upper))
                    )
                    outlier_count = int(outlier_mask.sum())
                    if outlier_count > 0:
                        issues.append(
                            ValidationIssue(
                                table_name=table_name,
                                column_name=col_name,
                                issue_type="outliers",
                                severity="warning",
                                count=outlier_count,
                                message=(
                                    f"Detected {outlier_count} statistical outlier(s) in "
                                    f"'{table_name}.{col_name}' outside [{lower:.2f}, {upper:.2f}]."
                                ),
                                sample_values=numeric[outlier_mask].head(5).tolist(),
                            )
                        )

        elif rule.dtype == "date":
            parsed_dates, unparseable_mask = parse_date_series(series)
            parsed_series = parsed_dates
            bad_date_count = int(unparseable_mask.sum())
            if bad_date_count > 0:
                issues.append(
                    ValidationIssue(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="wrong_data_type",
                        severity="error",
                        count=bad_date_count,
                        message=(
                            f"Found {bad_date_count} unparseable date value(s) in "
                            f"'{table_name}.{col_name}'."
                        ),
                        sample_values=series[unparseable_mask].astype(str).head(5).tolist(),
                    )
                )

        elif rule.dtype == "bool":
            parsed_bool, unparseable_mask = parse_bool_series(series)
            parsed_series = parsed_bool
            bad_bool_count = int(unparseable_mask.sum())
            if bad_bool_count > 0:
                issues.append(
                    ValidationIssue(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="wrong_data_type",
                        severity="error",
                        count=bad_bool_count,
                        message=(
                            f"Found {bad_bool_count} invalid boolean value(s) in "
                            f"'{table_name}.{col_name}'."
                        ),
                        sample_values=series[unparseable_mask].astype(str).head(5).tolist(),
                    )
                )

        elif rule.dtype == "category":
            non_missing = series[~placeholder_mask].astype(str)
            groups: dict[str, set[str]] = {}
            whitespace_issues = 0
            for val in non_missing.unique():
                if val != clean_whitespace(val):
                    whitespace_issues += 1
                fp = category_fingerprint(val)
                groups.setdefault(fp, set()).add(val)

            inconsistent_groups = {fp: vals for fp, vals in groups.items() if len(vals) > 1}
            if inconsistent_groups or whitespace_issues > 0:
                conflicting_variants = [v for vals in inconsistent_groups.values() for v in sorted(vals)]
                if not conflicting_variants:
                    conflicting_variants = [
                        v for v in non_missing.unique() if v != clean_whitespace(v)
                    ]
                affected_mask = non_missing.isin(set(conflicting_variants))
                affected_count = int(affected_mask.sum())
                issues.append(
                    ValidationIssue(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="inconsistent_category_names",
                        severity="warning",
                        count=affected_count,
                        message=(
                            f"Found {len(inconsistent_groups)} inconsistent category variant group(s) "
                            f"(affecting {affected_count} row(s)) in '{table_name}.{col_name}'."
                        ),
                        sample_values=conflicting_variants[:6],
                    )
                )

        return issues, parsed_series
