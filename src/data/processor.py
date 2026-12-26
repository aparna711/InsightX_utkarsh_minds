"""Data cleaning and transformation pipeline with full CleaningLog traceability."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.data._utils import (
    category_fingerprint,
    choose_canonical_label,
    clean_whitespace,
    compute_outlier_bounds,
    is_placeholder_mask,
    parse_bool_series,
    parse_date_series,
    parse_numeric_series,
)
from src.data.cleaning_log import CleaningLog
from src.data.schemas import (
    DEFAULT_DATASET_SCHEMAS,
    ColumnRule,
    TableSchema,
    infer_table_schema,
)
from src.exceptions import DataProcessingError, SchemaValidationError


class DataProcessor:
    """Cleans and standardizes raw tables while logging every decision."""

    def __init__(
        self,
        outlier_method: Literal["iqr", "mad"] = "iqr",
        iqr_multiplier: float = 1.5,
        mad_threshold: float = 3.5,
        add_outlier_flags: bool = True,
    ) -> None:
        self.outlier_method = outlier_method
        self.iqr_multiplier = iqr_multiplier
        self.mad_threshold = mad_threshold
        self.add_outlier_flags = add_outlier_flags
        self.cleaning_log = CleaningLog()

    def reset_log(self) -> None:
        """Clear the internal cleaning log before a fresh pipeline run."""
        self.cleaning_log = CleaningLog()

    def process_table(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema | None = None,
        cleaning_log: CleaningLog | None = None,
    ) -> pd.DataFrame:
        """Clean and transform a single DataFrame, recording every decision."""
        if not isinstance(df, pd.DataFrame):
            raise DataProcessingError(
                f"Expected pandas DataFrame for '{table_name}', got {type(df).__name__}."
            )
        if len(df.columns) == 0:
            raise SchemaValidationError(f"Table '{table_name}' has zero columns.")

        log = cleaning_log if cleaning_log is not None else self.cleaning_log
        active_schema = schema or DEFAULT_DATASET_SCHEMAS.get(table_name) or infer_table_schema(df, table_name)

        work = df.copy()

        # 1. Trim column headers
        renamed_cols = {col: str(col).strip() for col in work.columns if str(col) != str(col).strip()}
        if renamed_cols:
            work = work.rename(columns={col: str(col).strip() for col in work.columns})
            log.record(
                table_name=table_name,
                column_name=None,
                issue_type="whitespace_in_column_names",
                action_taken="trimmed_column_names",
                rows_affected=len(work),
                reason="Removed leading/trailing whitespace from column headers.",
                details={"renamed": renamed_cols},
            )

        # Verify required columns exist
        missing_required = [
            col_name
            for col_name, rule in active_schema.columns.items()
            if rule.required and col_name not in work.columns
        ]
        if missing_required:
            raise SchemaValidationError(
                f"Missing required column(s) in '{table_name}': {', '.join(missing_required)}"
            )

        try:
            # 2. Normalize placeholder strings to NaN/NA
            work = self._normalize_placeholders(work, table_name, log)

            # 3. Drop exact row duplicates
            exact_dups = int(work.duplicated(keep="first").sum())
            if exact_dups > 0:
                work = work.drop_duplicates(keep="first").reset_index(drop=True)
                log.record(
                    table_name=table_name,
                    column_name=None,
                    issue_type="exact_duplicates",
                    action_taken="dropped_exact_duplicate_rows",
                    rows_affected=exact_dups,
                    reason="Removed identical duplicate rows while keeping the first occurrence.",
                )

            # 4. Coerce column data types and clean whitespace
            work = self._coerce_column_types(work, table_name, active_schema, log)

            # 5. Deduplicate primary key (keeping most complete row)
            if active_schema.primary_key and active_schema.primary_key in work.columns:
                work = self._deduplicate_primary_key(work, table_name, active_schema, log)

            # 6. Dynamically normalize inconsistent category names (no hard-coded maps)
            work = self._normalize_categories(work, table_name, active_schema, log)

            # 7. Handle domain/range invalid values & date order violations
            work = self._handle_invalid_values(work, table_name, active_schema, log)

            # 8. Handle missing values per column strategy
            work = self._handle_missing_values(work, table_name, active_schema, log)

            # 9. Detect and handle statistical outliers dynamically
            work = self._handle_outliers(work, table_name, active_schema, log)

            # 10. Final integer casting & dynamic derived columns
            work = self._finalize_types_and_derived(work, table_name, active_schema, log)

        except (SchemaValidationError, DataProcessingError):
            raise
        except Exception as exc:
            raise DataProcessingError(f"Failed while processing table '{table_name}': {exc}") from exc

        return work.reset_index(drop=True)

    def process_dataset(
        self,
        tables: dict[str, pd.DataFrame],
        schemas: dict[str, TableSchema] | None = None,
        drop_orphan_fks: bool = False,
    ) -> tuple[dict[str, pd.DataFrame], CleaningLog]:
        """Process a multi-table dataset and resolve cross-table foreign key references."""
        if not tables:
            raise DataProcessingError("Cannot process an empty dataset dictionary.")

        self.reset_log()
        schema_map = schemas or DEFAULT_DATASET_SCHEMAS
        cleaned_tables: dict[str, pd.DataFrame] = {}

        for table_name, df in tables.items():
            cleaned_tables[table_name] = self.process_table(
                df=df,
                table_name=table_name,
                schema=schema_map.get(table_name),
                cleaning_log=self.cleaning_log,
            )

        # Cross-table foreign key reconciliation
        for table_name, df in list(cleaned_tables.items()):
            active_schema = schema_map.get(table_name)
            if not active_schema or not active_schema.foreign_keys:
                continue

            work = df.copy()
            for fk in active_schema.foreign_keys:
                if fk.column not in work.columns or fk.ref_table not in cleaned_tables:
                    continue
                ref_df = cleaned_tables[fk.ref_table]
                if fk.ref_column not in ref_df.columns:
                    continue

                valid_keys = set(ref_df[fk.ref_column].dropna().astype(str).str.strip())
                non_null_mask = work[fk.column].notna()
                orphan_mask = non_null_mask & (~work[fk.column].astype(str).str.strip().isin(valid_keys))
                orphan_count = int(orphan_mask.sum())

                flag_col = f"is_valid_{fk.column}"
                work[flag_col] = ~orphan_mask

                if orphan_count > 0:
                    if fk.allow_null:
                        work.loc[orphan_mask, fk.column] = pd.NA
                        work.loc[orphan_mask, flag_col] = True
                        self.cleaning_log.record(
                            table_name=table_name,
                            column_name=fk.column,
                            issue_type="orphan_foreign_key",
                            action_taken="nullified_optional_orphan_fk",
                            rows_affected=orphan_count,
                            reason=(
                                f"Nullified {orphan_count} unknown optional '{fk.column}' reference(s) "
                                f"not present in '{fk.ref_table}.{fk.ref_column}'."
                            ),
                        )
                    elif drop_orphan_fks:
                        work = work.loc[~orphan_mask].reset_index(drop=True)
                        self.cleaning_log.record(
                            table_name=table_name,
                            column_name=fk.column,
                            issue_type="orphan_foreign_key",
                            action_taken="dropped_orphan_fk_rows",
                            rows_affected=orphan_count,
                            reason=(
                                f"Dropped {orphan_count} row(s) referencing missing "
                                f"'{fk.ref_table}.{fk.ref_column}'."
                            ),
                        )
                    else:
                        self.cleaning_log.record(
                            table_name=table_name,
                            column_name=fk.column,
                            issue_type="orphan_foreign_key",
                            action_taken="flagged_orphan_fk",
                            rows_affected=orphan_count,
                            reason=(
                                f"Flagged {orphan_count} row(s) in '{flag_col}' whose '{fk.column}' "
                                f"does not exist in '{fk.ref_table}.{fk.ref_column}'."
                            ),
                        )

            cleaned_tables[table_name] = work

        return cleaned_tables, self.cleaning_log

    def save_processed(
        self,
        tables: dict[str, pd.DataFrame],
        output_dir: str | Path,
        log_filename: str = "cleaning_log.json",
    ) -> dict[str, Path]:
        """Persist cleaned DataFrames as CSVs and export the cleaning log JSON."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        saved: dict[str, Path] = {}

        for table_name, df in tables.items():
            file_path = out_path / f"{table_name}.csv"
            df.to_csv(file_path, index=False)
            saved[table_name] = file_path

        log_path = out_path / log_filename
        self.cleaning_log.to_json(log_path)
        saved["cleaning_log"] = log_path
        return saved

    def _normalize_placeholders(
        self,
        df: pd.DataFrame,
        table_name: str,
        log: CleaningLog,
    ) -> pd.DataFrame:
        for col in df.columns:
            series = df[col]
            if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
                continue
            placeholder_mask = is_placeholder_mask(series) & series.notna()
            count = int(placeholder_mask.sum())
            if count > 0:
                df[col] = series.mask(placeholder_mask, pd.NA)
                log.record(
                    table_name=table_name,
                    column_name=str(col),
                    issue_type="placeholder_missing_values",
                    action_taken="converted_placeholders_to_null",
                    rows_affected=count,
                    reason="Standardized placeholder tokens (e.g. '', 'N/A', 'null', '--') to missing (NA).",
                )
        return df

    def _coerce_column_types(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema,
        log: CleaningLog,
    ) -> pd.DataFrame:
        for col_name, rule in schema.columns.items():
            if col_name not in df.columns:
                continue

            series = df[col_name]

            if rule.dtype in ("int", "float"):
                numeric, formatted_mask, unparseable_mask = parse_numeric_series(series)
                formatted_count = int(formatted_mask.sum())
                unparseable_count = int(unparseable_mask.sum())

                if formatted_count > 0:
                    log.record(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="wrong_data_type",
                        action_taken="stripped_currency_and_commas",
                        rows_affected=formatted_count,
                        reason="Removed currency symbols, commas, and whitespace before converting to numeric.",
                    )
                if unparseable_count > 0:
                    samples = series[unparseable_mask].astype(str).head(5).tolist()
                    log.record(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="wrong_data_type",
                        action_taken="nullified_unparseable_numeric",
                        rows_affected=unparseable_count,
                        reason="Replaced non-numeric text values with null so they can be safely imputed or dropped.",
                        details={"sample_values": samples},
                    )

                if rule.dtype == "int":
                    fractional_mask = numeric.notna() & (numeric % 1 != 0)
                    frac_count = int(fractional_mask.sum())
                    if frac_count > 0:
                        numeric = numeric.round(0)
                        log.record(
                            table_name=table_name,
                            column_name=col_name,
                            issue_type="wrong_data_type",
                            action_taken="rounded_fractional_integers",
                            rows_affected=frac_count,
                            reason="Rounded fractional values in an integer column before integer conversion.",
                        )

                df[col_name] = numeric

            elif rule.dtype == "date":
                parsed_dates, unparseable_mask = parse_date_series(series)
                bad_count = int(unparseable_mask.sum())
                if bad_count > 0:
                    samples = series[unparseable_mask].astype(str).head(5).tolist()
                    log.record(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="wrong_data_type",
                        action_taken="nullified_unparseable_dates",
                        rows_affected=bad_count,
                        reason="Replaced invalid date strings with NaT during datetime standardization.",
                        details={"sample_values": samples},
                    )
                df[col_name] = parsed_dates

            elif rule.dtype == "bool":
                parsed_bool, unparseable_mask = parse_bool_series(series)
                bad_count = int(unparseable_mask.sum())
                if bad_count > 0:
                    samples = series[unparseable_mask].astype(str).head(5).tolist()
                    log.record(
                        table_name=table_name,
                        column_name=col_name,
                        issue_type="wrong_data_type",
                        action_taken="nullified_unparseable_booleans",
                        rows_affected=bad_count,
                        reason="Replaced invalid boolean tokens with NA.",
                        details={"sample_values": samples},
                    )
                df[col_name] = parsed_bool

            else:
                # string or category
                non_null = series.notna()
                if non_null.any():
                    raw_str = series[non_null].astype(str)
                    cleaned_str = raw_str.map(clean_whitespace)
                    changed_ws = int((raw_str != cleaned_str).sum())
                    updated = series.astype("object")
                    updated.loc[non_null] = cleaned_str
                    df[col_name] = updated
                    if changed_ws > 0 and rule.dtype == "string":
                        log.record(
                            table_name=table_name,
                            column_name=col_name,
                            issue_type="whitespace_inconsistency",
                            action_taken="trimmed_string_whitespace",
                            rows_affected=changed_ws,
                            reason="Trimmed extra leading, trailing, and repeated internal spaces.",
                        )

        return df

    def _deduplicate_primary_key(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema,
        log: CleaningLog,
    ) -> pd.DataFrame:
        pk = schema.primary_key
        assert pk is not None

        missing_pk_mask = df[pk].isna()
        missing_pk_count = int(missing_pk_mask.sum())
        if missing_pk_count > 0:
            df = df.loc[~missing_pk_mask].copy()
            log.record(
                table_name=table_name,
                column_name=pk,
                issue_type="missing_primary_key",
                action_taken="dropped_rows_without_primary_key",
                rows_affected=missing_pk_count,
                reason=f"Dropped rows missing primary key '{pk}' because unique row identity is required.",
            )

        dup_mask = df.duplicated(subset=[pk], keep=False)
        if dup_mask.any():
            before_count = len(df)
            # Keep the most complete record (highest non-null column count), preserving first tie
            completeness = df.notna().sum(axis=1)
            df = df.assign(_completeness=completeness)
            df = df.sort_values(by="_completeness", ascending=False, kind="mergesort")
            df = df.drop_duplicates(subset=[pk], keep="first").drop(columns=["_completeness"])
            dropped = before_count - len(df)
            if dropped > 0:
                log.record(
                    table_name=table_name,
                    column_name=pk,
                    issue_type="primary_key_duplicates",
                    action_taken="kept_most_complete_primary_key_row",
                    rows_affected=dropped,
                    reason=f"Deduplicated '{pk}' by retaining the row with the fewest missing fields.",
                )
        return df

    def _normalize_categories(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema,
        log: CleaningLog,
    ) -> pd.DataFrame:
        for col_name, rule in schema.columns.items():
            if col_name not in df.columns or rule.dtype != "category":
                continue

            non_null_mask = df[col_name].notna()
            if not non_null_mask.any():
                continue

            values = df.loc[non_null_mask, col_name].astype(str)
            counts = values.value_counts().to_dict()

            # Group raw variants dynamically by fingerprint (no hard-coded dictionaries)
            fp_groups: dict[str, dict[str, int]] = {}
            for raw_val, cnt in counts.items():
                fp = category_fingerprint(raw_val)
                fp_groups.setdefault(fp, {})[raw_val] = int(cnt)

            mapping: dict[str, str] = {}
            for variants in fp_groups.values():
                canonical = choose_canonical_label(variants)
                for raw_val in variants:
                    if raw_val != canonical:
                        mapping[raw_val] = canonical

            if mapping:
                affected = int(values.isin(mapping.keys()).sum())
                df.loc[non_null_mask, col_name] = values.replace(mapping)
                log.record(
                    table_name=table_name,
                    column_name=col_name,
                    issue_type="inconsistent_category_names",
                    action_taken="standardized_category_labels",
                    rows_affected=affected,
                    reason=(
                        "Unified inconsistent category casing, whitespace, and punctuation variants "
                        "dynamically using canonical frequency-based labels."
                    ),
                    details={"mapping": dict(list(mapping.items())[:25])},
                )

        return df

    def _handle_invalid_values(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema,
        log: CleaningLog,
    ) -> pd.DataFrame:
        for col_name, rule in schema.columns.items():
            if col_name not in df.columns or rule.dtype not in ("int", "float"):
                continue

            series = df[col_name]
            invalid_mask = pd.Series(False, index=df.index)
            if not rule.allow_negative:
                invalid_mask = invalid_mask | (series.notna() & (series < 0))
            if rule.min_value is not None:
                invalid_mask = invalid_mask | (series.notna() & (series < rule.min_value))
            if rule.max_value is not None:
                invalid_mask = invalid_mask | (series.notna() & (series > rule.max_value))

            invalid_count = int(invalid_mask.sum())
            if invalid_count == 0:
                continue

            if rule.invalid_strategy == "abs" and not rule.allow_negative:
                neg_mask = series.notna() & (series < 0)
                df.loc[neg_mask, col_name] = df.loc[neg_mask, col_name].abs()
                action = "converted_negative_to_absolute"
            elif rule.invalid_strategy == "clip":
                lower = rule.min_value if rule.min_value is not None else (0.0 if not rule.allow_negative else None)
                upper = rule.max_value
                df.loc[invalid_mask, col_name] = df.loc[invalid_mask, col_name].clip(lower=lower, upper=upper)
                action = "clipped_to_valid_range"
            elif rule.invalid_strategy == "drop_row":
                df = df.loc[~invalid_mask].copy()
                action = "dropped_invalid_rows"
            else:
                df.loc[invalid_mask, col_name] = np.nan
                action = "nullified_invalid_values"

            log.record(
                table_name=table_name,
                column_name=col_name,
                issue_type="invalid_value",
                action_taken=action,
                rows_affected=invalid_count,
                reason=f"Handled out-of-range/invalid values in '{col_name}' using '{rule.invalid_strategy}' policy.",
            )

        # Generic conditional check for percentage discount_type/discount_value tables
        if "discount_type" in df.columns and "discount_value" in df.columns:
            is_pct = (
                df["discount_type"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                .isin({"percentage", "percent", "pct", "%"})
            )
            bad_pct = is_pct & df["discount_value"].notna() & ((df["discount_value"] < 0) | (df["discount_value"] > 100))
            bad_count = int(bad_pct.sum())
            if bad_count > 0:
                df.loc[bad_pct, "discount_value"] = np.nan
                log.record(
                    table_name=table_name,
                    column_name="discount_value",
                    issue_type="invalid_value",
                    action_taken="nullified_invalid_percentage_discount",
                    rows_affected=bad_count,
                    reason="Nullified percentage discount values outside [0, 100] before imputation.",
                )

        # Date order checks (e.g. end_date >= start_date)
        for date_rule in schema.date_order_rules:
            if date_rule.start_col not in df.columns or date_rule.end_col not in df.columns:
                continue
            start_dt = df[date_rule.start_col]
            end_dt = df[date_rule.end_col]
            bad_order = start_dt.notna() & end_dt.notna() & (end_dt < start_dt)
            bad_count = int(bad_order.sum())
            if bad_count == 0:
                continue

            if date_rule.strategy == "swap":
                orig_start = df.loc[bad_order, date_rule.start_col].copy()
                df.loc[bad_order, date_rule.start_col] = df.loc[bad_order, date_rule.end_col]
                df.loc[bad_order, date_rule.end_col] = orig_start
                action = "swapped_inverted_dates"
            elif date_rule.strategy == "drop_row":
                df = df.loc[~bad_order].copy()
                action = "dropped_invalid_date_order_rows"
            else:
                df.loc[bad_order, date_rule.end_col] = pd.NaT
                action = "nullified_inverted_end_date"

            log.record(
                table_name=table_name,
                column_name=f"{date_rule.start_col}->{date_rule.end_col}",
                issue_type="invalid_date_order",
                action_taken=action,
                rows_affected=bad_count,
                reason=f"Resolved rows where '{date_rule.end_col}' preceded '{date_rule.start_col}'.",
            )

        return df

    def _handle_missing_values(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema,
        log: CleaningLog,
    ) -> pd.DataFrame:
        for col_name, rule in schema.columns.items():
            if col_name not in df.columns:
                continue
            null_mask = df[col_name].isna()
            null_count = int(null_mask.sum())
            if null_count == 0:
                continue

            strategy = rule.missing_strategy

            if strategy == "drop_row":
                df = df.loc[~null_mask].copy()
                log.record(
                    table_name=table_name,
                    column_name=col_name,
                    issue_type="missing_values",
                    action_taken="dropped_missing_required_rows",
                    rows_affected=null_count,
                    reason=f"Dropped rows missing critical non-nullable field '{col_name}'.",
                )
            elif strategy in ("median", "mean") and rule.dtype in ("int", "float"):
                valid = df[col_name].dropna()
                if valid.empty:
                    continue
                fill_val = float(valid.median()) if strategy == "median" else float(valid.mean())
                if rule.dtype == "int":
                    fill_val = round(fill_val)
                df.loc[null_mask, col_name] = fill_val
                log.record(
                    table_name=table_name,
                    column_name=col_name,
                    issue_type="missing_values",
                    action_taken=f"imputed_with_{strategy}",
                    rows_affected=null_count,
                    reason=f"Filled missing numeric values in '{col_name}' using column {strategy} ({fill_val:.2f}).",
                    details={"fill_value": fill_val},
                )
            elif strategy == "mode":
                modes = df[col_name].dropna().mode()
                if modes.empty:
                    continue
                fill_val = modes.iloc[0]
                df.loc[null_mask, col_name] = fill_val
                log.record(
                    table_name=table_name,
                    column_name=col_name,
                    issue_type="missing_values",
                    action_taken="imputed_with_mode",
                    rows_affected=null_count,
                    reason=f"Filled missing values in '{col_name}' with most frequent value '{fill_val}'.",
                    details={"fill_value": fill_val},
                )
            elif strategy == "constant":
                fill_val = rule.missing_fill_value if rule.missing_fill_value is not None else "Unknown"
                df.loc[null_mask, col_name] = fill_val
                log.record(
                    table_name=table_name,
                    column_name=col_name,
                    issue_type="missing_values",
                    action_taken="imputed_with_constant",
                    rows_affected=null_count,
                    reason=f"Filled missing values in '{col_name}' with default '{fill_val}'.",
                    details={"fill_value": fill_val},
                )
            else:
                log.record(
                    table_name=table_name,
                    column_name=col_name,
                    issue_type="missing_values",
                    action_taken="retained_optional_nulls",
                    rows_affected=null_count,
                    reason=f"Preserved missing values in optional column '{col_name}' without fabricating data.",
                )

        return df

    def _handle_outliers(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema,
        log: CleaningLog,
    ) -> pd.DataFrame:
        for col_name, rule in schema.columns.items():
            if col_name not in df.columns or not rule.detect_outliers or rule.dtype not in ("int", "float"):
                continue

            bounds = compute_outlier_bounds(
                df[col_name],
                method=self.outlier_method,
                iqr_multiplier=self.iqr_multiplier,
                mad_threshold=self.mad_threshold,
            )

            flag_col = f"is_outlier_{col_name}"
            if bounds is None:
                if self.add_outlier_flags:
                    df[flag_col] = False
                continue

            lower, upper = bounds
            # Respect domain minimum / non-negativity when capping
            if not rule.allow_negative:
                lower = max(0.0, lower)
            if rule.min_value is not None:
                lower = max(float(rule.min_value), lower)
            if rule.max_value is not None:
                upper = min(float(rule.max_value), upper)

            outlier_mask = df[col_name].notna() & ((df[col_name] < lower) | (df[col_name] > upper))
            outlier_count = int(outlier_mask.sum())

            if self.add_outlier_flags:
                df[flag_col] = outlier_mask

            if outlier_count == 0:
                continue

            if rule.outlier_strategy == "cap":
                capped_vals = df.loc[outlier_mask, col_name].clip(lower=lower, upper=upper)
                if rule.dtype == "int":
                    capped_vals = capped_vals.round(0)
                df.loc[outlier_mask, col_name] = capped_vals
                action = "winsorized_outliers_to_bounds"
            elif rule.outlier_strategy == "remove":
                df = df.loc[~outlier_mask].copy()
                action = "removed_outlier_rows"
            elif rule.outlier_strategy == "flag":
                action = "flagged_outliers_without_modification"
            else:
                continue

            log.record(
                table_name=table_name,
                column_name=col_name,
                issue_type="outliers",
                action_taken=action,
                rows_affected=outlier_count,
                reason=(
                    f"Handled {outlier_count} statistical outlier(s) in '{col_name}' using "
                    f"{self.outlier_method.upper()} bounds [{lower:.2f}, {upper:.2f}]."
                ),
                details={"lower_bound": round(lower, 4), "upper_bound": round(upper, 4)},
            )

        return df

    def _finalize_types_and_derived(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: TableSchema,
        log: CleaningLog,
    ) -> pd.DataFrame:
        for col_name, rule in schema.columns.items():
            if col_name not in df.columns:
                continue
            if rule.dtype == "int":
                if df[col_name].isna().any():
                    df[col_name] = df[col_name].round(0).astype("Int64")
                else:
                    df[col_name] = df[col_name].round(0).astype("int64")
            elif rule.dtype == "float":
                df[col_name] = df[col_name].astype("float64").round(2)

        # Dynamically compute/reconcile monetary & date derivatives when columns exist
        if {"quantity", "unit_price_inr"}.issubset(df.columns):
            qty = df["quantity"].astype("float64")
            price = df["unit_price_inr"].astype("float64")
            gross = (qty * price).round(2)
            df["gross_amount_inr"] = gross

            if "discount_pct" in df.columns:
                disc_pct = df["discount_pct"].fillna(0.0).astype("float64")
                disc_amt = (gross * (disc_pct / 100.0)).round(2)
                net = (gross - disc_amt).round(2)
                df["discount_amount_inr"] = disc_amt
                df["net_amount_inr"] = net
            else:
                net = gross
                df["net_amount_inr"] = net

            if "total_amount_inr" in df.columns:
                existing = df["total_amount_inr"]
                mismatch = existing.isna() | ((existing - net).abs() > 0.05)
                mismatch_count = int(mismatch.sum())
                if mismatch_count > 0:
                    df["total_amount_inr"] = net
                    log.record(
                        table_name=table_name,
                        column_name="total_amount_inr",
                        issue_type="inconsistent_or_missing_total",
                        action_taken="recalculated_total_amount_inr",
                        rows_affected=mismatch_count,
                        reason=(
                            "Recalculated 'total_amount_inr' dynamically from cleaned quantity, "
                            "unit_price_inr, and discount_pct to ensure arithmetic consistency."
                        ),
                    )

        if "transaction_date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["transaction_date"]):
            df["transaction_month"] = df["transaction_date"].dt.strftime("%Y-%m")

        return df
