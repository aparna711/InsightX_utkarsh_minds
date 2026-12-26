"""Declarative, domain-agnostic dataset schemas and schema inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd


ColumnDType = Literal["string", "int", "float", "bool", "date", "category"]
MissingStrategy = Literal["keep", "drop_row", "median", "mean", "mode", "constant"]
InvalidStrategy = Literal["nullify", "drop_row", "clip", "abs"]
OutlierStrategy = Literal["flag", "cap", "remove", "ignore"]
DateOrderStrategy = Literal["nullify", "swap", "drop_row"]


@dataclass(frozen=True)
class ColumnRule:
    """Validation and cleaning policy for a single column."""

    name: str
    dtype: ColumnDType
    required: bool = True
    nullable: bool = True
    min_value: float | None = None
    max_value: float | None = None
    allow_negative: bool = True
    detect_outliers: bool = False
    missing_strategy: MissingStrategy = "keep"
    missing_fill_value: Any = None
    invalid_strategy: InvalidStrategy = "nullify"
    outlier_strategy: OutlierStrategy = "cap"


@dataclass(frozen=True)
class DateOrderRule:
    """Ensures end_col >= start_col within a table."""

    start_col: str
    end_col: str
    strategy: DateOrderStrategy = "nullify"


@dataclass(frozen=True)
class ForeignKeyRule:
    """Ensures column values reference an existing key in another table."""

    column: str
    ref_table: str
    ref_column: str
    allow_null: bool = True


@dataclass(frozen=True)
class TableSchema:
    """Structural and quality specification for a dataset table."""

    name: str
    columns: dict[str, ColumnRule]
    primary_key: str | None = None
    date_order_rules: tuple[DateOrderRule, ...] = ()
    foreign_keys: tuple[ForeignKeyRule, ...] = ()
    allow_extra_columns: bool = True


def _cols(*rules: ColumnRule) -> dict[str, ColumnRule]:
    return {rule.name: rule for rule in rules}


# Default structural schemas for the 6 core analytics tables.
# Note: Zero hard-coded cities, products, categories, campaigns, or totals exist here.
DEFAULT_DATASET_SCHEMAS: dict[str, TableSchema] = {
    "locations": TableSchema(
        name="locations",
        primary_key="location_id",
        columns=_cols(
            ColumnRule("location_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("city", "category", nullable=False, missing_strategy="constant", missing_fill_value="Unknown"),
            ColumnRule("state", "category", nullable=False, missing_strategy="constant", missing_fill_value="Unknown"),
            ColumnRule("region", "category", nullable=False, missing_strategy="constant", missing_fill_value="Unknown"),
            ColumnRule("tier", "category", nullable=True, missing_strategy="mode"),
            ColumnRule("delivery_hub_active", "bool", nullable=True, missing_strategy="mode"),
        ),
    ),
    "customers": TableSchema(
        name="customers",
        primary_key="customer_id",
        columns=_cols(
            ColumnRule("customer_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("customer_name", "string", nullable=False, missing_strategy="constant", missing_fill_value="Unknown Customer"),
            ColumnRule("email", "string", nullable=True, missing_strategy="keep"),
            ColumnRule("gender", "category", required=False, nullable=True, missing_strategy="mode"),
            ColumnRule(
                "age",
                "int",
                required=False,
                nullable=True,
                min_value=13,
                max_value=110,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule("segment", "category", nullable=False, missing_strategy="mode"),
            ColumnRule("location_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("signup_date", "date", nullable=True, missing_strategy="keep"),
            ColumnRule(
                "loyalty_points",
                "int",
                nullable=True,
                min_value=0,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
        ),
        foreign_keys=(ForeignKeyRule("location_id", "locations", "location_id", allow_null=False),),
    ),
    "products": TableSchema(
        name="products",
        primary_key="product_id",
        columns=_cols(
            ColumnRule("product_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("product_name", "string", nullable=False, missing_strategy="constant", missing_fill_value="Unknown Product"),
            ColumnRule("category", "category", nullable=False, missing_strategy="constant", missing_fill_value="Uncategorized"),
            ColumnRule("sub_category", "category", nullable=True, missing_strategy="constant", missing_fill_value="General"),
            ColumnRule(
                "unit_cost_inr",
                "float",
                nullable=False,
                min_value=0.01,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule(
                "unit_price_inr",
                "float",
                nullable=False,
                min_value=0.01,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule(
                "stock_qty",
                "int",
                nullable=True,
                min_value=0,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
        ),
    ),
    "discounts": TableSchema(
        name="discounts",
        primary_key="discount_id",
        columns=_cols(
            ColumnRule("discount_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("discount_code", "string", nullable=False, missing_strategy="constant", missing_fill_value="UNKNOWN"),
            ColumnRule("discount_type", "category", nullable=False, missing_strategy="mode"),
            ColumnRule(
                "discount_value",
                "float",
                nullable=False,
                min_value=0.0,
                allow_negative=False,
                detect_outliers=False,
                missing_strategy="median",
                invalid_strategy="nullify",
            ),
            ColumnRule(
                "min_order_inr",
                "float",
                nullable=True,
                min_value=0.0,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule("start_date", "date", nullable=True, missing_strategy="keep"),
            ColumnRule("end_date", "date", nullable=True, missing_strategy="keep"),
            ColumnRule("is_active", "bool", nullable=True, missing_strategy="mode"),
        ),
        date_order_rules=(DateOrderRule("start_date", "end_date", strategy="nullify"),),
    ),
    "marketing_campaigns": TableSchema(
        name="marketing_campaigns",
        primary_key="campaign_id",
        columns=_cols(
            ColumnRule("campaign_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("campaign_name", "string", nullable=False, missing_strategy="constant", missing_fill_value="Unnamed Campaign"),
            ColumnRule("channel", "category", nullable=False, missing_strategy="mode"),
            ColumnRule("target_segment", "category", nullable=True, missing_strategy="mode"),
            ColumnRule(
                "budget_inr",
                "float",
                nullable=False,
                min_value=0.0,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule(
                "spend_inr",
                "float",
                nullable=False,
                min_value=0.0,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule("start_date", "date", nullable=True, missing_strategy="keep"),
            ColumnRule("end_date", "date", nullable=True, missing_strategy="keep"),
            ColumnRule("status", "category", nullable=True, missing_strategy="mode"),
        ),
        date_order_rules=(DateOrderRule("start_date", "end_date", strategy="nullify"),),
    ),
    "transactions": TableSchema(
        name="transactions",
        primary_key="transaction_id",
        columns=_cols(
            ColumnRule("transaction_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("transaction_date", "date", nullable=False, missing_strategy="drop_row"),
            ColumnRule("customer_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("product_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("location_id", "string", nullable=False, missing_strategy="drop_row"),
            ColumnRule("discount_id", "string", nullable=True, missing_strategy="keep"),
            ColumnRule("campaign_id", "string", nullable=True, missing_strategy="keep"),
            ColumnRule(
                "quantity",
                "int",
                nullable=False,
                min_value=1,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule(
                "unit_price_inr",
                "float",
                nullable=False,
                min_value=0.01,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="median",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule(
                "discount_pct",
                "float",
                nullable=True,
                min_value=0.0,
                max_value=100.0,
                allow_negative=False,
                detect_outliers=False,
                missing_strategy="constant",
                missing_fill_value=0.0,
                invalid_strategy="clip",
            ),
            ColumnRule(
                "total_amount_inr",
                "float",
                nullable=True,
                min_value=0.0,
                allow_negative=False,
                detect_outliers=True,
                missing_strategy="keep",
                invalid_strategy="nullify",
                outlier_strategy="cap",
            ),
            ColumnRule("payment_method", "category", nullable=False, missing_strategy="mode"),
            ColumnRule("order_status", "category", nullable=False, missing_strategy="mode"),
        ),
        foreign_keys=(
            ForeignKeyRule("customer_id", "customers", "customer_id", allow_null=False),
            ForeignKeyRule("product_id", "products", "product_id", allow_null=False),
            ForeignKeyRule("location_id", "locations", "location_id", allow_null=False),
            ForeignKeyRule("discount_id", "discounts", "discount_id", allow_null=True),
            ForeignKeyRule("campaign_id", "marketing_campaigns", "campaign_id", allow_null=True),
        ),
    ),
}


from src.data._utils import category_fingerprint


def infer_table_schema(
    df: pd.DataFrame,
    table_name: str,
    primary_key: str | None = None,
) -> TableSchema:
    """Infer a generic TableSchema from an arbitrary DataFrame without hard-coded domain rules."""
    rules: dict[str, ColumnRule] = {}
    for col in df.columns:
        col_str = str(col)
        col_lower = col_str.lower()
        series = df[col]

        if primary_key and col_str == primary_key:
            rules[col_str] = ColumnRule(
                name=col_str,
                dtype="string",
                nullable=False,
                missing_strategy="drop_row",
            )
        elif pd.api.types.is_bool_dtype(series):
            rules[col_str] = ColumnRule(name=col_str, dtype="bool", missing_strategy="mode")
        elif pd.api.types.is_integer_dtype(series):
            rules[col_str] = ColumnRule(
                name=col_str,
                dtype="int",
                detect_outliers=True,
                missing_strategy="median",
                outlier_strategy="cap",
            )
        elif pd.api.types.is_float_dtype(series):
            rules[col_str] = ColumnRule(
                name=col_str,
                dtype="float",
                detect_outliers=True,
                missing_strategy="median",
                outlier_strategy="cap",
            )
        elif pd.api.types.is_datetime64_any_dtype(series) or "date" in col_lower:
            rules[col_str] = ColumnRule(name=col_str, dtype="date", missing_strategy="keep")
        else:
            non_null = series.dropna().astype(str)
            normalized_unique = non_null.map(category_fingerprint).nunique() if len(non_null) else 0
            unique_ratio = (normalized_unique / max(len(non_null), 1)) if len(non_null) else 1.0
            is_id_or_name = col_lower.endswith("_id") or col_lower in {"id", "email"} or "name" in col_lower
            if not is_id_or_name and len(non_null) >= 3 and unique_ratio <= 0.6:
                rules[col_str] = ColumnRule(
                    name=col_str,
                    dtype="category",
                    missing_strategy="mode",
                )
            else:
                rules[col_str] = ColumnRule(
                    name=col_str,
                    dtype="string",
                    missing_strategy="keep",
                )

    return TableSchema(name=table_name, columns=rules, primary_key=primary_key)
