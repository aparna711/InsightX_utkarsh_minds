"""Shared internal helpers for parsing, category canonicalization, and outlier detection."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats


PLACEHOLDER_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", "nil", "--", "-", "?"}
)

_CURRENCY_AND_COMMA_RE = re.compile(r"[₹$€£,\s]+")
_DOTTED_ACRONYM_RE = re.compile(r"\b(?:[a-z]\.){2,}[a-z]?\.?", re.IGNORECASE)
_SEPARATOR_RE = re.compile(r"[-_./]+")
_WHITESPACE_RE = re.compile(r"\s+")


def is_placeholder_mask(series: pd.Series) -> pd.Series:
    """Return boolean mask for NaN/None or placeholder string values."""
    na_mask = series.isna()
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return na_mask

    text = series.astype(str).str.strip().str.lower()
    placeholder_mask = text.isin(PLACEHOLDER_TOKENS)
    return na_mask | placeholder_mask


def parse_numeric_series(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Parse a series into float64, reporting formatted strings and unparseable values.

    Returns:
        (numeric_series, formatted_mask, unparseable_mask)
    """
    placeholder_mask = is_placeholder_mask(series)
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").astype("float64")
        false_mask = pd.Series(False, index=series.index)
        return numeric, false_mask, false_mask

    raw_text = series.astype(str).str.strip()
    direct_numeric = pd.to_numeric(raw_text.where(~placeholder_mask), errors="coerce")

    cleaned_text = raw_text.str.replace(_CURRENCY_AND_COMMA_RE, "", regex=True)
    cleaned_numeric = pd.to_numeric(cleaned_text.where(~placeholder_mask), errors="coerce")

    formatted_mask = (~placeholder_mask) & direct_numeric.isna() & cleaned_numeric.notna()
    unparseable_mask = (~placeholder_mask) & cleaned_numeric.isna()
    return cleaned_numeric.astype("float64"), formatted_mask, unparseable_mask


def parse_bool_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse boolean-like values into pandas nullable boolean dtype."""
    placeholder_mask = is_placeholder_mask(series)
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean"), pd.Series(False, index=series.index)

    true_tokens = {"true", "1", "1.0", "yes", "y", "t"}
    false_tokens = {"false", "0", "0.0", "no", "n", "f"}

    normalized = series.astype(str).str.strip().str.lower()
    result = pd.Series(pd.NA, index=series.index, dtype="boolean")
    result = result.mask(normalized.isin(true_tokens) & ~placeholder_mask, True)
    result = result.mask(normalized.isin(false_tokens) & ~placeholder_mask, False)

    unparseable_mask = (~placeholder_mask) & result.isna()
    return result, unparseable_mask


def parse_date_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse mixed-format date values into datetime64[ns] with unparseable mask."""
    placeholder_mask = is_placeholder_mask(series)
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce"), pd.Series(False, index=series.index)

    masked = series.where(~placeholder_mask)
    parsed = pd.to_datetime(masked, errors="coerce", format="mixed")
    unparseable_mask = (~placeholder_mask) & parsed.isna()
    return parsed, unparseable_mask


def clean_whitespace(text: str) -> str:
    """Trim outer whitespace and collapse repeated internal spaces."""
    return _WHITESPACE_RE.sub(" ", text.strip())


def category_fingerprint(value: str) -> str:
    """Build a domain-agnostic canonical grouping key for category variants."""
    text = clean_whitespace(value).lower()
    text = _DOTTED_ACRONYM_RE.sub(lambda m: m.group(0).replace(".", ""), text)
    text = re.sub(r"\s*&\s*", " and ", text)
    text = _SEPARATOR_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _is_clean_surface_form(text: str, raw: str) -> bool:
    """Return True if raw string has clean spacing and readable capitalization."""
    if raw != text:
        return False
    if any(sep in text for sep in ("_", "..")):
        return False
    if text.islower():
        return False
    if text.isupper() and len(text.replace(" ", "")) > 4:
        return False
    return True


def _format_fallback_label(fingerprint: str) -> str:
    """Produce a readable Title Case label from a normalized fingerprint."""
    words = fingerprint.split()
    formatted: list[str] = []
    for word in words:
        if word == "and":
            formatted.append("and")
        else:
            formatted.append(word.capitalize())
    if formatted and formatted[0] == "and":
        formatted[0] = "And"
    return " ".join(formatted)


def choose_canonical_label(variants_with_counts: dict[str, int]) -> str:
    """Choose the best canonical label for a group of equivalent category strings."""
    cleaned_counts: dict[str, int] = {}
    clean_candidates: dict[str, int] = {}

    for raw, count in variants_with_counts.items():
        cleaned = clean_whitespace(raw)
        cleaned_counts[cleaned] = cleaned_counts.get(cleaned, 0) + count
        if _is_clean_surface_form(cleaned, raw):
            clean_candidates[cleaned] = clean_candidates.get(cleaned, 0) + count

    if clean_candidates:
        return max(
            clean_candidates.items(),
            key=lambda item: (item[1], "&" in item[0], "-" not in item[0], item[0]),
        )[0]

    # Prefer short uppercase acronyms if present cleanly after trim
    acronym_candidates = {
        k: v for k, v in cleaned_counts.items() if k.isupper() and len(k.replace(" ", "")) <= 4
    }
    if acronym_candidates:
        return max(acronym_candidates.items(), key=lambda item: (item[1], item[0]))[0]

    # Otherwise generate a clean Title Case representation from the fingerprint
    sample_key = next(iter(cleaned_counts))
    return _format_fallback_label(category_fingerprint(sample_key))


def compute_outlier_bounds(
    values: pd.Series,
    method: Literal["iqr", "mad"] = "iqr",
    iqr_multiplier: float = 1.5,
    mad_threshold: float = 3.5,
) -> tuple[float, float] | None:
    """Compute lower and upper outlier bounds dynamically from observed values."""
    clean = values.dropna().to_numpy(dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) < 4:
        return None

    if method == "iqr":
        q1 = float(np.percentile(clean, 25))
        q3 = float(np.percentile(clean, 75))
        spread = float(stats.iqr(clean))
        if spread <= 0.0:
            return None
        return q1 - iqr_multiplier * spread, q3 + iqr_multiplier * spread

    median = float(np.median(clean))
    mad = float(stats.median_abs_deviation(clean, scale="normal"))
    if mad <= 0.0:
        return None
    delta = mad_threshold * mad
    return median - delta, median + delta
