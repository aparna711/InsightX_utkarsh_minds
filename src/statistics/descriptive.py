"""Descriptive statistics, covariance, and correlation analyzer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.exceptions import StatisticsError


DEFAULT_PERCENTILES: tuple[int, ...] = (5, 10, 25, 50, 75, 90, 95, 99)


@dataclass(frozen=True)
class DescriptiveStats:
    """Comprehensive descriptive statistics summary for a numeric variable."""

    name: str
    count: int
    missing_count: int
    mean: float
    median: float
    modes: tuple[float, ...]
    mode_count: int
    minimum: float
    maximum: float
    value_range: float
    variance: float
    std_dev: float
    iqr: float
    coefficient_of_variation: float | None
    quartiles: dict[str, float]
    percentiles: dict[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "missing_count": self.missing_count,
            "mean": self.mean,
            "median": self.median,
            "modes": list(self.modes),
            "mode_count": self.mode_count,
            "min": self.minimum,
            "max": self.maximum,
            "range": self.value_range,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "iqr": self.iqr,
            "coefficient_of_variation": self.coefficient_of_variation,
            "quartiles": self.quartiles,
            "percentiles": self.percentiles,
        }


@dataclass(frozen=True)
class BivariateStats:
    """Covariance, Pearson, and Spearman correlation between two numeric variables."""

    x_name: str
    y_name: str
    sample_size: int
    covariance: float
    pearson_r: float | None
    pearson_p_value: float | None
    spearman_rho: float | None
    spearman_p_value: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "x_name": self.x_name,
            "y_name": self.y_name,
            "sample_size": self.sample_size,
            "covariance": self.covariance,
            "pearson_r": self.pearson_r,
            "pearson_p_value": self.pearson_p_value,
            "spearman_rho": self.spearman_rho,
            "spearman_p_value": self.spearman_p_value,
        }


class StatisticalAnalyzer:
    """Computes univariate descriptive metrics, covariance, and correlations."""

    def describe_series(
        self,
        series: pd.Series | Sequence[float | int],
        name: str | None = None,
        percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    ) -> DescriptiveStats:
        """Compute full descriptive statistics for a single numeric series."""
        pd_series = series if isinstance(series, pd.Series) else pd.Series(series, name=name or "value")
        col_name = name or (str(pd_series.name) if pd_series.name is not None else "value")

        numeric = pd.to_numeric(pd_series, errors="coerce")
        missing_count = int(numeric.isna().sum())
        clean = numeric.dropna().to_numpy(dtype=float)
        clean = clean[np.isfinite(clean)]

        if len(clean) == 0:
            raise StatisticsError(f"Column '{col_name}' contains no valid finite numeric values.")

        for p in percentiles:
            if p < 0 or p > 100:
                raise StatisticsError(f"Percentile must be between 0 and 100, got {p}.")

        mean_val = float(np.mean(clean))
        median_val = float(np.median(clean))

        # Mode(s) via pandas value_counts to capture ties cleanly
        clean_series = pd.Series(clean)
        counts = clean_series.value_counts()
        max_freq = int(counts.iloc[0])
        modes = tuple(sorted(float(val) for val, cnt in counts.items() if int(cnt) == max_freq))

        min_val = float(np.min(clean))
        max_val = float(np.max(clean))
        range_val = max_val - min_val

        variance_val = float(np.var(clean, ddof=1)) if len(clean) >= 2 else 0.0
        std_val = float(np.std(clean, ddof=1)) if len(clean) >= 2 else 0.0
        cv_val = (std_val / mean_val) if mean_val != 0.0 else None

        q1 = float(np.percentile(clean, 25))
        q2 = float(np.percentile(clean, 50))
        q3 = float(np.percentile(clean, 75))
        iqr_val = float(stats.iqr(clean))

        pct_values = {
            float(p): float(np.percentile(clean, p))
            for p in percentiles
        }

        return DescriptiveStats(
            name=col_name,
            count=len(clean),
            missing_count=missing_count,
            mean=mean_val,
            median=median_val,
            modes=modes,
            mode_count=max_freq,
            minimum=min_val,
            maximum=max_val,
            value_range=range_val,
            variance=variance_val,
            std_dev=std_val,
            iqr=iqr_val,
            coefficient_of_variation=cv_val,
            quartiles={"q1": q1, "q2": q2, "q3": q3},
            percentiles=pct_values,
        )

    def describe_dataframe(
        self,
        df: pd.DataFrame,
        columns: Sequence[str] | None = None,
        percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    ) -> dict[str, DescriptiveStats]:
        """Compute descriptive statistics for numeric columns in a DataFrame."""
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise StatisticsError("Input DataFrame must be non-empty.")

        if columns is None:
            target_cols = [
                str(col)
                for col in df.columns
                if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
            ]
        else:
            missing = [col for col in columns if col not in df.columns]
            if missing:
                raise StatisticsError(f"Requested column(s) not found: {', '.join(missing)}")
            target_cols = list(columns)

        if not target_cols:
            raise StatisticsError("No numeric columns available for descriptive statistics.")

        return {
            col: self.describe_series(df[col], name=col, percentiles=percentiles)
            for col in target_cols
        }

    def analyze_bivariate(
        self,
        x: pd.Series | Sequence[float | int],
        y: pd.Series | Sequence[float | int],
        x_name: str | None = None,
        y_name: str | None = None,
    ) -> BivariateStats:
        """Compute sample covariance, Pearson r, and Spearman rho for paired values."""
        sx = x if isinstance(x, pd.Series) else pd.Series(x, name=x_name or "x")
        sy = y if isinstance(y, pd.Series) else pd.Series(y, name=y_name or "y")
        lx = x_name or (str(sx.name) if sx.name is not None else "x")
        ly = y_name or (str(sy.name) if sy.name is not None else "y")

        if len(sx) != len(sy):
            raise StatisticsError(
                f"Paired inputs '{lx}' (len={len(sx)}) and '{ly}' (len={len(sy)}) must have equal length."
            )

        paired = pd.DataFrame(
            {
                "x": pd.to_numeric(sx, errors="coerce").to_numpy(),
                "y": pd.to_numeric(sy, errors="coerce").to_numpy(),
            }
        ).dropna()

        x_arr = paired["x"].to_numpy(dtype=float)
        y_arr = paired["y"].to_numpy(dtype=float)
        finite_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
        x_arr = x_arr[finite_mask]
        y_arr = y_arr[finite_mask]

        if len(x_arr) < 2:
            raise StatisticsError(
                f"At least 2 valid paired observations are required for '{lx}' vs '{ly}'."
            )

        cov_val = float(np.cov(x_arr, y_arr, ddof=1)[0, 1])

        if np.std(x_arr, ddof=1) == 0.0 or np.std(y_arr, ddof=1) == 0.0:
            pearson_r, pearson_p = None, None
            spearman_rho, spearman_p = None, None
        else:
            pr = stats.pearsonr(x_arr, y_arr)
            sr = stats.spearmanr(x_arr, y_arr)
            pearson_r, pearson_p = float(pr.statistic), float(pr.pvalue)
            spearman_rho, spearman_p = float(sr.statistic), float(sr.pvalue)

        return BivariateStats(
            x_name=lx,
            y_name=ly,
            sample_size=len(x_arr),
            covariance=cov_val,
            pearson_r=pearson_r,
            pearson_p_value=pearson_p,
            spearman_rho=spearman_rho,
            spearman_p_value=spearman_p,
        )

    def correlation_matrices(
        self,
        df: pd.DataFrame,
        columns: Sequence[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Compute covariance, Pearson correlation, and Spearman correlation matrices."""
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise StatisticsError("Input DataFrame must be non-empty.")

        if columns is None:
            target_cols = [
                str(col)
                for col in df.columns
                if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
            ]
        else:
            missing = [col for col in columns if col not in df.columns]
            if missing:
                raise StatisticsError(f"Requested column(s) not found: {', '.join(missing)}")
            target_cols = list(columns)

        if len(target_cols) < 2:
            raise StatisticsError("At least 2 numeric columns are required for correlation matrices.")

        sub = df[target_cols].apply(pd.to_numeric, errors="coerce")
        return {
            "covariance": sub.cov(),
            "pearson": sub.corr(method="pearson"),
            "spearman": sub.corr(method="spearman"),
        }
