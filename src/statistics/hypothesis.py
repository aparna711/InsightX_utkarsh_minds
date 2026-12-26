"""Hypothesis testing engine with automatic assumption checking and non-parametric fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.exceptions import StatisticsError


@dataclass(frozen=True)
class HypothesisTestResult:
    """Complete structured output for a statistical hypothesis test."""

    test_key: str
    research_question: str
    null_hypothesis: str
    alternative_hypothesis: str
    alpha: float
    test_name: str
    reason: str
    statistic: float
    p_value: float
    effect_size: float
    effect_size_name: str
    effect_size_interpretation: str
    decision: str
    reject_null: bool
    statistical_interpretation: str
    business_interpretation: str
    assumption_checks: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_key": self.test_key,
            "research_question": self.research_question,
            "H0": self.null_hypothesis,
            "H1": self.alternative_hypothesis,
            "alpha": self.alpha,
            "test": self.test_name,
            "reason": self.reason,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "effect_size": self.effect_size,
            "effect_size_name": self.effect_size_name,
            "effect_size_interpretation": self.effect_size_interpretation,
            "decision": self.decision,
            "reject_null": self.reject_null,
            "statistical_interpretation": self.statistical_interpretation,
            "business_interpretation": self.business_interpretation,
            "assumption_checks": self.assumption_checks,
        }


class HypothesisTester:
    """Selects and executes parametric or non-parametric hypothesis tests after checking assumptions."""

    def __init__(self, alpha: float = 0.05, random_seed: int = 42) -> None:
        self.alpha = self._validate_alpha(alpha)
        self._rng = np.random.default_rng(random_seed)

    @staticmethod
    def _validate_alpha(alpha: float) -> float:
        if not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
            raise StatisticsError(f"Significance level alpha must be strictly between 0 and 1, got {alpha}.")
        return float(alpha)

    def _resolve_alpha(self, alpha: float | None) -> float:
        return self.alpha if alpha is None else self._validate_alpha(alpha)

    @staticmethod
    def _check_normality(values: np.ndarray, alpha: float) -> dict[str, Any]:
        n = len(values)
        if n < 3:
            return {"test": "insufficient_n", "n": n, "statistic": None, "p_value": None, "is_normal": False}
        if float(np.ptp(values)) == 0.0:
            return {"test": "constant_values", "n": n, "statistic": None, "p_value": 0.0, "is_normal": False}

        if n <= 5000:
            res = stats.shapiro(values)
            test_label = "Shapiro-Wilk"
        else:
            res = stats.normaltest(values)
            test_label = "D'Agostino-Pearson"

        p_val = float(res.pvalue)
        return {
            "test": test_label,
            "n": n,
            "statistic": float(res.statistic),
            "p_value": p_val,
            "is_normal": bool(p_val >= alpha),
        }

    @staticmethod
    def _check_homogeneity(groups: list[np.ndarray], alpha: float) -> dict[str, Any]:
        if any(len(g) < 2 for g in groups):
            return {"test": "Levene", "statistic": None, "p_value": None, "equal_variance": False}
        res = stats.levene(*groups, center="median")
        p_val = float(res.pvalue)
        return {
            "test": "Levene (median-centered)",
            "statistic": float(res.statistic),
            "p_value": p_val,
            "equal_variance": bool(p_val >= alpha),
        }

    @staticmethod
    def _interpret_effect(kind: str, value: float, df_star: int = 1) -> str:
        abs_v = abs(value)
        if kind == "d":
            if abs_v < 0.2:
                return "negligible"
            if abs_v < 0.5:
                return "small"
            if abs_v < 0.8:
                return "medium"
            return "large"
        if kind == "r":
            if abs_v < 0.1:
                return "negligible"
            if abs_v < 0.3:
                return "small"
            if abs_v < 0.5:
                return "medium"
            return "large"
        if kind == "eta2":
            if abs_v < 0.01:
                return "negligible"
            if abs_v < 0.06:
                return "small"
            if abs_v < 0.14:
                return "medium"
            return "large"
        if kind == "cramers_v":
            scale = float(np.sqrt(max(df_star, 1)))
            if abs_v < 0.1 / scale:
                return "negligible"
            if abs_v < 0.3 / scale:
                return "small"
            if abs_v < 0.5 / scale:
                return "medium"
            return "large"
        return "unknown"

    @staticmethod
    def _resolve_column(df: pd.DataFrame, candidates: tuple[str, ...], label: str) -> str:
        for col in candidates:
            if col in df.columns:
                return col
        raise StatisticsError(f"Could not find {label} column among {candidates}.")

    def test_campaign_spending(
        self,
        df: pd.DataFrame,
        campaign_a: str | None = None,
        campaign_b: str | None = None,
        campaign_col: str | None = None,
        customer_col: str = "customer_id",
        spend_col: str = "total_amount_inr",
        alpha: float | None = None,
    ) -> HypothesisTestResult:
        """(a) Compare customer spending between two marketing campaigns."""
        alpha_val = self._resolve_alpha(alpha)
        c_col = campaign_col or self._resolve_column(df, ("campaign_name", "campaign_id"), "campaign")
        if spend_col not in df.columns:
            raise StatisticsError(f"Spend column '{spend_col}' not found.")

        work = df.dropna(subset=[c_col, spend_col]).copy()
        work[spend_col] = pd.to_numeric(work[spend_col], errors="coerce")
        work = work.dropna(subset=[spend_col])

        if campaign_a is None or campaign_b is None:
            top_campaigns = work[c_col].astype(str).value_counts().index.tolist()
            if len(top_campaigns) < 2:
                raise StatisticsError("At least two distinct campaigns are required for comparison.")
            campaign_a = campaign_a or top_campaigns[0]
            campaign_b = campaign_b or next(c for c in top_campaigns if c != campaign_a)

        if campaign_a == campaign_b:
            raise StatisticsError("campaign_a and campaign_b must be two distinct campaigns.")

        sub = work[work[c_col].astype(str).isin([campaign_a, campaign_b])].copy()
        sub[c_col] = sub[c_col].astype(str)

        raw_rows = len(sub)
        independence_note = "Row-level observations assumed independent."
        overlapping_customers = 0

        if customer_col in sub.columns:
            # Aggregate to one row per customer per campaign first
            cust_camp = (
                sub.groupby([customer_col, c_col], as_index=False)[spend_col]
                .sum()
            )
            cust_a_ids = set(cust_camp.loc[cust_camp[c_col] == campaign_a, customer_col])
            cust_b_ids = set(cust_camp.loc[cust_camp[c_col] == campaign_b, customer_col])
            overlap = cust_a_ids & cust_b_ids
            overlapping_customers = len(overlap)

            if overlapping_customers > 0:
                excl = cust_camp[~cust_camp[customer_col].isin(overlap)]
                n_excl_a = int((excl[c_col] == campaign_a).sum())
                n_excl_b = int((excl[c_col] == campaign_b).sum())
                if n_excl_a >= 5 and n_excl_b >= 5:
                    cust_camp = excl
                    independence_note = (
                        f"Aggregated to 1 row per customer and excluded {overlapping_customers} "
                        f"overlapping customer(s) present in both campaigns for strict group independence."
                    )
                else:
                    # Assign each customer to their highest-spend (primary) campaign so each customer appears once
                    cust_camp = (
                        cust_camp.sort_values(spend_col, ascending=False)
                        .drop_duplicates(subset=[customer_col], keep="first")
                    )
                    independence_note = (
                        f"Aggregated to 1 row per customer and assigned {overlapping_customers} "
                        f"overlapping customer(s) to their primary (highest-spend) campaign so groups remain independent."
                    )
            else:
                independence_note = "Aggregated to 1 row per customer; zero customer overlap between the two campaigns."

            group_a = cust_camp.loc[cust_camp[c_col] == campaign_a, spend_col].to_numpy(dtype=float)
            group_b = cust_camp.loc[cust_camp[c_col] == campaign_b, spend_col].to_numpy(dtype=float)
        else:
            group_a = sub.loc[sub[c_col] == campaign_a, spend_col].to_numpy(dtype=float)
            group_b = sub.loc[sub[c_col] == campaign_b, spend_col].to_numpy(dtype=float)

        if len(group_a) < 2 or len(group_b) < 2:
            raise StatisticsError(
                f"Both campaigns require at least 2 independent observations "
                f"(got '{campaign_a}': {len(group_a)}, '{campaign_b}': {len(group_b)})."
            )

        norm_a = self._check_normality(group_a, alpha_val)
        norm_b = self._check_normality(group_b, alpha_val)
        levene = self._check_homogeneity([group_a, group_b], alpha_val)

        both_normal = norm_a["is_normal"] and norm_b["is_normal"]
        if both_normal and levene["equal_variance"]:
            res = stats.ttest_ind(group_a, group_b, equal_var=True)
            test_name = "Student's independent t-test"
            reason = (
                f"{independence_note} Both groups passed normality "
                f"(p={norm_a['p_value']:.4g}, {norm_b['p_value']:.4g}) and equal variance "
                f"(Levene p={levene['p_value']:.4g})."
            )
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            effect_size = self._cohens_d(group_a, group_b, pooled=True)
            effect_name = "Cohen's d"
            effect_kind = "d"
        elif both_normal:
            res = stats.ttest_ind(group_a, group_b, equal_var=False)
            test_name = "Welch's t-test"
            reason = (
                f"{independence_note} Both groups passed normality "
                f"(p={norm_a['p_value']:.4g}, {norm_b['p_value']:.4g}), but Levene's test indicated "
                f"unequal variances (p={levene['p_value']:.4g}), so Welch's correction was chosen."
            )
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            effect_size = self._cohens_d(group_a, group_b, pooled=False)
            effect_name = "Cohen's d"
            effect_kind = "d"
        else:
            res = stats.mannwhitneyu(group_a, group_b, alternative="two-sided")
            test_name = "Mann-Whitney U test"
            reason = (
                f"{independence_note} Normality assumption was not met in at least one group "
                f"('{campaign_a}' normal={norm_a['is_normal']}, '{campaign_b}' normal={norm_b['is_normal']}), "
                f"so the non-parametric Mann-Whitney U test was selected."
            )
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            effect_size = float(1.0 - (2.0 * statistic) / (len(group_a) * len(group_b)))
            effect_name = "Rank-biserial r"
            effect_kind = "r"

        reject = p_value < alpha_val
        decision = f"Reject H0 (p = {p_value:.4g} < alpha = {alpha_val})" if reject else f"Fail to reject H0 (p = {p_value:.4g} >= alpha = {alpha_val})"
        effect_interp = self._interpret_effect(effect_kind, effect_size)

        mean_a, mean_b = float(np.mean(group_a)), float(np.mean(group_b))
        med_a, med_b = float(np.median(group_a)), float(np.median(group_b))

        stat_interp = (
            f"Using {test_name} at alpha={alpha_val}, the difference in customer spending between "
            f"'{campaign_a}' (n={len(group_a)}, mean=₹{mean_a:,.2f}, median=₹{med_a:,.2f}) and "
            f"'{campaign_b}' (n={len(group_b)}, mean=₹{mean_b:,.2f}, median=₹{med_b:,.2f}) "
            f"{'is statistically significant' if reject else 'is not statistically significant'} "
            f"(statistic={statistic:.4f}, p={p_value:.4g}, {effect_name}={effect_size:.4f} [{effect_interp}])."
        )
        biz_interp = (
            f"Customer spending differs significantly between '{campaign_a}' and '{campaign_b}' ({effect_interp} effect), "
            f"which indicates an observed association between campaign cohort and order spend; "
            f"however, observational data alone does not establish that the campaign caused higher spending."
            if reject
            else f"No statistically reliable spending difference was observed between '{campaign_a}' and '{campaign_b}' "
                 f"at alpha={alpha_val}; observed differences may reflect random sampling variation."
        )

        return HypothesisTestResult(
            test_key="campaign_spending",
            research_question=f"Does customer spending (INR) differ between campaigns '{campaign_a}' and '{campaign_b}'?",
            null_hypothesis=f"H0: The distribution/mean of customer spending is identical for '{campaign_a}' and '{campaign_b}'.",
            alternative_hypothesis=f"H1: The distribution/mean of customer spending differs between '{campaign_a}' and '{campaign_b}'.",
            alpha=alpha_val,
            test_name=test_name,
            reason=reason,
            statistic=statistic,
            p_value=p_value,
            effect_size=effect_size,
            effect_size_name=effect_name,
            effect_size_interpretation=effect_interp,
            decision=decision,
            reject_null=reject,
            statistical_interpretation=stat_interp,
            business_interpretation=biz_interp,
            assumption_checks={
                "raw_rows": raw_rows,
                "overlapping_customers": overlapping_customers,
                "independence": independence_note,
                "normality": {campaign_a: norm_a, campaign_b: norm_b},
                "homogeneity": levene,
                "group_summaries": {
                    campaign_a: {"n": len(group_a), "mean": mean_a, "median": med_a},
                    campaign_b: {"n": len(group_b), "mean": mean_b, "median": med_b},
                },
            },
        )

    def test_gender_vs_category(
        self,
        df: pd.DataFrame,
        gender_col: str | None = None,
        category_col: str = "category",
        customer_col: str = "customer_id",
        spend_col: str = "total_amount_inr",
        alpha: float | None = None,
    ) -> HypothesisTestResult:
        """(b) Test independence between customer gender and product category preference."""
        alpha_val = self._resolve_alpha(alpha)
        g_col = gender_col or self._resolve_column(df, ("customer_gender", "gender"), "gender")
        if category_col not in df.columns:
            raise StatisticsError(f"Category column '{category_col}' not found.")

        work = df.dropna(subset=[g_col, category_col]).copy()
        work[g_col] = work[g_col].astype(str).str.strip()
        work[category_col] = work[category_col].astype(str).str.strip()

        raw_rows = len(work)
        if customer_col in work.columns:
            # Collapse to one row per customer: customer's primary (most frequent, then highest spend) category
            agg_spec: dict[str, Any] = {"txn_count": (category_col, "size")}
            if spend_col in work.columns:
                work[spend_col] = pd.to_numeric(work[spend_col], errors="coerce").fillna(0.0)
                agg_spec["total_spend"] = (spend_col, "sum")
            grouped = (
                work.groupby([customer_col, g_col, category_col], as_index=False)
                .agg(**agg_spec)
            )
            sort_cols = ["txn_count", "total_spend"] if "total_spend" in grouped.columns else ["txn_count"]
            cust_pref = (
                grouped.sort_values(sort_cols + [category_col], ascending=[False] * len(sort_cols) + [True])
                .drop_duplicates(subset=[customer_col], keep="first")
            )
            independence_note = (
                f"Aggregated {raw_rows} transaction rows to {len(cust_pref)} unique customer rows "
                f"(one primary product category per customer) to satisfy independence."
            )
        else:
            cust_pref = work
            independence_note = "Evaluated row-level observations (no customer_id column provided)."

        contingency = pd.crosstab(cust_pref[g_col], cust_pref[category_col])
        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            raise StatisticsError(
                f"Need at least 2 genders and 2 categories for independence test (got shape {contingency.shape})."
            )

        observed = contingency.to_numpy(dtype=float)
        n_total = int(observed.sum())
        expected = stats.contingency.expected_freq(observed)

        min_expected = float(np.min(expected))
        pct_ge_5 = float(np.mean(expected >= 5.0))
        is_2x2 = contingency.shape == (2, 2)
        cochran_ok = (min_expected >= 5.0) if is_2x2 else (min_expected >= 1.0 and pct_ge_5 >= 0.80)

        chi2_base, _, _, _ = stats.chi2_contingency(observed, correction=False)
        df_star = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
        cramers_v = float(np.sqrt(chi2_base / max(n_total * df_star, 1)))

        if cochran_ok:
            chi2_stat, p_val, dof, _ = stats.chi2_contingency(observed)
            test_name = "Pearson's Chi-square test of independence"
            statistic = float(chi2_stat)
            p_value = float(p_val)
            reason = (
                f"{independence_note} Expected cell frequencies satisfy Cochran's criteria "
                f"(min expected={min_expected:.2f}, {pct_ge_5 * 100:.1f}% >= 5, dof={dof})."
            )
        elif is_2x2:
            odds_ratio, p_val = stats.fisher_exact(observed)
            test_name = "Fisher's exact test"
            statistic = float(odds_ratio)
            p_value = float(p_val)
            reason = (
                f"{independence_note} Expected cell count < 5 in a 2x2 table (min expected={min_expected:.2f}), "
                f"so Fisher's exact test was used instead of asymptotic Chi-square."
            )
        else:
            mc_method = stats.MonteCarloMethod(n_resamples=2000, rng=self._rng)
            res = stats.chi2_contingency(observed, correction=False, method=mc_method)
            test_name = "Chi-square test (Monte Carlo exact p-value)"
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            reason = (
                f"{independence_note} Sparse expected cell counts (min expected={min_expected:.2f}, "
                f"{pct_ge_5 * 100:.1f}% >= 5) violated asymptotic Chi-square assumptions, so a "
                f"2,000-resample Monte Carlo exact p-value was computed."
            )

        reject = p_value < alpha_val
        decision = f"Reject H0 (p = {p_value:.4g} < alpha = {alpha_val})" if reject else f"Fail to reject H0 (p = {p_value:.4g} >= alpha = {alpha_val})"
        effect_interp = self._interpret_effect("cramers_v", cramers_v, df_star=df_star)

        stat_interp = (
            f"Using {test_name} on n={n_total} independent customer observations across "
            f"{contingency.shape[0]} gender groups and {contingency.shape[1]} categories, "
            f"there {'is a statistically significant association' if reject else 'is no statistically significant association'} "
            f"(statistic={statistic:.4f}, p={p_value:.4g}, Cramer's V={cramers_v:.4f} [{effect_interp}])."
        )
        biz_interp = (
            f"Primary product category mix varies across customer gender segments ({effect_interp} association); "
            f"this observational pattern can guide merchandising segmentation, without implying gender causes category choice."
            if reject
            else f"Product category preference appears broadly consistent across gender groups at alpha={alpha_val}; "
                 f"observed variation is compatible with random chance."
        )

        return HypothesisTestResult(
            test_key="gender_vs_category",
            research_question="Is there an association between customer gender and primary product category preference?",
            null_hypothesis="H0: Customer gender and primary product category preference are statistically independent.",
            alternative_hypothesis="H1: Customer gender and primary product category preference are associated (not independent).",
            alpha=alpha_val,
            test_name=test_name,
            reason=reason,
            statistic=statistic,
            p_value=p_value,
            effect_size=cramers_v,
            effect_size_name="Cramer's V",
            effect_size_interpretation=effect_interp,
            decision=decision,
            reject_null=reject,
            statistical_interpretation=stat_interp,
            business_interpretation=biz_interp,
            assumption_checks={
                "raw_rows": raw_rows,
                "independent_customers": n_total,
                "independence": independence_note,
                "table_shape": list(contingency.shape),
                "min_expected_freq": min_expected,
                "pct_cells_expected_ge_5": round(pct_ge_5 * 100.0, 2),
                "contingency_table": contingency.to_dict(),
            },
        )

    def test_city_spending(
        self,
        df: pd.DataFrame,
        city_col: str = "city",
        customer_col: str = "customer_id",
        spend_col: str = "total_amount_inr",
        min_group_size: int = 3,
        alpha: float | None = None,
    ) -> HypothesisTestResult:
        """(c) Compare customer spending across cities."""
        alpha_val = self._resolve_alpha(alpha)
        if city_col not in df.columns or spend_col not in df.columns:
            raise StatisticsError(f"Required columns '{city_col}' and '{spend_col}' must exist.")

        work = df.dropna(subset=[city_col, spend_col]).copy()
        work[city_col] = work[city_col].astype(str).str.strip()
        work[spend_col] = pd.to_numeric(work[spend_col], errors="coerce")
        work = work.dropna(subset=[spend_col])

        raw_rows = len(work)
        if customer_col in work.columns:
            # One row per customer: total spend and primary city (most frequent, tie-broken by spend)
            cust_spend = work.groupby(customer_col, as_index=False)[spend_col].sum()
            city_counts = (
                work.groupby([customer_col, city_col], as_index=False)
                .agg(city_txns=(city_col, "size"), city_spend=(spend_col, "sum"))
                .sort_values(["city_txns", "city_spend", city_col], ascending=[False, False, True])
                .drop_duplicates(subset=[customer_col], keep="first")[[customer_col, city_col]]
            )
            cust_df = cust_spend.merge(city_counts, on=customer_col, how="inner")
            independence_note = (
                f"Aggregated {raw_rows} transactions to {len(cust_df)} unique customers "
                f"(one primary city per customer) to guarantee independent groups."
            )
        else:
            cust_df = work[[city_col, spend_col]]
            independence_note = "Evaluated row-level observations (no customer_id column provided)."

        city_counts_series = cust_df[city_col].value_counts()
        valid_cities = city_counts_series[city_counts_series >= min_group_size].index.tolist()
        if len(valid_cities) < 2:
            raise StatisticsError(
                f"At least 2 cities with >= {min_group_size} independent observations are required."
            )

        grouped_arrays = [
            cust_df.loc[cust_df[city_col] == city, spend_col].to_numpy(dtype=float)
            for city in valid_cities
        ]
        normality = {
            city: self._check_normality(arr, alpha_val)
            for city, arr in zip(valid_cities, grouped_arrays)
        }
        all_normal = all(info["is_normal"] for info in normality.values())
        levene = self._check_homogeneity(grouped_arrays, alpha_val)

        n_total = sum(len(arr) for arr in grouped_arrays)
        k_groups = len(grouped_arrays)

        if all_normal and levene["equal_variance"]:
            res = stats.f_oneway(*grouped_arrays, equal_var=True)
            test_name = "One-way ANOVA"
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            effect_size = self._eta_squared(grouped_arrays)
            effect_name = "Eta-squared"
            reason = (
                f"{independence_note} All {k_groups} cities passed normality and Levene's homogeneity "
                f"of variance check (p={levene['p_value']:.4g})."
            )
        elif all_normal:
            res = stats.f_oneway(*grouped_arrays, equal_var=False)
            test_name = "Welch's ANOVA"
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            effect_size = self._eta_squared(grouped_arrays)
            effect_name = "Eta-squared"
            reason = (
                f"{independence_note} All {k_groups} cities passed normality, but Levene's test showed "
                f"unequal variances (p={levene['p_value']:.4g}), so Welch's ANOVA was chosen."
            )
        else:
            res = stats.kruskal(*grouped_arrays)
            test_name = "Kruskal-Wallis H-test"
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            effect_size = float(np.clip((statistic - k_groups + 1) / max(n_total - k_groups, 1), 0.0, 1.0))
            effect_name = "Epsilon-squared"
            non_normal_cities = [c for c, info in normality.items() if not info["is_normal"]]
            reason = (
                f"{independence_note} Normality failed in {len(non_normal_cities)} city group(s) "
                f"(e.g. {', '.join(non_normal_cities[:3])}), so the non-parametric Kruskal-Wallis H-test was selected."
            )

        reject = p_value < alpha_val
        decision = f"Reject H0 (p = {p_value:.4g} < alpha = {alpha_val})" if reject else f"Fail to reject H0 (p = {p_value:.4g} >= alpha = {alpha_val})"
        effect_interp = self._interpret_effect("eta2", effect_size)

        city_medians = {
            city: float(np.median(arr)) for city, arr in zip(valid_cities, grouped_arrays)
        }
        top_city = max(city_medians, key=city_medians.get)
        low_city = min(city_medians, key=city_medians.get)

        stat_interp = (
            f"Using {test_name} across {k_groups} cities (n={n_total} independent customers), "
            f"the difference in customer spending {'is statistically significant' if reject else 'is not statistically significant'} "
            f"(statistic={statistic:.4f}, p={p_value:.4g}, {effect_name}={effect_size:.4f} [{effect_interp}])."
        )
        biz_interp = (
            f"Customer spending differs significantly across cities ({effect_interp} effect; "
            f"median ranges from ₹{city_medians[low_city]:,.2f} in {low_city} to ₹{city_medians[top_city]:,.2f} in {top_city}). "
            f"This reflects geographic association rather than proving city location causes higher spend."
            if reject
            else f"No statistically significant difference in customer spending was detected across the {k_groups} cities at alpha={alpha_val}."
        )

        return HypothesisTestResult(
            test_key="city_spending",
            research_question="Does customer spending (INR) differ significantly across cities?",
            null_hypothesis="H0: Customer spending distributions/means are equal across all evaluated cities.",
            alternative_hypothesis="H1: At least one city has a different customer spending distribution/mean.",
            alpha=alpha_val,
            test_name=test_name,
            reason=reason,
            statistic=statistic,
            p_value=p_value,
            effect_size=effect_size,
            effect_size_name=effect_name,
            effect_size_interpretation=effect_interp,
            decision=decision,
            reject_null=reject,
            statistical_interpretation=stat_interp,
            business_interpretation=biz_interp,
            assumption_checks={
                "raw_rows": raw_rows,
                "independent_customers": n_total,
                "cities_tested": valid_cities,
                "independence": independence_note,
                "normality": normality,
                "homogeneity": levene,
                "city_summaries": {
                    city: {
                        "n": len(arr),
                        "mean": float(np.mean(arr)),
                        "median": float(np.median(arr)),
                    }
                    for city, arr in zip(valid_cities, grouped_arrays)
                },
            },
        )

    def test_age_vs_spending(
        self,
        df: pd.DataFrame,
        age_col: str | None = None,
        customer_col: str = "customer_id",
        spend_col: str = "total_amount_inr",
        alpha: float | None = None,
    ) -> HypothesisTestResult:
        """(d) Test correlation between customer age and customer total spending."""
        alpha_val = self._resolve_alpha(alpha)
        a_col = age_col or self._resolve_column(df, ("customer_age", "age"), "age")
        if spend_col not in df.columns:
            raise StatisticsError(f"Spend column '{spend_col}' not found.")

        work = df.dropna(subset=[a_col, spend_col]).copy()
        work[a_col] = pd.to_numeric(work[a_col], errors="coerce")
        work[spend_col] = pd.to_numeric(work[spend_col], errors="coerce")
        work = work.dropna(subset=[a_col, spend_col])

        raw_rows = len(work)
        if customer_col in work.columns:
            cust_df = work.groupby(customer_col, as_index=False).agg(
                age=(a_col, "first"),
                spending=(spend_col, "sum"),
            )
            independence_note = (
                f"Aggregated {raw_rows} transactions to {len(cust_df)} unique customers "
                f"(one age and total spend pair per customer) to avoid repeated-customer bias."
            )
        else:
            cust_df = work[[a_col, spend_col]].rename(columns={a_col: "age", spend_col: "spending"})
            independence_note = "Evaluated row-level observations (no customer_id column provided)."

        ages = cust_df["age"].to_numpy(dtype=float)
        spends = cust_df["spending"].to_numpy(dtype=float)

        if len(ages) < 3:
            raise StatisticsError("At least 3 independent observations are required for age vs spending.")
        if float(np.ptp(ages)) == 0.0 or float(np.ptp(spends)) == 0.0:
            raise StatisticsError("Age and spending must both have non-zero variation.")

        norm_age = self._check_normality(ages, alpha_val)
        norm_spend = self._check_normality(spends, alpha_val)

        if norm_age["is_normal"] and norm_spend["is_normal"]:
            res = stats.pearsonr(ages, spends)
            test_name = "Pearson correlation test"
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            effect_name = "Pearson r"
            reason = (
                f"{independence_note} Both age (p={norm_age['p_value']:.4g}) and spending "
                f"(p={norm_spend['p_value']:.4g}) passed normality assumptions."
            )
        else:
            res = stats.spearmanr(ages, spends)
            test_name = "Spearman rank correlation test"
            statistic = float(res.statistic)
            p_value = float(res.pvalue)
            effect_name = "Spearman rho"
            reason = (
                f"{independence_note} Normality was not satisfied for both variables "
                f"(age normal={norm_age['is_normal']}, spending normal={norm_spend['is_normal']}), "
                f"so the rank-based Spearman test was selected."
            )

        effect_size = statistic
        r_squared = float(effect_size ** 2)
        reject = p_value < alpha_val
        decision = f"Reject H0 (p = {p_value:.4g} < alpha = {alpha_val})" if reject else f"Fail to reject H0 (p = {p_value:.4g} >= alpha = {alpha_val})"
        effect_interp = self._interpret_effect("r", effect_size)
        direction = "positive" if effect_size > 0 else ("negative" if effect_size < 0 else "zero")

        stat_interp = (
            f"Using {test_name} on n={len(ages)} independent customers, the linear/monotonic relationship "
            f"between age and spending {'is statistically significant' if reject else 'is not statistically significant'} "
            f"({effect_name}={effect_size:.4f} [{direction}, {effect_interp}], R^2={r_squared:.4f}, p={p_value:.4g})."
        )
        biz_interp = (
            f"Customer age shows a statistically significant {direction} {effect_interp} association with total spending "
            f"({r_squared * 100:.1f}% shared variance); age should be treated as a descriptive segmentation cue, not a causal driver."
            if reject
            else f"No statistically significant association was observed between customer age and total spending at alpha={alpha_val}."
        )

        return HypothesisTestResult(
            test_key="age_vs_spending",
            research_question="Is customer age associated with total customer spending (INR)?",
            null_hypothesis="H0: There is no linear/monotonic correlation between customer age and spending (correlation = 0).",
            alternative_hypothesis="H1: There is a non-zero correlation between customer age and spending (correlation != 0).",
            alpha=alpha_val,
            test_name=test_name,
            reason=reason,
            statistic=statistic,
            p_value=p_value,
            effect_size=effect_size,
            effect_size_name=effect_name,
            effect_size_interpretation=effect_interp,
            decision=decision,
            reject_null=reject,
            statistical_interpretation=stat_interp,
            business_interpretation=biz_interp,
            assumption_checks={
                "raw_rows": raw_rows,
                "independent_customers": len(ages),
                "independence": independence_note,
                "normality": {"age": norm_age, "spending": norm_spend},
                "r_squared": r_squared,
            },
        )

    def run_all_tests(
        self,
        df: pd.DataFrame,
        alpha: float | None = None,
    ) -> list[HypothesisTestResult]:
        """Run all four required hypothesis tests on an analytical DataFrame."""
        alpha_val = self._resolve_alpha(alpha)
        return [
            self.test_campaign_spending(df, alpha=alpha_val),
            self.test_gender_vs_category(df, alpha=alpha_val),
            self.test_city_spending(df, alpha=alpha_val),
            self.test_age_vs_spending(df, alpha=alpha_val),
        ]

    @staticmethod
    def _cohens_d(a: np.ndarray, b: np.ndarray, pooled: bool = True) -> float:
        mean_diff = float(np.mean(a) - np.mean(b))
        var_a = float(np.var(a, ddof=1))
        var_b = float(np.var(b, ddof=1))
        if pooled:
            n_a, n_b = len(a), len(b)
            pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / max(n_a + n_b - 2, 1)
            denom = float(np.sqrt(pooled_var))
        else:
            denom = float(np.sqrt((var_a + var_b) / 2.0))
        return (mean_diff / denom) if denom > 0.0 else 0.0

    @staticmethod
    def _eta_squared(groups: list[np.ndarray]) -> float:
        all_vals = np.concatenate(groups)
        grand_mean = float(np.mean(all_vals))
        ss_between = sum(len(g) * ((float(np.mean(g)) - grand_mean) ** 2) for g in groups)
        ss_total = float(np.sum((all_vals - grand_mean) ** 2))
        return float(ss_between / ss_total) if ss_total > 0.0 else 0.0
