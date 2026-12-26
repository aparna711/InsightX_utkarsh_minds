"""Tests with known mathematical answers for StatisticalAnalyzer and HypothesisTester."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.generate_dummy_data import generate_dummy_dataset
from src.database.pipeline import DatabasePipeline
from src.exceptions import StatisticsError
from src.statistics.descriptive import StatisticalAnalyzer
from src.statistics.hypothesis import HypothesisTester


def test_descriptive_stats_match_known_mathematical_values() -> None:
    analyzer = StatisticalAnalyzer()
    data = pd.Series([2, 4, 4, 4, 5, 5, 7, 9], name="order_qty")
    res = analyzer.describe_series(data, percentiles=(10, 25, 50, 75, 90))

    assert res.count == 8
    assert res.missing_count == 0
    assert res.mean == pytest.approx(5.0)
    assert res.median == pytest.approx(4.5)
    assert res.modes == (4.0,)
    assert res.mode_count == 3
    assert res.minimum == pytest.approx(2.0)
    assert res.maximum == pytest.approx(9.0)
    assert res.value_range == pytest.approx(7.0)
    assert res.variance == pytest.approx(32.0 / 7.0)
    assert res.std_dev == pytest.approx(math.sqrt(32.0 / 7.0))
    assert res.quartiles["q1"] == pytest.approx(4.0)
    assert res.quartiles["q2"] == pytest.approx(4.5)
    assert res.quartiles["q3"] == pytest.approx(5.5)
    assert res.iqr == pytest.approx(1.5)
    assert res.coefficient_of_variation == pytest.approx(math.sqrt(32.0 / 7.0) / 5.0)
    assert set(res.percentiles.keys()) == {10.0, 25.0, 50.0, 75.0, 90.0}

    # Multimodal tie
    tied = analyzer.describe_series([1, 1, 2, 2, 3])
    assert tied.modes == (1.0, 2.0)
    assert tied.mode_count == 2


def test_bivariate_covariance_pearson_and_spearman_known_values() -> None:
    analyzer = StatisticalAnalyzer()

    # Exact linear y = 2x
    biv = analyzer.analyze_bivariate([1, 2, 3, 4, 5], [2, 4, 6, 8, 10], "x", "y")
    assert biv.sample_size == 5
    assert biv.covariance == pytest.approx(5.0)
    assert biv.pearson_r == pytest.approx(1.0)
    assert biv.spearman_rho == pytest.approx(1.0)
    assert biv.pearson_p_value < 0.001

    # Strictly monotonic non-linear y = x^2
    mono = analyzer.analyze_bivariate([1, 2, 3, 4, 5], [1, 4, 9, 16, 25], "x", "x_sq")
    assert mono.spearman_rho == pytest.approx(1.0)
    assert 0.9 < mono.pearson_r < 1.0


def test_statistical_analyzer_error_cases() -> None:
    analyzer = StatisticalAnalyzer()
    with pytest.raises(StatisticsError, match="no valid finite"):
        analyzer.describe_series(["abc", None])

    with pytest.raises(StatisticsError, match="equal length"):
        analyzer.analyze_bivariate([1, 2, 3], [1, 2])


def test_hypothesis_campaign_spending_parametric_welch_and_nonparametric() -> None:
    rng = np.random.default_rng(42)

    # 1. Normal + equal variance -> Student's independent t-test
    df_student = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(60)],
            "campaign_name": ["Alpha"] * 30 + ["Beta"] * 30,
            "total_amount_inr": np.concatenate(
                [rng.normal(1000, 100, 30), rng.normal(1400, 100, 30)]
            ),
        }
    )
    tester = HypothesisTester(alpha=0.05)
    res_student = tester.test_campaign_spending(df_student, "Alpha", "Beta")
    assert res_student.test_name == "Student's independent t-test"
    assert res_student.reject_null is True
    assert res_student.p_value < 0.001
    assert res_student.effect_size_name == "Cohen's d"
    assert abs(res_student.effect_size) > 1.0

    # 2. Normal + unequal variance -> Welch's t-test
    df_welch = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(60)],
            "campaign_name": ["Alpha"] * 30 + ["Beta"] * 30,
            "total_amount_inr": np.concatenate(
                [rng.normal(1000, 15, 30), rng.normal(1200, 250, 30)]
            ),
        }
    )
    res_welch = tester.test_campaign_spending(df_welch, "Alpha", "Beta")
    assert res_welch.test_name == "Welch's t-test"
    assert res_welch.reject_null is True

    # 3. Skewed non-normal -> Mann-Whitney U test + repeated customer independence check
    df_skewed = pd.DataFrame(
        {
            "customer_id": [f"C{i % 25}" for i in range(50)] + [f"D{i % 25}" for i in range(50)],
            "campaign_name": ["Alpha"] * 50 + ["Beta"] * 50,
            "total_amount_inr": np.concatenate(
                [rng.exponential(500, 50), rng.exponential(2500, 50)]
            ),
        }
    )
    res_mw = tester.test_campaign_spending(df_skewed, "Alpha", "Beta")
    assert res_mw.test_name == "Mann-Whitney U test"
    assert res_mw.assumption_checks["group_summaries"]["Alpha"]["n"] == 25
    assert res_mw.assumption_checks["group_summaries"]["Beta"]["n"] == 25
    assert res_mw.reject_null is True


def test_hypothesis_gender_vs_category_chi2_and_fisher() -> None:
    # Strong known association (Chi-square) with repeated transactions collapsed to 1 row/customer
    rows = []
    for i in range(40):
        # Each customer has 2 rows to ensure customer-level deduplication works
        rows.extend(
            [
                {"customer_id": f"M{i}", "gender": "Male", "category": "Tech", "total_amount_inr": 1000},
                {"customer_id": f"M{i}", "gender": "Male", "category": "Tech", "total_amount_inr": 500},
            ]
        )
    for i in range(40):
        rows.append({"customer_id": f"F{i}", "gender": "Female", "category": "Fashion", "total_amount_inr": 900})
    for i in range(5):
        rows.append({"customer_id": f"M_f{i}", "gender": "Male", "category": "Fashion", "total_amount_inr": 400})
        rows.append({"customer_id": f"F_t{i}", "gender": "Female", "category": "Tech", "total_amount_inr": 400})

    df = pd.DataFrame(rows)
    tester = HypothesisTester(alpha=0.05)
    res = tester.test_gender_vs_category(df)

    assert res.test_name == "Pearson's Chi-square test of independence"
    assert res.assumption_checks["independent_customers"] == 90
    assert res.reject_null is True
    assert res.effect_size_name == "Cramer's V"
    assert res.effect_size > 0.6

    # Sparse 2x2 table -> Fisher's exact test (min expected = 3.5 < 5, Fisher p ~ 0.029)
    sparse_df = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(14)],
            "gender": ["Male"] * 7 + ["Female"] * 7,
            "category": ["A"] * 6 + ["B"] * 1 + ["A"] * 1 + ["B"] * 6,
        }
    )
    res_fisher = tester.test_gender_vs_category(sparse_df)
    assert res_fisher.test_name == "Fisher's exact test"
    assert res_fisher.reject_null is True


def test_hypothesis_city_spending_anova_welch_and_kruskal() -> None:
    rng = np.random.default_rng(7)

    # 1. Normal + equal variance -> One-way ANOVA
    df_anova = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(90)],
            "city": ["CityA"] * 30 + ["CityB"] * 30 + ["CityC"] * 30,
            "total_amount_inr": np.concatenate(
                [rng.normal(500, 50, 30), rng.normal(700, 50, 30), rng.normal(900, 50, 30)]
            ),
        }
    )
    tester = HypothesisTester(alpha=0.05)
    res_anova = tester.test_city_spending(df_anova)
    assert res_anova.test_name == "One-way ANOVA"
    assert res_anova.reject_null is True
    assert res_anova.effect_size_name == "Eta-squared"
    assert res_anova.effect_size > 0.7

    # 2. Normal + unequal variance -> Welch's ANOVA
    df_welch = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(90)],
            "city": ["CityA"] * 30 + ["CityB"] * 30 + ["CityC"] * 30,
            "total_amount_inr": np.concatenate(
                [rng.normal(500, 10, 30), rng.normal(700, 200, 30), rng.normal(900, 400, 30)]
            ),
        }
    )
    res_welch = tester.test_city_spending(df_welch)
    assert res_welch.test_name == "Welch's ANOVA"
    assert res_welch.reject_null is True

    # 3. Non-normal -> Kruskal-Wallis H-test
    df_kw = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(90)],
            "city": ["CityA"] * 30 + ["CityB"] * 30 + ["CityC"] * 30,
            "total_amount_inr": np.concatenate(
                [rng.exponential(200, 30), rng.exponential(800, 30), rng.exponential(2500, 30)]
            ),
        }
    )
    res_kw = tester.test_city_spending(df_kw)
    assert res_kw.test_name == "Kruskal-Wallis H-test"
    assert res_kw.effect_size_name == "Epsilon-squared"
    assert res_kw.reject_null is True


def test_hypothesis_age_vs_spending_pearson_spearman_and_alpha_override() -> None:
    rng = np.random.default_rng(101)

    # Normal age & normal spending with positive linear correlation -> Pearson
    ages = rng.normal(38, 8, 60)
    spending = 150.0 * ages + rng.normal(0, 300, 60)
    df_norm = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(60)],
            "age": ages,
            "total_amount_inr": spending,
        }
    )
    tester = HypothesisTester(alpha=0.05)
    res_pearson = tester.test_age_vs_spending(df_norm)
    assert res_pearson.test_name == "Pearson correlation test"
    assert res_pearson.reject_null is True
    assert res_pearson.effect_size > 0.8

    # Skewed spending -> Spearman
    df_skew = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(50)],
            "age": np.linspace(20, 65, 50),
            "total_amount_inr": np.exp(np.linspace(5, 10, 50)),
        }
    )
    res_spearman = tester.test_age_vs_spending(df_skew)
    assert res_spearman.test_name == "Spearman rank correlation test"
    assert res_spearman.effect_size == pytest.approx(1.0)
    assert res_spearman.reject_null is True

    # User-configurable alpha flips decision when alpha < p_value < default_alpha
    # Use a mild shift (+16) so p is strictly between 0.01 and 0.05
    df_alpha = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(20)],
            "campaign_name": ["A"] * 10 + ["B"] * 10,
            "total_amount_inr": [100, 105, 110, 115, 120, 125, 130, 135, 140, 145]
            + [116, 121, 126, 131, 136, 141, 146, 151, 156, 161],
        }
    )
    res_05 = tester.test_campaign_spending(df_alpha, "A", "B", alpha=0.05)
    res_01 = tester.test_campaign_spending(df_alpha, "A", "B", alpha=0.01)
    assert res_05.p_value == pytest.approx(res_01.p_value)
    assert 0.01 < res_05.p_value < 0.05
    assert res_05.reject_null is True
    assert res_01.reject_null is False


def test_end_to_end_statistics_on_generated_sqlite_view(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "stats.db"
    generate_dummy_dataset(output_dir=raw_dir, seed=42, months=12, n_customers=120, n_transactions=800)

    pipeline = DatabasePipeline(db_path=db_path)
    pipeline.run_from_directory(raw_dir=raw_dir, run_id="stats_e2e")
    analytics_df = pipeline.db_manager.fetch_dataframe("SELECT * FROM vw_transaction_analytics;")

    analyzer = StatisticalAnalyzer()
    summaries = analyzer.describe_dataframe(
        analytics_df,
        columns=["total_amount_inr", "quantity", "customer_age"],
    )
    assert set(summaries.keys()) == {"total_amount_inr", "quantity", "customer_age"}
    matrices = analyzer.correlation_matrices(
        analytics_df,
        columns=["total_amount_inr", "quantity", "customer_age"],
    )
    assert set(matrices.keys()) == {"covariance", "pearson", "spearman"}

    tester = HypothesisTester(alpha=0.05)
    results = tester.run_all_tests(analytics_df, alpha=0.05)
    assert len(results) == 4
    for res in results:
        payload = res.to_dict()
        for key in (
            "research_question",
            "H0",
            "H1",
            "alpha",
            "test",
            "reason",
            "statistic",
            "p_value",
            "effect_size",
            "decision",
            "statistical_interpretation",
            "business_interpretation",
        ):
            assert payload[key] is not None
        assert len(res.business_interpretation) > 20
        biz_lower = res.business_interpretation.lower()
        assert "caused by" not in biz_lower
        assert "causes " not in biz_lower
