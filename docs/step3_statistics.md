# InsightX — Step 3 Architecture: Descriptive Statistics & Hypothesis Testing

## `StatisticalAnalyzer` (`src/statistics/descriptive.py`)

Computes univariate and bivariate summaries without hard-coded columns or thresholds:
- **Central tendency**: `mean`, `median`, `modes` (supports ties)
- **Spread**: `minimum`, `maximum`, `value_range`, `variance` (`ddof=1`), `std_dev` (`ddof=1`), `iqr`, `coefficient_of_variation`
- **Position**: `quartiles` (`Q1`, `Q2`, `Q3`) and configurable `percentiles`
- **Bivariate / Matrices**: sample `covariance`, `pearson_r` (+ p-value), and `spearman_rho` (+ p-value)

## `HypothesisTester` (`src/statistics/hypothesis.py`)

Implements the 4 required hypothesis tests with user-configurable `alpha` (`0 < alpha < 1`), assumption checks, non-parametric fallbacks, effect sizes, and strictly non-causal business interpretations:

| Question | Independence Handling | Assumption Checks | Selected Tests | Effect Size |
|---|---|---|---|---|
| **(a) Spending between two campaigns** | Aggregated to 1 row per customer; overlapping customers isolated/assigned to primary campaign | Shapiro-Wilk normality + Levene variance test | Student's t-test / Welch's t-test / Mann-Whitney U | Cohen's *d* or Rank-biserial *r* |
| **(b) Gender vs product category** | Collapsed to 1 primary category per customer | Cochran's expected cell-frequency check | Pearson Chi-square / Fisher's exact (2×2) / Monte Carlo Chi-square | Cramér's *V* |
| **(c) Spending across cities** | Aggregated to 1 total spend & primary city per customer | Shapiro-Wilk normality + Levene variance test | One-way ANOVA / Welch's ANOVA / Kruskal-Wallis H | $\eta^2$ or $\epsilon^2$ |
| **(d) Age vs spending** | Aggregated to 1 `(age, total_spend)` row per customer | Shapiro-Wilk normality on both variables | Pearson *r* / Spearman $\rho$ | *r* or $\rho$ (plus $R^2$) |
