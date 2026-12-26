# InsightX: AI-Powered Business Analytics Platform

**InsightX** is a modular, domain-agnostic web analytics platform built with Python, SQLite, Streamlit, pandas, SciPy, Plotly, pytest, and Docker. It replaces manual Excel reporting with an automated data-quality pipeline, normalized relational storage, assumption-checked statistical testing, interactive Indigo Analytics dashboards, and grounded Generative AI explanations.

---

## 1. Project Objective

Enable business analysts and leadership teams to ingest raw multi-table (or custom) datasets, automatically detect and resolve data-quality anomalies with full auditability, persist clean records in a normalized SQLite database, run descriptive and inferential statistics, visualize insights interactively, and query data in natural language without risking SQL injection, destructive writes, or AI hallucinated numbers.

## 2. Problem Statement

The organization collects customer, product, transaction, discount, location, and marketing campaign records but currently relies on manually prepared Excel workbooks. Manual workflows suffer from missing values, duplicate rows, mixed currency/date formats, inconsistent category spellings, statistical outliers, lack of formal hypothesis validation, and slow ad-hoc reporting. InsightX solves this end-to-end without hard-coding cities, products, campaigns, or totals.

## 3. Key Features

- **Automated Data Quality Pipeline (`src/data/`)**: Detects and repairs missing values (including placeholders like `"N/A"`, `"null"`, `"--"`), exact & primary-key duplicates, wrong data types (e.g. `"₹2,450.50"`, invalid dates/booleans), out-of-range/inverted-date invalid values, statistical outliers (dynamic IQR/MAD), and inconsistent category spellings, recording every decision in `CleaningLog`.
- **Normalized SQLite Layer (`src/database/`, `sql/`)**: 3NF schema (`locations`, `customers`, `products`, `discounts`, `campaigns`, `transactions`, `cleaning_logs`, and `vw_transaction_analytics`) with foreign keys, `CHECK` constraints, parameterized queries, and idempotent `ON CONFLICT` upserts.
- **Descriptive & Inferential Statistics (`src/statistics/`)**: Full univariate/bivariate metrics (`mean`, `median`, `mode`, `range`, `variance`, `std_dev`, `IQR`, `CV`, quartiles, percentiles, covariance, Pearson *r*, Spearman $\rho$), plus 4 assumption-checked hypothesis tests with customer-level independence, non-parametric fallbacks, effect sizes, configurable $\alpha$, and Markdown/JSON report generation (`ReportGenerator`).
- **Indigo Analytics Dashboard (`app/streamlit_app.py`, `src/visualization/`)**: 8-page Streamlit application featuring dynamic sidebar filters, KPI cards, CSV upload for unseen datasets, and 6 Plotly chart types (Bar, Line, Histogram, Box, Scatter, and diverging/sequential Heatmaps), each answering a stated business question.
- **Grounded GenAI & Read-Only NL-to-SQL (`src/genai/`)**:
  - **AI Data Analyst**: Python and SQLite compute every number (`VerifiedAnalyticsBrief`); Gemini only explains those verified numbers and never claims causation.
  - **Ask Your Data**: Translates natural language into a single `SELECT` (or `WITH` CTE), blocks `DROP`/`DELETE`/`UPDATE`/stacked queries via `SQLSafetyValidator`, and executes on a strict `mode=ro` SQLite connection with `conn.set_authorizer()`, row limits, and runtime timeouts.
- **Graceful Degradation Without API Key**: All data ingestion, SQLite analytics, statistics, hypothesis tests, visualizations, and the read-only SQL sandbox work with zero API key configured.

## 4. Technology Stack

| Layer | Technologies |
|---|---|
| Language & Runtime | Python 3.12+ |
| Data Processing | `pandas`, `numpy`, `pyarrow` |
| Statistics & Hypothesis Testing | `scipy.stats` (Shapiro-Wilk, Levene, t-test, Welch, Mann-Whitney U, Chi-square, Fisher, ANOVA, Kruskal-Wallis, Pearson, Spearman) |
| Database | SQLite 3 (`PRAGMA foreign_keys = ON`, `ON CONFLICT` upserts, `set_authorizer`) |
| Visualization | `plotly` (custom `indigo_analytics` template) |
| Web UI | `streamlit` (Indigo Analytics theme via `.streamlit/config.toml` + centralized CSS) |
| Generative AI | `google-genai` (Gemini API via `GEMINI_API_KEY` environment variable) |
| Testing & Containerization | `pytest`, `Docker` |

## 5. System Architecture

![InsightX System Architecture](docs/architecture.png)

For detailed module notes, see [docs/step1_architecture.md](docs/step1_architecture.md), [docs/step2_database.md](docs/step2_database.md), [docs/step3_statistics.md](docs/step3_statistics.md), and [docs/step4_app_and_genai.md](docs/step4_app_and_genai.md).

## 6. Database Schema & ER Diagram

![InsightX ER Diagram](docs/er_diagram.png)

- **DDL & View**: [sql/schema.sql](sql/schema.sql)
- **Analytical Queries (`JOIN`, `WHERE`, `GROUP BY`, `HAVING`, `CASE`, subqueries, CTEs, window functions)**: [sql/queries.sql](sql/queries.sql)
- **Mermaid ER Source**: [docs/er_diagram.md](docs/er_diagram.md)

## 7. Installation Instructions

```bash
git clone <your-repo-url>
cd InsightX_utkarsh_minds
python -m venv .venv
# To activate
# Windows PowerShell: .venv\Scripts\Activate.ps1 or .venv\scripts\activate 
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Optional: set `GEMINI_API_KEY` inside `.env` (never commit `.env` to Git).

## 8. How to Run the Application

### Local Execution
```bash
# 1. Generate seeded multi-month INR dummy data (with deliberate anomalies)
python -m src.data.generate_dummy_data --months 15 --seed 42

# 2. Clean raw data and load normalized SQLite database (safe on repeated runs)
python -m src.database.pipeline

# 3. Launch Streamlit (http://localhost:8501)
streamlit run app/streamlit_app.py

# 4. Run full pytest suite
python -m pytest -v
```

### Docker Execution
The `Dockerfile` copies `.streamlit/`, pre-generates the seeded dataset, and builds `database/insightx.db` at image build time while excluding `.env` via `.dockerignore`.

```bash
# Build image
docker build -t insightx .

# Run without API key (all core pages + read-only SQL sandbox work)
docker run -p 8501:8501 insightx

# Run with Gemini API key passed securely at runtime via --env-file
docker run -p 8501:8501 --env-file .env insightx
```

## 9. Application Pages & Screenshot Placeholders

| Page | Purpose | Screenshot Placeholder |
|---|---|---|
| **Home** | Active dataset KPIs, CSV upload & cleaning audit, reset to default | `![Home Page](docs/screenshots/01_home.png)` |
| **Executive Dashboard** | Date/region/city/category/segment filters, KPI cards, revenue bar/line/heatmap | `![Executive Dashboard](docs/screenshots/02_executive_dashboard.png)` |
| **Data Explorer** | Table/view browser, search filter, CSV download, schema & missingness | `![Data Explorer](docs/screenshots/03_data_explorer.png)` |
| **Statistical Analysis** | Mean, median, mode, IQR, CV, quartiles, percentiles, covariance, correlation heatmap | `![Statistical Analysis](docs/screenshots/04_statistical_analysis.png)` |
| **Hypothesis Testing** | Interactive $\alpha$ slider, 4 assumption-checked tests with effect sizes & interpretations | `![Hypothesis Testing](docs/screenshots/05_hypothesis_testing.png)` |
| **Visualization** | 6-chart gallery + custom builder answering stated business questions | `![Visualization](docs/screenshots/06_visualization.png)` |
| **AI Data Analyst** | Grounded Gemini narration from Python/SQLite `VerifiedAnalyticsBrief` + report export | `![AI Data Analyst](docs/screenshots/07_ai_analyst.png)` |
| **Ask Your Data** | NL -> validated single `SELECT` -> read-only SQLite -> table & auto-chart | `![Ask Your Data](docs/screenshots/08_ask_your_data.png)` |

## 10. Data Cleaning Decisions

1. **Placeholder Standardization**: Tokens like `""`, `"N/A"`, `"null"`, `"none"`, `"--"` are converted to `NA` before type coercion.
2. **Duplicates**: Exact duplicate rows are dropped keeping the first occurrence; primary-key duplicates keep the row with the highest non-null field completeness.
3. **Type Coercion**: Currency strings (e.g., `"₹2,450.50"`) strip currency symbols/commas before numeric parsing; unparseable numeric/date/boolean tokens become `NA` and are logged.
4. **Domain & Date Integrity**: Negative prices/quantities/budgets, percentage discounts outside `[0, 100]`, and rows where `end_date < start_date` are nullified/clipped per `ColumnRule` / `DateOrderRule` before imputation.
5. **Dynamic Category Normalization**: Variants are grouped by normalized fingerprint (lowercasing, whitespace collapse, hyphen/underscore normalization, `&` vs `and`, dotted acronyms) and mapped to the cleanest frequent label—zero hard-coded category dictionaries.
6. **Outliers**: Detected dynamically using IQR (`1.5 * IQR`) or MAD (`3.5 * MAD`), flagged in `is_outlier_<col>`, and winsorized while respecting column minimums (never creating negative amounts).

## 11. Statistical Methodology

- **Descriptive Metrics**: Sample variance and standard deviation (`ddof=1`), quartiles (`25%`, `50%`, `75%`), IQR, CV ($\sigma / \mu$), sample covariance, Pearson *r*, and Spearman $\rho$.
- **Independence Enforcement**: All customer-level hypothesis tests aggregate transaction rows to **one independent observation per customer** before testing.
- **Assumption-Driven Routing**:
  - *Campaign Spending (2 groups)*: Shapiro-Wilk + Levene -> Student's t-test / Welch's t-test / Mann-Whitney U (Cohen's *d* or rank-biserial *r*).
  - *Gender vs Category*: Cochran expected-frequency check -> Pearson Chi-square / Fisher's exact ($2 \times 2$) / Monte Carlo Chi-square (Cramér's *V*).
  - *Spending Across Cities (k groups)*: Shapiro-Wilk + Levene -> One-way ANOVA / Welch's ANOVA / Kruskal-Wallis H ($\eta^2$ or $\epsilon^2$).
  - *Age vs Spending*: Shapiro-Wilk on both -> Pearson *r* / Spearman $\rho$.
- **Non-Causal Reporting**: Business interpretations explicitly frame significant findings as statistical associations rather than causal proof.

## 12. GenAI Architecture & Security

- **Zero Number Invention (`AIDataAnalyst`)**: Python and SQLite compute all KPIs, SQL summaries, descriptive stats, and hypothesis results into `VerifiedAnalyticsBrief` first; Gemini is strictly instructed to cite only numbers present in the JSON brief.
- **Defense-in-Depth NL-to-SQL (`AskYourDataEngine`)**:
  1. `SQLSafetyValidator` strips comments/literals, rejects stacked statements (`;`), and blocks non-`SELECT` keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `PRAGMA`, etc.).
  2. `ReadOnlySQLExecutor` opens SQLite with `?mode=ro` URI and attaches `conn.set_authorizer()` allowing only `SQLITE_READ`, `SQLITE_SELECT`, safe `SQLITE_FUNCTION`, and `SQLITE_RECURSIVE`.
  3. Queries are wrapped in an outer `LIMIT` (`max_rows=200`) and interrupted if runtime exceeds `timeout_seconds=2.0`.

## 13. Limitations

- **Observational Data**: Historical transaction data cannot establish causal impact of marketing campaigns or demographics without randomized experiments.
- **Single-Node SQLite**: Designed for single-server analytical workloads and moderate dataset sizes rather than high-concurrency multi-writer OLTP traffic.
- **In-Memory Analytics Views**: Large datasets beyond hundreds of thousands of rows should use server-side SQL aggregation rather than loading full views into Streamlit memory.
- **LLM Dependency for NL Features**: Natural-language explanation and NL-to-SQL translation require an active `GEMINI_API_KEY` and network access (though the rest of the platform works offline).

## 14. Future Enhancements

- Post-hoc pairwise tests (Tukey HSD / Dunn's test with Holm-Bonferroni correction) following significant multi-group ANOVA/Kruskal-Wallis results.
- Scheduled automated data refresh & anomaly alerting via email/Slack.
- Support for PostgreSQL/DuckDB backends and role-based user authentication.
- Automated PDF/HTML executive report export with embedded Plotly snapshots.
