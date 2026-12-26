# InsightX — Step 4 Architecture: Indigo Analytics UI, Visualizations & Grounded GenAI

## Indigo Analytics Theme
- **`.streamlit/config.toml`**: Configures base Streamlit light theme (`#4F46E5` primary, `#F8FAFC` page background, `#FFFFFF` cards, `#0F172A` text).
- **`src/visualization/theme.py`**: Single source of truth for CSS, KPI cards, accessible icon+text status badges, Plotly template (`indigo_analytics`), ordered `CHART_COLORS`, diverging correlation colorscale (blue-white-red centered at 0), and sequential indigo colorscale.
- **`Dockerfile`**: Explicitly copies `.streamlit/` and serves `app/streamlit_app.py`.

## Charts (`src/visualization/charts.py`)
Implements Bar, Line, Histogram, Box, Scatter, and Heatmap (both correlation diverging & amount/count sequential) builders, each displaying its stated business question.

## Grounded GenAI & Read-Only SQL (`src/genai/`)
- **`AIDataAnalyst`**: Computes all KPIs, SQL queries, descriptive stats, and hypothesis tests in Python/SQLite first (`VerifiedAnalyticsBrief`), then prompts Gemini strictly to narrate those verified values without inventing numbers or causal claims.
- **`AskYourDataEngine` & `ReadOnlySQLExecutor`**:
  - Validates generated SQL (`SQLSafetyValidator`) to permit only a single `SELECT` (including `WITH` CTEs) and reject `DROP`, `DELETE`, `UPDATE`, `INSERT`, `PRAGMA`, comments/stacked queries.
  - Executes against SQLite opened in `mode=ro` URI mode with `conn.set_authorizer()` allowing only read/select/safe-function operations, plus row limits (`max_rows=200`) and runtime progress-handler timeout (`timeout_seconds=2.0`).
- Reads `GEMINI_API_KEY` from environment; all core analytics, visualizations, and read-only SQL sandbox features remain functional when the key is unset.
