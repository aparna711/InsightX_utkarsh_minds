# InsightX: AI-Powered Business Analytics Platform

InsightX is a modular web-based analytics platform built with Python, SQLite, Streamlit, pandas, SciPy, Plotly, pytest, and Docker.

## Project Structure

```text
InsightX_utkarsh_minds/
├── app/                     # Streamlit application entry point (expanded in Steps 4–5)
├── src/
│   ├── config.py            # Environment-backed paths & defaults
│   ├── exceptions.py        # Custom InsightX exception hierarchy
│   ├── data/                # Step 1: Data generation, loading, validation, cleaning & logs
│   ├── database/            # Step 2: SQLite loader, DatabaseManager & ETL pipeline
│   ├── statistics/          # Step 3: StatisticalAnalyzer & HypothesisTester (SciPy)
│   ├── visualization/       # Step 4: Indigo Analytics theme & Plotly chart builders
│   └── genai/               # Step 4: Verified AI Data Analyst & Read-Only Ask Your Data
├── .streamlit/              # Streamlit Indigo Analytics base theme config
├── sql/                     # SQL schemas and analytical queries
├── database/                # Local SQLite database directory
├── data/
│   ├── raw/                 # Raw input datasets (CSV/JSON/Parquet)
│   └── processed/           # Cleaned outputs and cleaning_log.json
├── docs/                    # Architecture & design documentation
├── tests/                   # pytest test suite
├── Dockerfile
├── requirements.txt
├── .env.example
└── .gitignore
```

## Quick Start (Step 1)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate seeded multi-month INR (`₹`) dummy data (with deliberate anomalies):
   ```bash
   python -m src.data.generate_dummy_data --months 15 --seed 42
   ```
3. Run the ETL pipeline to clean raw data and populate SQLite (`database/insightx.db`):
   ```bash
   python -m src.database.pipeline
   ```
4. Launch the Streamlit application:
   ```bash
   streamlit run app/streamlit_app.py
   ```
5. Run the test suite:
   ```bash
   python -m pytest -v
   ```
