"""Evaluation Challenge test: completely unseen second dataset end-to-end without code changes."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT
from src.database.pipeline import DatabasePipeline
from src.genai.analyst import AIAnalyst, AskYourDataEngine, BaseGenAIService
from src.statistics.descriptive import StatisticalAnalyzer
from src.statistics.hypothesis import HypothesisTester
from src.statistics.report import ReportGenerator
from src.visualization.charts import VisualizationManager


def _create_second_unseen_dataset(raw_dir: Path) -> None:
    """Create a second dirty multi-month 6-table dataset with brand-new entities and dates."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)

    locations = pd.DataFrame(
        [
            ("L-101", "Osaka", "Kansai", "East Asia", "Alpha", True),
            ("L-102", "  osaka ", "Kansai", "East Asia", "Alpha", True),  # duplicate PK variant? keep distinct PK below
            ("L-103", "Zurich", "Zurich", "Central Europe", "Alpha", True),
            ("L-104", "Toronto", "Ontario", "North America", "Beta", True),
            ("L-105", "Nairobi", "Nairobi", "East Africa", "Beta", False),
            ("L-106", "Santiago", "Metropolitan", "South America", "Gamma", True),
            ("L-107", "Melbourne", "Victoria", "Oceania", "Alpha", True),
        ],
        columns=["location_id", "city", "state", "region", "tier", "delivery_hub_active"],
    )
    # Fix L-102 to test PK duplicate on L-101 + inconsistent city casing on L-103
    locations.loc[1, "location_id"] = "L-101"
    locations.loc[2, "city"] = "  ZURICH  "
    locations.loc[4, "tier"] = "N/A"
    locations.to_csv(raw_dir / "locations.csv", index=False)

    loc_ids = ["L-101", "L-103", "L-104", "L-105", "L-106", "L-107"]
    cust_rows = []
    for i in range(1, 91):
        cust_rows.append(
            {
                "customer_id": f"C-{i:04d}",
                "customer_name": f"Client {i}",
                "email": f"client{i}@global.org" if i % 15 != 0 else "N/A",
                "gender": ["Female", "Male", "Non-Binary"][i % 3],
                "age": int(rng.integers(21, 65)) if i != 5 else -10,
                "segment": ["Lab", "lab ", "Enterprise", "Academic"][i % 4],
                "location_id": loc_ids[i % len(loc_ids)],
                "signup_date": (date(2026, 6, 1) + timedelta(days=i)).isoformat(),
                "loyalty_points": int(rng.integers(100, 1200)) if i != 10 else 250000,
            }
        )
    customers = pd.DataFrame(cust_rows)
    customers = pd.concat([customers, customers.iloc[[0]]], ignore_index=True)  # exact dup
    customers.to_csv(raw_dir / "customers.csv", index=False)

    prod_specs = [
        ("PR-01", "Telemetry Drone", "Aerospace", "UAV", 12000.0, 18500.0),
        ("PR-02", "Graphene Battery", "Clean Energy", "Storage", 4500.0, 7200.0),
        ("PR-03", "Cryo Filter", "Biotech", "Filtration", 3200.0, 5400.0),
        ("PR-04", "LIDAR Beacon", "aerospace ", "Sensors", 6500.0, 9900.0),
        ("PR-05", "Hydro Cell", "Clean-Energy", "Cells", 2800.0, 4900.0),
        ("PR-06", "Spectro Lens", "Biotech", "Optics", 5100.0, 8400.0),
    ]
    products = pd.DataFrame(
        [
            {
                "product_id": pid,
                "product_name": pname,
                "category": cat,
                "sub_category": sub,
                "unit_cost_inr": cost,
                "unit_price_inr": price,
                "stock_qty": 100,
            }
            for pid, pname, cat, sub, cost, price in prod_specs
        ]
    ).astype(object)
    products.loc[2, "unit_price_inr"] = "₹5,400.00"
    products.to_csv(raw_dir / "products.csv", index=False)

    discounts = pd.DataFrame(
        [
            ("DS-1", "ORBIT10", "Percentage", 10.0, 1000.0, "2027-01-01", "2028-12-31", True),
            ("DS-2", "SOLAR15", "Percentage", 15.0, 2000.0, "2027-01-01", "2028-12-31", True),
        ],
        columns=[
            "discount_id",
            "discount_code",
            "discount_type",
            "discount_value",
            "min_order_inr",
            "start_date",
            "end_date",
            "is_active",
        ],
    )
    discounts.to_csv(raw_dir / "discounts.csv", index=False)

    campaigns = pd.DataFrame(
        [
            ("CM-1", "Orbit Expo 2027", "Tech Conference", "Enterprise", 250000.0, 180000.0, "2027-01-01", "2027-08-31", "Completed"),
            ("CM-2", "CleanGrid Summit", "tech conference ", "Lab", 300000.0, 210000.0, "2027-07-01", "2028-02-28", "Active"),
        ],
        columns=[
            "campaign_id",
            "campaign_name",
            "channel",
            "target_segment",
            "budget_inr",
            "spend_inr",
            "start_date",
            "end_date",
            "status",
        ],
    )
    campaigns.to_csv(raw_dir / "marketing_campaigns.csv", index=False)

    txn_rows = []
    start_dt = date(2027, 1, 1)
    for i in range(1, 361):
        d = start_dt + timedelta(days=int(rng.integers(0, 420)))
        pid, _, _, _, _, price = prod_specs[i % len(prod_specs)]
        qty = int(rng.choice([1, 1, 2, 3]))
        disc_id = "DS-1" if i % 2 == 0 else "DS-2"
        disc_pct = 10.0 if disc_id == "DS-1" else 15.0
        camp_id = "CM-1" if i % 2 == 0 else "CM-2"
        total = round(qty * price * (1.0 - disc_pct / 100.0), 2)
        txn_rows.append(
            {
                "transaction_id": f"T-{i:05d}",
                "transaction_date": d.isoformat(),
                "customer_id": f"C-{(i % 90) + 1:04d}",
                "product_id": pid,
                "location_id": loc_ids[i % len(loc_ids)],
                "discount_id": disc_id,
                "campaign_id": camp_id,
                "quantity": qty,
                "unit_price_inr": price,
                "discount_pct": disc_pct,
                "total_amount_inr": total,
                "payment_method": ["Crypto Wallet", "crypto wallet ", "Bank Wire", "BANK-WIRE"][i % 4],
                "order_status": ["Completed", "completed ", "Returned"][i % 3 if i % 7 == 0 else 0],
            }
        )
    txns = pd.DataFrame(txn_rows).astype(object)
    txns.loc[5, "quantity"] = -4  # invalid negative
    txns.loc[10, "unit_price_inr"] = "₹9,900"  # string currency
    txns.loc[15, "unit_price_inr"] = np.nan  # missing
    txns.loc[20, "unit_price_inr"] = 950000.0  # outlier
    txns.loc[25, "total_amount_inr"] = 1900000.0  # outlier
    txns = pd.concat([txns, txns.iloc[[2, 3]]], ignore_index=True)  # exact dups
    txns.to_csv(raw_dir / "transactions.csv", index=False)


def test_second_unseen_dataset_works_end_to_end_without_code_changes(tmp_path: Path) -> None:
    raw_dir = tmp_path / "second_dataset_raw"
    db_path = tmp_path / "second_dataset.db"
    _create_second_unseen_dataset(raw_dir)

    pipeline = DatabasePipeline(db_path=db_path)
    res = pipeline.run_from_directory(raw_dir=raw_dir, run_id="eval_challenge")

    assert res.db_table_counts["locations"] == 6
    assert res.db_table_counts["customers"] == 90
    assert res.db_table_counts["products"] == 6
    assert res.db_table_counts["transactions"] == 360

    analytics_df = pipeline.db_manager.fetch_dataframe("SELECT * FROM vw_transaction_analytics;")
    assert set(analytics_df["city"].unique()) == {"Osaka", "Zurich", "Toronto", "Nairobi", "Santiago", "Melbourne"}
    assert analytics_df["transaction_month"].str.startswith(("2027-", "2028-")).all()

    # Descriptive & hypothesis testing on new dataset
    stats_summary = StatisticalAnalyzer().describe_dataframe(analytics_df, columns=["total_amount_inr", "quantity"])
    assert stats_summary["total_amount_inr"].count == 360

    hyp_results = HypothesisTester(alpha=0.05).run_all_tests(analytics_df)
    assert len(hyp_results) == 4

    # VisualizationManager on new dataset
    viz = VisualizationManager()
    cat_agg = analytics_df.groupby("category", as_index=False)["total_amount_inr"].sum()
    fig = viz.bar(cat_agg, "category", "total_amount_inr", "Which unseen category leads?")
    assert fig is not None

    # Grounded AIAnalyst + ReportGenerator + Read-only AskYourDataEngine
    analyst = AIAnalyst()
    assert isinstance(analyst, BaseGenAIService)
    brief = analyst.build_verified_brief(pipeline.db_manager, analytics_df)
    assert len(brief.top_products) > 0
    assert brief.latest_month_comparison["latest_month"].startswith("2028-")

    report_md = ReportGenerator().generate_markdown(brief, cleaning_log=res.cleaning_log)
    assert "Verified Business Analytics Report" in report_md
    assert "Data Quality Audit Summary" in report_md

    ask_res = AskYourDataEngine(db_path=db_path).run_sql_and_chart(
        "SELECT city, ROUND(SUM(total_amount_inr), 2) AS revenue_inr FROM vw_transaction_analytics GROUP BY city ORDER BY revenue_inr DESC",
        "Which city generated the highest revenue?",
    )
    assert set(ask_res.execution.dataframe["city"]) == {"Osaka", "Zurich", "Toronto", "Nairobi", "Santiago", "Melbourne"}


def test_docker_and_artifacts_requirements_present() -> None:
    assert (PROJECT_ROOT / "docs" / "architecture.png").exists()
    assert (PROJECT_ROOT / "docs" / "er_diagram.png").exists()
    assert (PROJECT_ROOT / "docs" / "er_diagram.md").exists()

    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".env" in dockerignore
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore

    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "generate_dummy_data" in dockerfile
    assert "src.database.pipeline" in dockerfile
    assert ".streamlit/" in dockerfile
