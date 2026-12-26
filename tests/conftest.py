"""Shared pytest fixtures for InsightX Step 1 tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.generate_dummy_data import generate_dummy_dataset


@pytest.fixture()
def generated_dataset_dir(tmp_path: Path) -> Path:
    """Create a seeded multi-month dummy dataset in a temporary directory."""
    generate_dummy_dataset(
        output_dir=tmp_path,
        seed=123,
        months=14,
        n_customers=60,
        n_products=25,
        n_transactions=400,
    )
    return tmp_path


@pytest.fixture()
def novel_unseen_dataset() -> dict[str, pd.DataFrame]:
    """Completely different domain entities (new cities, products, campaigns) with dirty rows."""
    locations = pd.DataFrame(
        {
            "location_id": ["L1", "L2", "L3", "L3"],
            "city": ["Reykjavik", "  austin ", "KYOTO", "Kyoto"],
            "state": ["Capital", "Texas", "Kansai", "Kansai"],
            "region": ["Nordic", "North-America", "East Asia", "East Asia"],
            "tier": ["Alpha", "Alpha", None, "Alpha"],
            "delivery_hub_active": ["yes", "true", "false", "false"],
        }
    )

    customers = pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3"],
            "customer_name": ["Sora Takahashi", "Bjorn Sigurdsson", "Elena Vance"],
            "email": ["sora@example.org", "N/A", "elena@example.org"],
            "segment": ["Research", "RESEARCH", "  research  "],
            "location_id": ["L3", "L1", "L2"],
            "signup_date": ["2025-01-10", "2025-03-14", "2025-05-20"],
            "loyalty_points": [120, 140, 150],
        }
    )

    products = pd.DataFrame(
        {
            "product_id": ["P1", "P2", "P3"],
            "product_name": ["Quantum Sensor", "Solar Beacon", "Cryo Valve"],
            "category": ["Photonics", "Clean-Tech", "clean tech "],
            "sub_category": ["Optics", "Energy", "Energy"],
            "unit_cost_inr": [3000.0, 1500.0, 2200.0],
            "unit_price_inr": [5000.0, 2800.0, 4100.0],
            "stock_qty": [50, 80, 40],
        }
    )

    discounts = pd.DataFrame(
        {
            "discount_id": ["D1"],
            "discount_code": ["SOLSTICE10"],
            "discount_type": ["Percentage"],
            "discount_value": [10.0],
            "min_order_inr": [1000.0],
            "start_date": ["2025-01-01"],
            "end_date": ["2026-12-31"],
            "is_active": [True],
        }
    )

    campaigns = pd.DataFrame(
        {
            "campaign_id": ["M1", "M2"],
            "campaign_name": ["Aurora Launch", "Solstice Blitz"],
            "channel": ["Podcast & Audio", "podcast and audio"],
            "target_segment": ["Research", "Research"],
            "budget_inr": [120000.0, 150000.0],
            "spend_inr": [90000.0, 110000.0],
            "start_date": ["2025-01-01", "2025-06-01"],
            "end_date": ["2025-05-31", "2025-04-01"],  # inverted end_date
            "status": ["Completed", "Active"],
        }
    )

    transactions = pd.DataFrame(
        {
            "transaction_id": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"],
            "transaction_date": [
                "2025-02-10",
                "2025-03-11",
                "2025-04-12",
                "2025-05-15",
                "2025-06-18",
                "2025-07-21",
                "2025-08-22",
                "2025-09-25",
            ],
            "customer_id": ["C1", "C2", "C3", "C1", "C2", "C3", "C1", "C2"],
            "product_id": ["P1", "P2", "P3", "P1", "P2", "P3", "P1", "P2"],
            "location_id": ["L3", "L1", "L2", "L3", "L1", "L2", "L3", "L1"],
            "discount_id": ["D1", None, "D1", None, "D1", None, None, "D1"],
            "campaign_id": ["M1", "M2", "M1", "M2", "M1", "M2", "M1", "M2"],
            "quantity": [1, 2, 1, 2, -2, 1, 2, 1],
            "unit_price_inr": [5000.0, "₹2,800.00", 4100.0, 5000.0, 2800.0, 4100.0, 5000.0, 450000.0],
            "discount_pct": [10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 0.0, 10.0],
            "total_amount_inr": [4500.0, 5600.0, 3690.0, 10000.0, 5040.0, 4100.0, np.nan, 810000.0],
            "payment_method": ["Wire", "wire ", "WIRE", "Wire", "Wire", "Wire", "Wire", "Wire"],
            "order_status": ["Completed", "Completed", "Completed", "Completed", "Completed", "Completed", "Completed", "Completed"],
        }
    )

    return {
        "locations": locations,
        "customers": customers,
        "products": products,
        "discounts": discounts,
        "marketing_campaigns": campaigns,
        "transactions": transactions,
    }
