"""Seeded dummy data generator (in INR / ₹) with deliberate data quality issues.

Generates 6 relational CSV tables across many months:
- locations.csv
- customers.csv
- products.csv
- discounts.csv
- marketing_campaigns.csv
- transactions.csv

Deliberately injects:
1. Missing values (NaN, "", "N/A", "null", "--")
2. Duplicates (exact row duplicates and primary-key duplicates)
3. Wrong data types ("₹1,499", "invalid_price", "five", "not_a_date", "maybe")
4. Invalid values (negative amounts/quantities, pct > 100, end_date < start_date, orphan FKs)
5. Outliers (extreme spikes in prices, quantities, budgets, loyalty points, totals)
6. Inconsistent category names (case, whitespace, '&'/'and', hyphens, dotted acronyms)
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG


def _inject_category_noise(value: str, rng: random.Random) -> str:
    """Return a realistic inconsistent variant of a category string."""
    variants = [
        value.lower(),
        value.upper(),
        f"  {value}  ",
        value.replace("&", "and"),
        value.replace(" ", "-"),
        value.replace(" ", "  "),
    ]
    if value.upper() == "UPI":
        variants.extend(["U.P.I.", "upi", "  Upi "])
    return rng.choice(variants)


def generate_dummy_dataset(
    output_dir: str | Path = DEFAULT_CONFIG.raw_data_dir,
    seed: int = 42,
    months: int = 15,
    n_customers: int = 180,
    n_products: int = 60,
    n_transactions: int = 1800,
    start_date_str: str = "2025-01-01",
) -> dict[str, pd.DataFrame]:
    """Generate seeded multi-month Indian retail datasets in INR with dirty records."""
    if months < 2:
        raise ValueError("months must be at least 2 to generate multi-month data.")

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    base_start = date.fromisoformat(start_date_str)
    total_days = months * 30
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Locations
    seed_locations = [
        ("LOC-001", "Mumbai", "Maharashtra", "West", "Tier 1", True),
        ("LOC-002", "Bengaluru", "Karnataka", "South", "Tier 1", True),
        ("LOC-003", "New Delhi", "Delhi", "North", "Tier 1", True),
        ("LOC-004", "Hyderabad", "Telangana", "South", "Tier 1", True),
        ("LOC-005", "Pune", "Maharashtra", "West", "Tier 1", True),
        ("LOC-006", "Chennai", "Tamil Nadu", "South", "Tier 1", True),
        ("LOC-007", "Ahmedabad", "Gujarat", "West", "Tier 2", True),
        ("LOC-008", "Jaipur", "Rajasthan", "North", "Tier 2", True),
        ("LOC-009", "Kochi", "Kerala", "South", "Tier 2", True),
        ("LOC-010", "Kolkata", "West Bengal", "East", "Tier 1", True),
        ("LOC-011", "Lucknow", "Uttar Pradesh", "North", "Tier 2", False),
        ("LOC-012", "Indore", "Madhya Pradesh", "Central", "Tier 2", True),
        ("LOC-013", "Guwahati", "Assam", "Northeast", "Tier 3", False),
        ("LOC-014", "Surat", "Gujarat", "West", "Tier 2", True),
    ]
    loc_rows: list[dict[str, Any]] = []
    for lid, city, state, region, tier, hub in seed_locations:
        loc_rows.append(
            {
                "location_id": lid,
                "city": city,
                "state": state,
                "region": region,
                "tier": tier,
                "delivery_hub_active": hub,
            }
        )
    locations_df = pd.DataFrame(loc_rows).astype(object)
    # Inject messy categories, wrong bool type, missing tier, exact duplicate, PK duplicate
    locations_df.loc[1, "city"] = "  bengaluru "
    locations_df.loc[2, "region"] = "NORTH"
    locations_df.loc[4, "tier"] = "N/A"
    locations_df.loc[6, "delivery_hub_active"] = "maybe"
    locations_df.loc[9, "city"] = "KOLKATA"
    locations_df = pd.concat([locations_df, locations_df.iloc[[0]]], ignore_index=True)
    dup_pk_loc = locations_df.iloc[[3]].copy()
    dup_pk_loc["tier"] = np.nan
    locations_df = pd.concat([locations_df, dup_pk_loc], ignore_index=True)

    # 2. Customers
    first_names = ["Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Sneha", "Kabir", "Meera", "Arjun", "Diya"]
    last_names = ["Sharma", "Nair", "Patel", "Reddy", "Iyer", "Verma", "Kapoor", "Das", "Menon", "Joshi"]
    genders = ["Female", "Male", "Non-Binary"]
    segments = ["Retail", "Wholesale", "Enterprise", "VIP"]
    valid_loc_ids = [row["location_id"] for row in loc_rows]

    cust_rows: list[dict[str, Any]] = []
    for idx in range(1, n_customers + 1):
        fname = py_rng.choice(first_names)
        lname = py_rng.choice(last_names)
        signup = base_start + timedelta(days=py_rng.randint(0, max(1, total_days // 2)))
        cust_rows.append(
            {
                "customer_id": f"CUST-{idx:04d}",
                "customer_name": f"{fname} {lname}",
                "email": f"{fname.lower()}.{lname.lower()}{idx}@example.in",
                "gender": py_rng.choices(genders, weights=[0.48, 0.48, 0.04])[0],
                "age": int(np_rng.integers(19, 66)),
                "segment": py_rng.choice(segments),
                "location_id": py_rng.choice(valid_loc_ids),
                "signup_date": signup.isoformat(),
                "loyalty_points": int(np_rng.integers(50, 2500)),
            }
        )
    customers_df = pd.DataFrame(cust_rows).astype(object)
    # Inject issues into customers
    for i in [2, 15, 40]:
        if i < len(customers_df):
            customers_df.loc[i, "segment"] = _inject_category_noise(str(customers_df.loc[i, "segment"]), py_rng)
    for i in [3, 19, 27]:
        if i < len(customers_df):
            customers_df.loc[i, "gender"] = _inject_category_noise(str(customers_df.loc[i, "gender"]), py_rng)
    customers_df.loc[5, "email"] = "N/A"
    customers_df.loc[6, "gender"] = "N/A"
    customers_df.loc[8, "customer_name"] = ""
    customers_df.loc[9, "age"] = -4  # invalid negative age
    customers_df.loc[10, "loyalty_points"] = -250  # invalid negative
    customers_df.loc[11, "age"] = "thirty"  # wrong type
    customers_df.loc[12, "loyalty_points"] = "not_a_number"  # wrong type
    customers_df.loc[13, "age"] = 185  # invalid out-of-range age
    customers_df.loc[14, "loyalty_points"] = 185000  # statistical outlier
    customers_df.loc[17, "age"] = np.nan
    customers_df.loc[18, "signup_date"] = "bad_date_2025"  # wrong date type
    customers_df.loc[20, "loyalty_points"] = np.nan
    customers_df = pd.concat([customers_df, customers_df.iloc[[0, 1]]], ignore_index=True)  # exact dups
    pk_dup_cust = customers_df.iloc[[7]].copy()
    pk_dup_cust["email"] = np.nan
    customers_df = pd.concat([customers_df, pk_dup_cust], ignore_index=True)

    # 3. Products (INR)
    catalog_spec = {
        "Electronics": (["Audio", "Wearables", "Accessories"], (1200, 18000)),
        "Home & Kitchen": (["Appliances", "Cookware", "Storage"], (450, 8500)),
        "Apparel": (["Menswear", "Womenswear", "Footwear"], (499, 4500)),
        "Beauty & Personal Care": (["Skincare", "Haircare", "Fragrance"], (250, 3200)),
        "Grocery & Staples": (["Beverages", "Organic", "Snacks"], (120, 1600)),
    }
    adjectives = ["Pro", "Prime", "Classic", "Smart", "Eco", "Ultra", "Aura", "Max"]
    nouns = ["Series", "Pack", "Edition", "Essential", "Plus", "Core", "Lite", "Studio"]

    prod_rows: list[dict[str, Any]] = []
    categories = list(catalog_spec.keys())
    for idx in range(1, n_products + 1):
        cat = categories[(idx - 1) % len(categories)]
        sub_cats, (p_min, p_max) = catalog_spec[cat]
        sub_cat = py_rng.choice(sub_cats)
        price = round(float(np_rng.uniform(p_min, p_max)), 2)
        cost = round(price * float(np_rng.uniform(0.55, 0.78)), 2)
        prod_rows.append(
            {
                "product_id": f"PROD-{idx:04d}",
                "product_name": f"{py_rng.choice(adjectives)} {sub_cat} {py_rng.choice(nouns)} {idx}",
                "category": cat,
                "sub_category": sub_cat,
                "unit_cost_inr": cost,
                "unit_price_inr": price,
                "stock_qty": int(np_rng.integers(15, 500)),
            }
        )
    products_df = pd.DataFrame(prod_rows).astype(object)
    # Inject issues into products
    for i in [1, 4, 9, 14, 21]:
        products_df.loc[i, "category"] = _inject_category_noise(str(products_df.loc[i, "category"]), py_rng)
    products_df.loc[3, "unit_price_inr"] = "₹4,999.00"  # formatted currency string
    products_df.loc[6, "unit_price_inr"] = "price_tbd"  # wrong type
    products_df.loc[11, "unit_price_inr"] = -899.0  # invalid negative
    products_df.loc[13, "unit_cost_inr"] = -120.0  # invalid negative
    products_df.loc[16, "unit_price_inr"] = 495000.0  # outlier
    products_df.loc[19, "stock_qty"] = -12  # invalid negative
    products_df.loc[23, "sub_category"] = "null"  # placeholder missing
    products_df = pd.concat([products_df, products_df.iloc[[2]]], ignore_index=True)

    # 4. Discounts
    discount_rows = [
        ("DISC-001", "FESTIVE10", "Percentage", 10.0, 999.0, "2025-01-01", "2026-06-30", True),
        ("DISC-002", "WELCOME15", "Percentage", 15.0, 1499.0, "2025-01-01", "2026-06-30", True),
        ("DISC-003", "FLAT250", "Flat", 250.0, 1999.0, "2025-02-01", "2026-05-31", True),
        ("DISC-004", "MONSOON20", "Percentage", 20.0, 2499.0, "2025-06-01", "2025-09-30", False),
        ("DISC-005", "DIWALI25", "Percentage", 25.0, 2999.0, "2025-10-01", "2025-11-30", False),
        ("DISC-006", "VIP30", "Percentage", 30.0, 4999.0, "2025-01-15", "2026-06-30", True),
        ("DISC-007", "CLEARANCE50", "Percentage", 145.0, 500.0, "2025-12-01", "2025-11-01", True),  # pct>100 & inverted dates
        ("DISC-008", "B2BBULK", "Flat", -100.0, 10000.0, "2025-03-01", "2026-04-30", "yes"),  # negative value & string bool
    ]
    discounts_df = pd.DataFrame(
        discount_rows,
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
    ).astype(object)
    discounts_df.loc[1, "discount_type"] = "percentage "
    discounts_df.loc[3, "min_order_inr"] = "₹2,499"

    # 5. Marketing Campaigns
    channels = ["Social Media", "Search Ads", "Email", "Influencer", "Affiliate"]
    camp_rows: list[dict[str, Any]] = []
    for idx in range(1, 13):
        c_start = base_start + timedelta(days=(idx - 1) * 32)
        c_end = c_start + timedelta(days=py_rng.randint(25, 60))
        budget = round(float(np_rng.uniform(80000, 450000)), 2)
        spend = round(budget * float(np_rng.uniform(0.65, 1.05)), 2)
        camp_rows.append(
            {
                "campaign_id": f"CAMP-{idx:03d}",
                "campaign_name": f"Campaign Wave {idx:02d}",
                "channel": py_rng.choice(channels),
                "target_segment": py_rng.choice(segments),
                "budget_inr": budget,
                "spend_inr": spend,
                "start_date": c_start.isoformat(),
                "end_date": c_end.isoformat(),
                "status": py_rng.choice(["Active", "Completed", "Paused"]),
            }
        )
    campaigns_df = pd.DataFrame(camp_rows).astype(object)
    # Inject issues into marketing_campaigns
    campaigns_df.loc[0, "channel"] = "Social-Media"
    campaigns_df.loc[2, "channel"] = "  social media "
    campaigns_df.loc[4, "budget_inr"] = -50000.0  # invalid negative
    campaigns_df.loc[5, "spend_inr"] = "₹1,25,000"  # formatted currency
    campaigns_df.loc[6, "spend_inr"] = 9800000.0  # statistical outlier
    campaigns_df.loc[7, "end_date"] = "2024-01-01"  # end_date < start_date
    campaigns_df.loc[8, "status"] = "COMPLETED"
    campaigns_df.loc[9, "target_segment"] = "--"

    # 6. Transactions (multi-month ₹ sales)
    valid_cust_ids = [row["customer_id"] for row in cust_rows]
    valid_prod_map = {row["product_id"]: row["unit_price_inr"] for row in prod_rows}
    valid_prod_ids = list(valid_prod_map.keys())
    valid_disc_pct = {
        "DISC-001": 10.0,
        "DISC-002": 15.0,
        "DISC-003": 5.0,
        "DISC-004": 20.0,
        "DISC-005": 25.0,
        "DISC-006": 30.0,
    }
    valid_disc_ids = list(valid_disc_pct.keys())
    valid_camp_ids = [row["campaign_id"] for row in camp_rows]
    payment_methods = ["UPI", "Credit Card", "Debit Card", "Net Banking", "COD"]
    order_statuses = ["Completed", "Returned", "Cancelled"]

    txn_rows: list[dict[str, Any]] = []
    for idx in range(1, n_transactions + 1):
        # Spread across all months with mild seasonal variation
        day_offset = int(np_rng.integers(0, total_days))
        txn_date = base_start + timedelta(days=day_offset)
        prod_id = py_rng.choice(valid_prod_ids)
        unit_price = valid_prod_map[prod_id]
        qty = int(np_rng.choice([1, 1, 1, 2, 2, 3, 4, 5]))
        disc_id = py_rng.choice(valid_disc_ids) if py_rng.random() < 0.45 else None
        disc_pct = valid_disc_pct[disc_id] if disc_id else 0.0
        camp_id = py_rng.choice(valid_camp_ids) if py_rng.random() < 0.60 else None
        total = round(qty * unit_price * (1.0 - disc_pct / 100.0), 2)

        txn_rows.append(
            {
                "transaction_id": f"TXN-{idx:06d}",
                "transaction_date": txn_date.isoformat(),
                "customer_id": py_rng.choice(valid_cust_ids),
                "product_id": prod_id,
                "location_id": py_rng.choice(valid_loc_ids),
                "discount_id": disc_id,
                "campaign_id": camp_id,
                "quantity": qty,
                "unit_price_inr": unit_price,
                "discount_pct": disc_pct,
                "total_amount_inr": total,
                "payment_method": py_rng.choices(payment_methods, weights=[0.42, 0.22, 0.14, 0.10, 0.12])[0],
                "order_status": py_rng.choices(order_statuses, weights=[0.84, 0.09, 0.07])[0],
            }
        )
    transactions_df = pd.DataFrame(txn_rows).astype(object)

    # Deliberately inject all 6 anomaly classes into transactions
    # A. Missing values
    for i in [5, 25, 75]:
        transactions_df.loc[i, "unit_price_inr"] = np.nan
    for i in [12, 48]:
        transactions_df.loc[i, "payment_method"] = "N/A"
    transactions_df.loc[33, "quantity"] = ""
    transactions_df.loc[61, "discount_pct"] = "null"

    # B. Wrong data types
    transactions_df.loc[18, "unit_price_inr"] = "₹2,450.50"
    transactions_df.loc[22, "unit_price_inr"] = "invalid_amt"
    transactions_df.loc[29, "quantity"] = "five"
    transactions_df.loc[37, "transaction_date"] = "32-13-2025"
    transactions_df.loc[44, "total_amount_inr"] = "₹8,900"

    # C. Invalid values & orphan foreign keys
    transactions_df.loc[51, "quantity"] = -3
    transactions_df.loc[55, "unit_price_inr"] = -1200.0
    transactions_df.loc[58, "discount_pct"] = 135.0
    transactions_df.loc[64, "discount_pct"] = -10.0
    transactions_df.loc[68, "customer_id"] = "CUST-99999"  # orphan FK
    transactions_df.loc[72, "discount_id"] = "DISC-999"  # optional orphan FK

    # D. Statistical outliers
    for i in [80, 81, 82, 83]:
        transactions_df.loc[i, "unit_price_inr"] = float(np_rng.uniform(350000, 750000))
        transactions_df.loc[i, "total_amount_inr"] = float(transactions_df.loc[i, "unit_price_inr"]) * 2
    transactions_df.loc[85, "quantity"] = 120

    # E. Inconsistent category names
    for i in [90, 91, 92, 93, 94, 95]:
        transactions_df.loc[i, "payment_method"] = _inject_category_noise(
            str(transactions_df.loc[i, "payment_method"]), py_rng
        )
    for i in [96, 97, 98, 99]:
        transactions_df.loc[i, "order_status"] = _inject_category_noise(
            str(transactions_df.loc[i, "order_status"]), py_rng
        )

    # F. Exact duplicates + Primary key duplicates
    transactions_df = pd.concat(
        [transactions_df, transactions_df.iloc[[10, 11, 15]]], ignore_index=True
    )
    pk_dup_txn = transactions_df.iloc[[20]].copy()
    pk_dup_txn["total_amount_inr"] = np.nan
    transactions_df = pd.concat([transactions_df, pk_dup_txn], ignore_index=True)

    datasets = {
        "locations": locations_df,
        "customers": customers_df,
        "products": products_df,
        "discounts": discounts_df,
        "marketing_campaigns": campaigns_df,
        "transactions": transactions_df,
    }

    for name, df in datasets.items():
        df.to_csv(out_path / f"{name}.csv", index=False)

    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate seeded dummy INR datasets for InsightX.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CONFIG.raw_data_dir)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.dummy_data_seed)
    parser.add_argument("--months", type=int, default=DEFAULT_CONFIG.dummy_data_months)
    parser.add_argument("--transactions", type=int, default=1800)
    args = parser.parse_args()

    datasets = generate_dummy_dataset(
        output_dir=args.output_dir,
        seed=args.seed,
        months=args.months,
        n_transactions=args.transactions,
    )
    for name, df in datasets.items():
        print(f"Generated {name}.csv: {len(df)} rows, {len(df.columns)} columns")


if __name__ == "__main__":
    main()
