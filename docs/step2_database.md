# InsightX — Step 2 Architecture: Normalized SQLite Database & ETL Pipeline

## Normalized Schema (`sql/schema.sql`)

- **Dimension Tables**: `locations`, `customers`, `products`, `discounts`, `campaigns`
- **Fact Table**: `transactions`
- **Audit Table**: `cleaning_logs`
- **Analytical View**: `vw_transaction_analytics`
- **Integrity Rules**:
  - `PRAGMA foreign_keys = ON` enforced on every connection.
  - Primary keys on all tables, `UNIQUE` on `discounts.discount_code`.
  - `CHECK` constraints enforce non-negative/positive quantities, prices, budgets, spend, percentage discounts (`0–100`), boolean flags (`0/1`), and `end_date >= start_date`.
  - Indexes on foreign keys, `transaction_date`, `category`, and `segment`.

See [er_diagram.md](er_diagram.md) for the full Mermaid Entity-Relationship diagram.

## Safe Repeated Runs (Idempotency)

- `DatabaseManager.upsert_dataframe()` converts pandas/numpy scalars safely and executes parameterized `INSERT ... ON CONFLICT(<pk>) DO UPDATE SET ...` inside an atomic transaction.
- `DatabasePipeline` loads tables in parent-to-child order (`locations`, `discounts`, `campaigns`, `products`, `customers`, `transactions`) after Step 1 validation, cleaning, and orphan-FK resolution.
- `cleaning_logs` replaces entries per `run_id` so re-running the same `run_id` never creates duplicate log rows.
