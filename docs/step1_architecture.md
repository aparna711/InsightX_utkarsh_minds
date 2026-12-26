# InsightX — Step 1 Architecture: Project Scaffolding & Data Quality Pipeline

## Overview

Step 1 establishes the repository layout, reproducible synthetic INR (`₹`) data generation, and a domain-agnostic ingestion, validation, and cleaning pipeline.

## Key Modules

1. **`src/data/schemas.py`**
   - Defines declarative `ColumnRule`, `DateOrderRule`, `ForeignKeyRule`, and `TableSchema` contracts.
   - Includes `infer_table_schema()` so arbitrary unseen tables without a predefined schema still receive type, outlier, missing-value, and category checks.
   - Contains **no hard-coded cities, products, campaigns, or totals**.

2. **`src/data/loader.py` (`DataLoader`)**
   - Loads `.csv`, `.json`, `.parquet`, `.xlsx`, and `.xls` files or whole directories.
   - Handles missing files, empty files, unsupported extensions, and encoding fallbacks (`utf-8`, `utf-8-sig`, `latin-1`) via `DataLoadError`.

3. **`src/data/validator.py` (`DataValidator`)**
   - Detects missing required columns, placeholder/null missing values, exact & primary-key duplicates, wrong data types (including formatted currency strings like `"₹2,450.50"` and unparseable values), invalid ranges / inverted date ranges, orphan foreign keys, statistical outliers (IQR or MAD via SciPy), and inconsistent category variants (casing, whitespace, `&`/`and`, hyphens, dotted acronyms).
   - Produces a structured `ValidationReport`.

4. **`src/data/processor.py` (`DataProcessor`) & `src/data/cleaning_log.py` (`CleaningLog`)**
   - Cleans and transforms raw DataFrames while recording every action, affected row count, and plain-English explanation into `CleaningLog`.
   - Category normalization is fully dynamic (groups variants by normalized fingerprint and picks the cleanest frequent label).
   - Outlier bounds are computed dynamically from the data distribution and respect column domain bounds (e.g., non-negativity).
   - Derived transaction columns (`gross_amount_inr`, `discount_amount_inr`, `net_amount_inr`, `transaction_month`) are computed dynamically from cleaned row values.

5. **`src/data/generate_dummy_data.py`**
   - Seeded generator creating 6 multi-month INR retail tables (`locations`, `customers`, `products`, `discounts`, `marketing_campaigns`, `transactions`) with deliberate data quality anomalies for testing and demos.
