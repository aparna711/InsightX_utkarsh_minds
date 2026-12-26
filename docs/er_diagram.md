# InsightX Normalized Entity-Relationship (ER) Diagram

The database follows Third Normal Form (3NF):
- Dimension tables (`locations`, `customers`, `products`, `discounts`, `campaigns`) store master attributes once.
- The fact table (`transactions`) stores foreign keys plus point-in-time commercial quantities (`quantity`, `unit_price_inr`, `discount_pct`, `total_amount_inr`) rather than duplicating customer, product, or city attributes.
- Derived analytics metrics (`gross_amount_inr`, `discount_amount_inr`, `estimated_profit_inr`, `transaction_month`) are exposed dynamically through `vw_transaction_analytics`.
- `cleaning_logs` captures data-quality audit records from each ETL pipeline run.

```mermaid
erDiagram
    LOCATIONS {
        TEXT location_id PK
        TEXT city
        TEXT state
        TEXT region
        TEXT tier
        INTEGER delivery_hub_active
    }

    CUSTOMERS {
        TEXT customer_id PK
        TEXT customer_name
        TEXT email
        TEXT gender
        INTEGER age
        TEXT segment
        TEXT location_id FK
        TEXT signup_date
        INTEGER loyalty_points
    }

    PRODUCTS {
        TEXT product_id PK
        TEXT product_name
        TEXT category
        TEXT sub_category
        REAL unit_cost_inr
        REAL unit_price_inr
        INTEGER stock_qty
    }

    DISCOUNTS {
        TEXT discount_id PK
        TEXT discount_code UK
        TEXT discount_type
        REAL discount_value
        REAL min_order_inr
        TEXT start_date
        TEXT end_date
        INTEGER is_active
    }

    CAMPAIGNS {
        TEXT campaign_id PK
        TEXT campaign_name
        TEXT channel
        TEXT target_segment
        REAL budget_inr
        REAL spend_inr
        TEXT start_date
        TEXT end_date
        TEXT status
    }

    TRANSACTIONS {
        TEXT transaction_id PK
        TEXT transaction_date
        TEXT customer_id FK
        TEXT product_id FK
        TEXT location_id FK
        TEXT discount_id FK
        TEXT campaign_id FK
        INTEGER quantity
        REAL unit_price_inr
        REAL discount_pct
        REAL total_amount_inr
        TEXT payment_method
        TEXT order_status
        INTEGER is_outlier_quantity
        INTEGER is_outlier_unit_price_inr
        INTEGER is_outlier_total_amount_inr
    }

    CLEANING_LOGS {
        INTEGER log_id PK
        TEXT run_id
        TEXT logged_at
        TEXT table_name
        TEXT column_name
        TEXT issue_type
        TEXT action_taken
        INTEGER rows_affected
        TEXT reason
        TEXT details_json
    }

    LOCATIONS ||--o{ CUSTOMERS : "hosts"
    LOCATIONS ||--o{ TRANSACTIONS : "fulfills"
    CUSTOMERS ||--o{ TRANSACTIONS : "places"
    PRODUCTS ||--o{ TRANSACTIONS : "sold_in"
    DISCOUNTS |o--o{ TRANSACTIONS : "applied_to"
    CAMPAIGNS |o--o{ TRANSACTIONS : "drives"
```
