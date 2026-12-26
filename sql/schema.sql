-- InsightX Normalized SQLite Schema (3NF)
-- Requires PRAGMA foreign_keys = ON per connection.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS locations (
    location_id TEXT PRIMARY KEY,
    city TEXT NOT NULL,
    state TEXT NOT NULL,
    region TEXT NOT NULL,
    tier TEXT,
    delivery_hub_active INTEGER CHECK (delivery_hub_active IS NULL OR delivery_hub_active IN (0, 1))
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    email TEXT,
    gender TEXT,
    age INTEGER CHECK (age IS NULL OR (age >= 13 AND age <= 120)),
    segment TEXT NOT NULL,
    location_id TEXT NOT NULL,
    signup_date TEXT,
    loyalty_points INTEGER CHECK (loyalty_points IS NULL OR loyalty_points >= 0),
    FOREIGN KEY (location_id) REFERENCES locations(location_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    sub_category TEXT,
    unit_cost_inr REAL NOT NULL CHECK (unit_cost_inr > 0),
    unit_price_inr REAL NOT NULL CHECK (unit_price_inr > 0),
    stock_qty INTEGER CHECK (stock_qty IS NULL OR stock_qty >= 0)
);

CREATE TABLE IF NOT EXISTS discounts (
    discount_id TEXT PRIMARY KEY,
    discount_code TEXT NOT NULL UNIQUE,
    discount_type TEXT NOT NULL,
    discount_value REAL NOT NULL CHECK (discount_value >= 0),
    min_order_inr REAL CHECK (min_order_inr IS NULL OR min_order_inr >= 0),
    start_date TEXT,
    end_date TEXT,
    is_active INTEGER CHECK (is_active IS NULL OR is_active IN (0, 1)),
    CHECK (start_date IS NULL OR end_date IS NULL OR end_date >= start_date),
    CHECK (LOWER(discount_type) NOT IN ('percentage', 'percent', 'pct', '%') OR discount_value <= 100)
);

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id TEXT PRIMARY KEY,
    campaign_name TEXT NOT NULL,
    channel TEXT NOT NULL,
    target_segment TEXT,
    budget_inr REAL NOT NULL CHECK (budget_inr >= 0),
    spend_inr REAL NOT NULL CHECK (spend_inr >= 0),
    start_date TEXT,
    end_date TEXT,
    status TEXT,
    CHECK (start_date IS NULL OR end_date IS NULL OR end_date >= start_date)
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id TEXT PRIMARY KEY,
    transaction_date TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    location_id TEXT NOT NULL,
    discount_id TEXT,
    campaign_id TEXT,
    quantity INTEGER NOT NULL CHECK (quantity >= 1),
    unit_price_inr REAL NOT NULL CHECK (unit_price_inr > 0),
    discount_pct REAL NOT NULL DEFAULT 0.0 CHECK (discount_pct >= 0 AND discount_pct <= 100),
    total_amount_inr REAL NOT NULL CHECK (total_amount_inr >= 0),
    payment_method TEXT NOT NULL,
    order_status TEXT NOT NULL,
    is_outlier_quantity INTEGER NOT NULL DEFAULT 0 CHECK (is_outlier_quantity IN (0, 1)),
    is_outlier_unit_price_inr INTEGER NOT NULL DEFAULT 0 CHECK (is_outlier_unit_price_inr IN (0, 1)),
    is_outlier_total_amount_inr INTEGER NOT NULL DEFAULT 0 CHECK (is_outlier_total_amount_inr IN (0, 1)),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    FOREIGN KEY (product_id) REFERENCES products(product_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    FOREIGN KEY (location_id) REFERENCES locations(location_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    FOREIGN KEY (discount_id) REFERENCES discounts(discount_id)
        ON UPDATE CASCADE
        ON DELETE SET NULL,
    FOREIGN KEY (campaign_id) REFERENCES campaigns(campaign_id)
        ON UPDATE CASCADE
        ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS cleaning_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    logged_at TEXT NOT NULL,
    table_name TEXT NOT NULL,
    column_name TEXT,
    issue_type TEXT NOT NULL,
    action_taken TEXT NOT NULL,
    rows_affected INTEGER NOT NULL CHECK (rows_affected >= 0),
    reason TEXT NOT NULL,
    details_json TEXT
);

-- Indexes for analytical queries and foreign key joins
CREATE INDEX IF NOT EXISTS idx_customers_location ON customers(location_id);
CREATE INDEX IF NOT EXISTS idx_customers_segment ON customers(segment);
CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(transaction_date);
CREATE INDEX IF NOT EXISTS idx_transactions_customer ON transactions(customer_id);
CREATE INDEX IF NOT EXISTS idx_transactions_product ON transactions(product_id);
CREATE INDEX IF NOT EXISTS idx_transactions_location ON transactions(location_id);
CREATE INDEX IF NOT EXISTS idx_transactions_campaign ON transactions(campaign_id);
CREATE INDEX IF NOT EXISTS idx_transactions_status ON transactions(order_status);
CREATE INDEX IF NOT EXISTS idx_cleaning_logs_run ON cleaning_logs(run_id);

-- Normalized analytical view computing derived INR metrics without duplicating data in base tables
CREATE VIEW IF NOT EXISTS vw_transaction_analytics AS
SELECT
    t.transaction_id,
    t.transaction_date,
    SUBSTR(t.transaction_date, 1, 7) AS transaction_month,
    t.customer_id,
    c.customer_name,
    c.gender AS customer_gender,
    c.age AS customer_age,
    c.segment AS customer_segment,
    t.product_id,
    p.product_name,
    p.category,
    p.sub_category,
    t.location_id,
    l.city,
    l.state,
    l.region,
    l.tier AS location_tier,
    t.discount_id,
    d.discount_code,
    t.campaign_id,
    cp.campaign_name,
    cp.channel AS campaign_channel,
    t.quantity,
    t.unit_price_inr,
    t.discount_pct,
    ROUND(t.quantity * t.unit_price_inr, 2) AS gross_amount_inr,
    ROUND((t.quantity * t.unit_price_inr) * (t.discount_pct / 100.0), 2) AS discount_amount_inr,
    t.total_amount_inr,
    ROUND(t.quantity * p.unit_cost_inr, 2) AS estimated_cost_inr,
    ROUND(t.total_amount_inr - (t.quantity * p.unit_cost_inr), 2) AS estimated_profit_inr,
    t.payment_method,
    t.order_status
FROM transactions t
INNER JOIN customers c ON t.customer_id = c.customer_id
INNER JOIN products p ON t.product_id = p.product_id
INNER JOIN locations l ON t.location_id = l.location_id
LEFT JOIN discounts d ON t.discount_id = d.discount_id
LEFT JOIN campaigns cp ON t.campaign_id = cp.campaign_id;
