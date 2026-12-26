-- InsightX Business Analytics SQL Queries (SQLite)
-- All queries are domain-value agnostic (no hard-coded cities, products, or campaigns).

-- name: regional_revenue_summary
-- Business Question: Which regions and cities drive the highest revenue and order volume?
SELECT
    l.region,
    l.city,
    l.tier AS location_tier,
    COUNT(t.transaction_id) AS total_orders,
    SUM(t.quantity) AS total_units,
    ROUND(SUM(t.total_amount_inr), 2) AS total_revenue_inr,
    ROUND(AVG(t.total_amount_inr), 2) AS avg_order_value_inr,
    CASE
        WHEN AVG(t.total_amount_inr) >= (SELECT AVG(total_amount_inr) FROM transactions) THEN 'Above Average AOV'
        ELSE 'Below Average AOV'
    END AS aov_benchmark
FROM transactions t
INNER JOIN locations l ON t.location_id = l.location_id
WHERE t.total_amount_inr >= 0
GROUP BY l.region, l.city, l.tier
HAVING COUNT(t.transaction_id) >= 1
ORDER BY total_revenue_inr DESC, total_orders DESC;

-- name: category_profitability_analysis
-- Business Question: How do product categories and sub-categories perform on revenue, cost, and profit margin?
SELECT
    p.category,
    p.sub_category,
    COUNT(t.transaction_id) AS order_lines,
    SUM(t.quantity) AS units_sold,
    ROUND(SUM(t.quantity * t.unit_price_inr), 2) AS gross_revenue_inr,
    ROUND(SUM(t.total_amount_inr), 2) AS net_revenue_inr,
    ROUND(SUM(t.quantity * p.unit_cost_inr), 2) AS total_cost_inr,
    ROUND(SUM(t.total_amount_inr - (t.quantity * p.unit_cost_inr)), 2) AS estimated_profit_inr,
    ROUND(
        CASE
            WHEN SUM(t.total_amount_inr) > 0
            THEN ((SUM(t.total_amount_inr - (t.quantity * p.unit_cost_inr))) / SUM(t.total_amount_inr)) * 100.0
            ELSE 0.0
        END,
        2
    ) AS profit_margin_pct,
    CASE
        WHEN SUM(t.total_amount_inr - (t.quantity * p.unit_cost_inr)) <= 0 THEN 'Loss / Break-even'
        WHEN ((SUM(t.total_amount_inr - (t.quantity * p.unit_cost_inr))) / NULLIF(SUM(t.total_amount_inr), 0)) >= 0.30 THEN 'High Margin'
        ELSE 'Standard Margin'
    END AS margin_band
FROM transactions t
INNER JOIN products p ON t.product_id = p.product_id
GROUP BY p.category, p.sub_category
HAVING SUM(t.quantity) >= 1
ORDER BY estimated_profit_inr DESC;

-- name: monthly_revenue_growth_and_running_total
-- Business Question: What is the monthly revenue trend, cumulative revenue, and MoM growth rate?
WITH monthly_sales AS (
    SELECT
        SUBSTR(transaction_date, 1, 7) AS sales_month,
        COUNT(transaction_id) AS order_count,
        SUM(quantity) AS units_sold,
        ROUND(SUM(total_amount_inr), 2) AS monthly_revenue_inr
    FROM transactions
    WHERE transaction_date IS NOT NULL
    GROUP BY SUBSTR(transaction_date, 1, 7)
)
SELECT
    sales_month,
    order_count,
    units_sold,
    monthly_revenue_inr,
    ROUND(SUM(monthly_revenue_inr) OVER (ORDER BY sales_month), 2) AS cumulative_revenue_inr,
    LAG(monthly_revenue_inr) OVER (ORDER BY sales_month) AS prev_month_revenue_inr,
    ROUND(
        CASE
            WHEN LAG(monthly_revenue_inr) OVER (ORDER BY sales_month) > 0
            THEN (
                (monthly_revenue_inr - LAG(monthly_revenue_inr) OVER (ORDER BY sales_month))
                / LAG(monthly_revenue_inr) OVER (ORDER BY sales_month)
            ) * 100.0
            ELSE NULL
        END,
        2
    ) AS mom_growth_pct
FROM monthly_sales
ORDER BY sales_month ASC;

-- name: top_products_per_category
-- Business Question: Which products rank highest in revenue within each product category?
WITH product_sales AS (
    SELECT
        p.category,
        p.product_id,
        p.product_name,
        SUM(t.quantity) AS units_sold,
        ROUND(SUM(t.total_amount_inr), 2) AS product_revenue_inr
    FROM transactions t
    INNER JOIN products p ON t.product_id = p.product_id
    GROUP BY p.category, p.product_id, p.product_name
)
SELECT
    category,
    product_id,
    product_name,
    units_sold,
    product_revenue_inr,
    RANK() OVER (PARTITION BY category ORDER BY product_revenue_inr DESC) AS category_revenue_rank,
    DENSE_RANK() OVER (ORDER BY product_revenue_inr DESC) AS overall_revenue_rank,
    ROUND(
        (product_revenue_inr / NULLIF(SUM(product_revenue_inr) OVER (PARTITION BY category), 0)) * 100.0,
        2
    ) AS category_revenue_share_pct
FROM product_sales
ORDER BY category ASC, category_revenue_rank ASC;

-- name: high_value_customers_above_average
-- Business Question: Which customers spend above the overall customer average lifetime spend?
WITH customer_spend AS (
    SELECT
        c.customer_id,
        c.customer_name,
        c.segment,
        l.city,
        l.region,
        c.loyalty_points,
        COUNT(t.transaction_id) AS total_orders,
        ROUND(SUM(t.total_amount_inr), 2) AS lifetime_spend_inr
    FROM customers c
    INNER JOIN locations l ON c.location_id = l.location_id
    INNER JOIN transactions t ON c.customer_id = t.customer_id
    GROUP BY c.customer_id, c.customer_name, c.segment, l.city, l.region, c.loyalty_points
    HAVING COUNT(t.transaction_id) >= 1
)
SELECT
    ROW_NUMBER() OVER (ORDER BY lifetime_spend_inr DESC) AS spend_rank,
    customer_id,
    customer_name,
    segment,
    city,
    region,
    loyalty_points,
    total_orders,
    lifetime_spend_inr,
    CASE
        WHEN lifetime_spend_inr >= 2.0 * (SELECT AVG(lifetime_spend_inr) FROM customer_spend) THEN 'Top Tier'
        ELSE 'Above Average'
    END AS value_tier
FROM customer_spend
WHERE lifetime_spend_inr > (SELECT AVG(lifetime_spend_inr) FROM customer_spend)
ORDER BY lifetime_spend_inr DESC;

-- name: products_priced_above_category_average
-- Business Question: Which products are priced above their category average price?
SELECT
    p.product_id,
    p.product_name,
    p.category,
    p.unit_price_inr,
    ROUND(
        (
            SELECT AVG(p2.unit_price_inr)
            FROM products p2
            WHERE p2.category = p.category
        ),
        2
    ) AS category_avg_price_inr,
    ROUND(
        p.unit_price_inr - (
            SELECT AVG(p2.unit_price_inr)
            FROM products p2
            WHERE p2.category = p.category
        ),
        2
    ) AS price_premium_inr,
    CASE
        WHEN p.unit_price_inr >= 1.5 * (
            SELECT AVG(p2.unit_price_inr) FROM products p2 WHERE p2.category = p.category
        ) THEN 'Premium'
        ELSE 'Mid-Upper'
    END AS pricing_tier
FROM products p
WHERE p.unit_price_inr > (
    SELECT AVG(p2.unit_price_inr)
    FROM products p2
    WHERE p2.category = p.category
)
ORDER BY p.category ASC, price_premium_inr DESC;

-- name: campaign_roi_and_attribution
-- Business Question: How much attributed revenue and ROI does each marketing campaign generate?
WITH campaign_perf AS (
    SELECT
        cp.campaign_id,
        cp.campaign_name,
        cp.channel,
        cp.target_segment,
        cp.budget_inr,
        cp.spend_inr,
        cp.status,
        COUNT(t.transaction_id) AS attributed_orders,
        ROUND(COALESCE(SUM(t.total_amount_inr), 0.0), 2) AS attributed_revenue_inr
    FROM campaigns cp
    LEFT JOIN transactions t ON cp.campaign_id = t.campaign_id
    GROUP BY
        cp.campaign_id,
        cp.campaign_name,
        cp.channel,
        cp.target_segment,
        cp.budget_inr,
        cp.spend_inr,
        cp.status
)
SELECT
    campaign_id,
    campaign_name,
    channel,
    target_segment,
    status,
    budget_inr,
    spend_inr,
    attributed_orders,
    attributed_revenue_inr,
    ROUND(
        CASE
            WHEN spend_inr > 0 THEN ((attributed_revenue_inr - spend_inr) / spend_inr) * 100.0
            ELSE 0.0
        END,
        2
    ) AS roi_pct,
    CASE
        WHEN attributed_orders = 0 THEN 'No Attributed Sales'
        WHEN attributed_revenue_inr >= spend_inr * 2.0 THEN 'High ROI'
        WHEN attributed_revenue_inr >= spend_inr THEN 'Positive ROI'
        ELSE 'Negative ROI'
    END AS roi_status
FROM campaign_perf
ORDER BY attributed_revenue_inr DESC;

-- name: discount_effectiveness_and_payment_mix
-- Business Question: How do discounted vs full-price orders differ across payment methods?
SELECT
    t.payment_method,
    CASE
        WHEN t.discount_id IS NOT NULL OR t.discount_pct > 0 THEN 'Discounted'
        ELSE 'Full Price'
    END AS pricing_mode,
    COUNT(t.transaction_id) AS order_count,
    ROUND(
        (CAST(COUNT(t.transaction_id) AS REAL) / NULLIF(SUM(COUNT(t.transaction_id)) OVER (), 0)) * 100.0,
        2
    ) AS order_share_pct,
    ROUND(AVG(t.discount_pct), 2) AS avg_discount_pct,
    ROUND(AVG(t.total_amount_inr), 2) AS avg_order_value_inr,
    ROUND(SUM(t.total_amount_inr), 2) AS total_revenue_inr
FROM transactions t
LEFT JOIN discounts d ON t.discount_id = d.discount_id
GROUP BY
    t.payment_method,
    CASE
        WHEN t.discount_id IS NOT NULL OR t.discount_pct > 0 THEN 'Discounted'
        ELSE 'Full Price'
    END
HAVING COUNT(t.transaction_id) >= 1
ORDER BY total_revenue_inr DESC;
