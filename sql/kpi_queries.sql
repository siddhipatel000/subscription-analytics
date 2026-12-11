-- name: monthly_kpis
-- Headline KPIs per month: signups, active base, churn, revenue, marketing spend and blended CAC.
WITH base AS (
    SELECT month,
           COUNT(*)                         AS active_customers,
           SUM(tenure_month = 1)            AS new_customers,
           SUM(churned)                     AS churned_customers,
           SUM(revenue)                     AS revenue,
           SUM(gross_margin)                AS gross_margin
    FROM customer_months
    GROUP BY month
),
spend AS (SELECT month, SUM(spend) AS marketing_spend FROM marketing_spend GROUP BY month)
SELECT b.month, b.new_customers, b.active_customers, b.churned_customers,
       ROUND(100.0 * b.churned_customers / b.active_customers, 1)  AS churn_rate_pct,
       ROUND(b.revenue, 0)                                          AS revenue,
       ROUND(b.gross_margin, 0)                                     AS gross_margin,
       ROUND(s.marketing_spend, 0)                                  AS marketing_spend,
       ROUND(s.marketing_spend / b.new_customers, 1)                AS blended_cac
FROM base b JOIN spend s USING (month)
ORDER BY b.month;

-- name: channel_economics
-- Q1. Which channels are worth the money? CAC vs 12-month gross margin per customer.
-- Only 2024 signups are used for the 12-month value so every customer has a full year of history.
WITH spend AS (SELECT channel, SUM(spend) AS spend FROM marketing_spend GROUP BY channel),
signups AS (SELECT channel, COUNT(*) AS customers FROM customers GROUP BY channel),
value_12m AS (
    SELECT c.channel,
           COUNT(DISTINCT c.customer_id)                                        AS cohort_customers,
           SUM(CASE WHEN m.tenure_month <= 12 THEN m.gross_margin ELSE 0 END)   AS gm_12m,
           SUM(m.tenure_month = 12)                                             AS active_month_12
    FROM customers c JOIN customer_months m USING (customer_id)
    WHERE c.signup_date < '2025-01-01'
    GROUP BY c.channel
)
SELECT s.channel, g.customers,
       ROUND(s.spend, 0)                                           AS total_spend,
       ROUND(s.spend / g.customers, 1)                             AS cac,
       ROUND(v.gm_12m / v.cohort_customers, 1)                     AS gross_margin_12m_per_customer,
       ROUND(100.0 * v.active_month_12 / v.cohort_customers, 1)    AS retained_month_12_pct,
       ROUND((v.gm_12m / v.cohort_customers) / (s.spend / g.customers), 2) AS ltv12_to_cac
FROM spend s JOIN signups g USING (channel) JOIN value_12m v USING (channel)
ORDER BY ltv12_to_cac DESC;

-- name: cohort_retention
-- Q2. Share of each monthly signup cohort still subscribed N months after signing up.
WITH cohort AS (
    SELECT customer_id, substr(signup_date, 1, 7) AS cohort FROM customers
),
sizes AS (SELECT cohort, COUNT(*) AS cohort_size FROM cohort GROUP BY cohort)
SELECT c.cohort, m.tenure_month - 1 AS months_since_signup, s.cohort_size,
       COUNT(*)                                       AS active_customers,
       ROUND(100.0 * COUNT(*) / s.cohort_size, 1)     AS retention_pct
FROM cohort c JOIN customer_months m USING (customer_id) JOIN sizes s USING (cohort)
GROUP BY c.cohort, m.tenure_month
ORDER BY c.cohort, months_since_signup;

-- name: revenue_bridge
-- Revenue growth accounting: revenue from new customers vs revenue lost to last month's cancellations.
WITH monthly AS (
    SELECT month,
           SUM(revenue)                                   AS revenue,
           SUM(CASE WHEN tenure_month = 1 THEN revenue END) AS new_customer_revenue,
           SUM(CASE WHEN churned = 1 THEN revenue END)      AS revenue_of_churners
    FROM customer_months GROUP BY month
)
SELECT month,
       ROUND(revenue, 0)                                                   AS revenue,
       ROUND(revenue - LAG(revenue) OVER (ORDER BY month), 0)              AS change_vs_last_month,
       ROUND(new_customer_revenue, 0)                                      AS new_customer_revenue,
       ROUND(LAG(revenue_of_churners) OVER (ORDER BY month), 0)            AS revenue_lost_to_churn
FROM monthly ORDER BY month;

-- name: early_churn_by_discount
-- Do deep first-box discounts attract customers who leave? Share cancelling within 2 months.
SELECT c.channel, c.first_box_discount_pct,
       COUNT(*)                                                                   AS customers,
       ROUND(100.0 * AVG(EXISTS (SELECT 1 FROM customer_months m
                                 WHERE m.customer_id = c.customer_id
                                   AND m.churned = 1 AND m.tenure_month <= 2)), 1) AS churned_within_2_months_pct
FROM customers c
WHERE c.signup_date < '2025-11-01'
GROUP BY c.channel, c.first_box_discount_pct
HAVING COUNT(*) >= 200
ORDER BY c.channel, c.first_box_discount_pct;

-- name: late_deliveries_by_region
-- Operations check: late deliveries per 100 boxes and churn rate, per region and quarter.
SELECT c.region,
       substr(m.month, 1, 4) || '-Q' || ((CAST(substr(m.month, 6, 2) AS INTEGER) + 2) / 3) AS quarter,
       ROUND(100.0 * SUM(m.late_deliveries) / SUM(m.boxes), 1)  AS late_per_100_boxes,
       ROUND(100.0 * AVG(m.churned), 1)                         AS churn_rate_pct
FROM customer_months m JOIN customers c USING (customer_id)
GROUP BY c.region, quarter
ORDER BY c.region, quarter;

-- name: revenue_concentration
-- How concentrated is revenue? Lifetime revenue share by customer decile (NTILE window function).
WITH lifetime AS (
    SELECT customer_id, SUM(revenue) AS revenue FROM customer_months GROUP BY customer_id
),
ranked AS (SELECT revenue, NTILE(10) OVER (ORDER BY revenue DESC) AS decile FROM lifetime)
SELECT decile,
       COUNT(*)                                                      AS customers,
       ROUND(SUM(revenue), 0)                                        AS revenue,
       ROUND(100.0 * SUM(revenue) / SUM(SUM(revenue)) OVER (), 1)    AS revenue_share_pct,
       ROUND(100.0 * SUM(SUM(revenue)) OVER (ORDER BY decile) / SUM(SUM(revenue)) OVER (), 1) AS cumulative_share_pct
FROM ranked GROUP BY decile ORDER BY decile;
