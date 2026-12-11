-- Star schema for the subscription business.
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS customer_months;
DROP TABLE IF EXISTS marketing_spend;

-- One row per customer (dimension).
CREATE TABLE customers (
    customer_id            INTEGER PRIMARY KEY,
    signup_date            TEXT NOT NULL,
    channel                TEXT NOT NULL,
    region                 TEXT NOT NULL,
    age_band               TEXT NOT NULL,
    device                 TEXT NOT NULL,
    plan                   TEXT NOT NULL,
    first_box_discount_pct REAL NOT NULL,
    experiment_variant     TEXT,             -- 'control' / 'treatment' for onboarding A/B test signups
    activated              INTEGER NOT NULL, -- placed a first order within 14 days
    churn_date             TEXT              -- NULL = still subscribed
);

-- One row per customer per month they were subscribed (fact).
CREATE TABLE customer_months (
    customer_id     INTEGER NOT NULL REFERENCES customers(customer_id),
    month           TEXT NOT NULL,
    tenure_month    INTEGER NOT NULL,        -- 1 = signup month
    boxes           INTEGER NOT NULL,
    skipped_weeks   INTEGER NOT NULL,
    revenue         REAL NOT NULL,
    gross_margin    REAL NOT NULL,
    app_sessions    INTEGER NOT NULL,
    support_tickets INTEGER NOT NULL,
    late_deliveries INTEGER NOT NULL,
    churned         INTEGER NOT NULL,        -- cancelled at the end of this month
    PRIMARY KEY (customer_id, month)
);

-- Monthly marketing spend per acquisition channel (fact).
CREATE TABLE marketing_spend (
    month   TEXT NOT NULL,
    channel TEXT NOT NULL,
    spend   REAL NOT NULL,
    PRIMARY KEY (month, channel)
);

CREATE INDEX idx_cm_month ON customer_months(month);
CREATE INDEX idx_cust_channel ON customers(channel);
