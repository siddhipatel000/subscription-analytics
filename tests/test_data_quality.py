"""Data-quality checks on the subscription data warehouse."""
import pandas as pd


def test_keys_are_unique(tables):
    assert tables["customers"].customer_id.is_unique
    assert not tables["customer_months"].duplicated(["customer_id", "month"]).any()
    assert not tables["marketing_spend"].duplicated(["month", "channel"]).any()


def test_every_month_row_has_a_customer(tables):
    assert tables["customer_months"].customer_id.isin(tables["customers"].customer_id).all()


def test_subscription_months_are_continuous(tables):
    """Tenure goes 1, 2, 3 ... with no gaps, and starts in the signup month."""
    cm = tables["customer_months"].sort_values(["customer_id", "month"])
    assert (cm.groupby("customer_id").tenure_month.diff().dropna() == 1).all()
    first = cm[cm.tenure_month == 1].set_index("customer_id").month.str[:7]
    signup = tables["customers"].set_index("customer_id").signup_date.str[:7]
    assert (first == signup.loc[first.index]).all()


def test_no_activity_after_cancelling(tables):
    cm = tables["customer_months"]
    churn_rows = cm[cm.churned == 1]
    assert churn_rows.customer_id.is_unique                      # a customer cancels at most once
    last = cm.groupby("customer_id").month.max()
    assert (churn_rows.set_index("customer_id").month == last.loc[churn_rows.customer_id].values).all()


def test_churn_date_matches_fact_table(tables):
    c = tables["customers"].set_index("customer_id")
    churned_ids = tables["customer_months"].query("churned == 1").customer_id
    assert set(churned_ids) == set(c[c.churn_date.notna()].index)


def test_values_are_plausible(tables):
    cm = tables["customer_months"]
    assert (cm.revenue >= 0).all() and (cm.boxes.between(0, 4)).all()
    assert (cm.boxes + cm.skipped_weeks <= 4).all()
    assert (tables["marketing_spend"].spend > 0).all()
    monthly_churn = cm.churned.mean()
    assert 0.05 < monthly_churn < 0.15
