"""Checks on the marketing, churn and A/B test logic."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ab_test import two_proportion
from analysis import BOUNDS, STEP
from churn_model import NUM, snapshot


def test_sql_cac_matches_pandas(tables, sql_result):
    econ = sql_result("channel_economics.csv").set_index("channel")
    spend = tables["marketing_spend"].groupby("channel").spend.sum()
    n = tables["customers"].channel.value_counts()
    assert np.allclose(econ.cac, (spend / n).loc[econ.index], atol=0.1)


def test_response_curves_show_diminishing_returns(report):
    curves = report("response_curves.csv")
    assert ((curves.elasticity > 0) & (curves.elasticity < 1.1)).all()


def test_budget_optimiser_keeps_total_and_bounds(report):
    plan = report("budget_reallocation.csv")
    assert abs(plan.recommended_spend.sum() - plan.current_spend.sum()) <= STEP * len(plan) + 100 * len(plan)
    ratio = plan.recommended_spend / plan.current_spend
    assert (ratio >= BOUNDS[0] - 0.02).all() and (ratio <= BOUNDS[1] + 0.02).all()


def test_churn_features_do_not_use_the_future(tables):
    """Features built from all data must equal features built from data cut off at the snapshot."""
    cm, cust = tables["customer_months"], tables["customers"]
    snap = "2025-06-30"
    full = snapshot(cm, cust, snap).set_index("customer_id")[NUM]
    cut = snapshot(cm[cm.month <= "2025-06-01"], cust, snap).set_index("customer_id")[NUM]
    pd.testing.assert_frame_equal(full.sort_index(), cut.sort_index())


def test_churn_model_beats_random_and_is_calibrated(report):
    comp = report("churn_model_comparison.csv")
    assert comp.auc.max() > 0.65
    assert (comp.top10_lift > 2).all()
    groups = report("churn_model_by_group.csv")
    assert (abs(groups.actual_churn_pct - groups.predicted_churn_pct) < 5).all()


def test_retention_offer_recommendation_is_profitable(report):
    case = report("retention_offer_business_case.csv")
    rec = case[case.recommended]
    assert len(rec) == 1 and rec.net_value.iloc[0] > 0


def test_two_proportion_test_matches_scipy():
    r = two_proportion(400, 1000, 450, 1000)
    chi2_p = stats.chi2_contingency([[400, 600], [450, 550]], correction=False)[1]
    assert r["p_value"] == pytest.approx(chi2_p, rel=1e-6)
    assert r["ci_low_pts"] < r["lift_pts"] < r["ci_high_pts"]


def test_ab_test_randomisation_is_healthy(report):
    s = report("ab_test_summary.csv").iloc[0]
    assert s.srm_p_value > 0.01
