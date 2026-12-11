"""Churn prediction: who will cancel in the next 2 months, why, and who should get a retention offer.

Leakage-safe design: every row is a (customer, month-end snapshot). Features use only months up to the
snapshot, the label is "cancelled in the next 2 months". Training uses snapshots Jun 2024 - Jul 2025,
testing uses Sep 2025 (labels Oct-Nov), and the live worklist scores everyone subscribed on Dec 31 2025.
"""
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (CHARTS, DB_PATH, HORIZON_MONTHS, OFFER_COST, OFFER_SAVE_RATE, REPORTS, SCORE_SNAPSHOT,
                    TEST_SNAPSHOT, TRAIN_SNAPSHOTS)

plt.style.use("seaborn-v0_8-whitegrid")
CAT = ["channel", "plan", "region", "device", "age_band"]
NUM = ["tenure_month", "first_box_discount_pct", "activated", "boxes", "skipped_weeks", "app_sessions",
       "support_tickets", "late_deliveries", "skipped_3m", "tickets_3m", "late_3m", "sessions_3m",
       "sessions_trend", "avg_boxes_per_month", "lifetime_revenue"]
LABELS = {"tenure_month": "Months subscribed", "first_box_discount_pct": "First-box discount",
          "activated": "Ordered first box", "boxes": "Boxes last month", "skipped_weeks": "Weeks skipped last month",
          "app_sessions": "App sessions last month", "support_tickets": "Support tickets last month",
          "late_deliveries": "Late deliveries last month", "skipped_3m": "Weeks skipped (3 months)",
          "tickets_3m": "Support tickets (3 months)", "late_3m": "Late deliveries (3 months)",
          "sessions_3m": "App sessions (3-month avg)", "sessions_trend": "App use vs earlier",
          "avg_boxes_per_month": "Boxes per month (lifetime)", "lifetime_revenue": "Lifetime revenue",
          "channel": "Acquisition channel", "plan": "Plan", "region": "Region", "device": "Device", "age_band": "Age band"}
FUTURE_MONTHS = 12    # a saved established subscriber stays ~12 more months (1 / ~8% monthly churn)


def snapshot(cm, cust, snap):
    ms = (pd.Timestamp(snap) - pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")   # first day of the snapshot month
    hist = cm[cm.month <= ms]
    now = hist[(hist.month == ms) & (hist.churned == 0)].set_index("customer_id")
    if now.empty:
        return pd.DataFrame()
    last3_start = (pd.Timestamp(ms) - pd.DateOffset(months=2)).strftime("%Y-%m-%d")
    h = hist[hist.customer_id.isin(now.index)]
    r3 = h[h.month >= last3_start].groupby("customer_id").agg(
        skipped_3m=("skipped_weeks", "sum"), tickets_3m=("support_tickets", "sum"),
        late_3m=("late_deliveries", "sum"), sessions_3m=("app_sessions", "mean"))
    prior = h[h.month < last3_start].groupby("customer_id").app_sessions.mean()
    life = h.groupby("customer_id").agg(lifetime_revenue=("revenue", "sum"), boxes_total=("boxes", "sum"),
                                        gm_3m=("gross_margin", lambda s: s.tail(3).mean()))
    d = now[["tenure_month", "boxes", "skipped_weeks", "app_sessions", "support_tickets", "late_deliveries"]].join(r3).join(life)
    d["sessions_trend"] = ((d.sessions_3m + 1) / (prior.reindex(d.index) + 1)).fillna(1.0)
    d["avg_boxes_per_month"] = d.boxes_total / d.tenure_month
    d = d.join(cust.set_index("customer_id")[CAT + ["first_box_discount_pct", "activated"]])
    future = cm[(cm.month > ms) & (cm.month <= (pd.Timestamp(ms) + pd.DateOffset(months=HORIZON_MONTHS)).strftime("%Y-%m-%d"))]
    d["label"] = d.index.isin(future[future.churned == 1].customer_id).astype(int)
    d["snapshot"] = snap
    return d.reset_index()


def models():
    pre = lambda scale: ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", StandardScaler() if scale else "passthrough", NUM)])
    return {"Logistic regression": make_pipeline(pre(True), LogisticRegression(max_iter=2000, C=0.5)),
            "Gradient boosting": make_pipeline(pre(False), HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0))}


def metrics(y, p):
    top = p >= np.quantile(p, 0.9)
    return {"auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "top10_capture_pct": 100 * y[top].sum() / y.sum(), "top10_lift": y[top].mean() / y.mean()}


def fmt(v):
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def late_delivery_impact(model, live):
    """What-if: same customers, but no late deliveries (and none of the support tickets they cause)."""
    cf = live.copy()
    cf["late_deliveries"] = 0
    cf["late_3m"] = 0
    cf["support_tickets"] = np.minimum(cf.support_tickets, 0)
    cf["tickets_3m"] = np.maximum(cf.tickets_3m - live.late_3m, 0)
    p_now, p_cf = live.churn_probability, model.predict_proba(cf[CAT + NUM])[:, 1]
    out = []
    for region, idx in live.groupby("region").groups.items():
        extra = (p_now[idx] - p_cf[live.index.get_indexer(idx)]).sum()
        out.append({"region": region, "subscribers": len(idx), "late_deliveries_last_3m": int(live.loc[idx, "late_3m"].sum()),
                    "extra_cancellations_next_2m": round(extra, 1),
                    "gross_margin_at_risk": round(extra * FUTURE_MONTHS * live.loc[idx, "gm_3m"].clip(lower=0).mean(), -2)})
    return pd.DataFrame(out).sort_values("extra_cancellations_next_2m", ascending=False)


def reason(r):
    if r.late_3m > 0:
        return "Late deliveries", "Apologise and give a delivery credit; escalate to fulfilment"
    if r.tickets_3m > 0:
        return "Support problems", "Call from a senior support agent"
    if r.skipped_3m >= 5:
        return "Skipping boxes", "Offer a pause or a smaller plan instead of cancelling"
    if r.sessions_trend < 0.6:
        return "Using the app less", "Personalised recipe picks + reminder to choose meals"
    if r.tenure_month <= 2:
        return "New customer", "Onboarding check-in and cooking tips"
    return "General risk", "Loyalty credit on next box"


def business_case(test, p):
    d = test.assign(p=p).sort_values("p", ascending=False).reset_index(drop=True)
    d["future_value"] = FUTURE_MONTHS * d.gm_3m.clip(lower=0)
    rows = []
    for pct in range(5, 55, 5):
        k = int(len(d) * pct / 100)
        top = d.iloc[:k]
        saved = (top.label * top.future_value).sum() * OFFER_SAVE_RATE
        cost = k * OFFER_COST
        rows.append({"contact_top_pct": pct, "customers_contacted": k, "churners_reached": int(top.label.sum()),
                     "share_of_all_churners_pct": round(100 * top.label.sum() / d.label.sum(), 1),
                     "gross_margin_saved": round(saved), "offer_cost": round(cost), "net_value": round(saved - cost)})
    return pd.DataFrame(rows)


def drivers(model, test):
    sample = test.sample(min(6000, len(test)), random_state=0)
    imp = permutation_importance(model, sample[CAT + NUM], sample.label, scoring="roc_auc", n_repeats=5, random_state=0)
    out = pd.DataFrame({"feature": CAT + NUM, "auc_drop": imp.importances_mean}).sort_values("auc_drop", ascending=False)
    rows = []
    for f in out.feature.head(8):
        if f in CAT:
            rates = test.groupby(f).label.mean()
            effect = f"highest: {rates.idxmax()} ({100 * rates.max():.0f}%), lowest: {rates.idxmin()} ({100 * rates.min():.0f}%)"
        else:
            q25, q75 = test[f].quantile([0.25, 0.75])
            if q75 > q25:
                hi, lo = test.loc[test[f] >= q75, "label"].mean(), test.loc[test[f] <= q25, "label"].mean()
                effect = f"churn {100 * hi:.0f}% in the top quarter (>= {fmt(q75)}) vs {100 * lo:.0f}% in the bottom quarter (<= {fmt(q25)})"
            else:
                hi, lo = test.loc[test[f] > q25, "label"].mean(), test.loc[test[f] <= q25, "label"].mean()
                effect = f"churn {100 * hi:.0f}% when above {fmt(q25)} vs {100 * lo:.0f}% otherwise"
        rows.append({"driver": LABELS[f], "importance_auc_drop": round(out.set_index("feature").auc_drop[f], 4),
                     "what_we_see": effect})
    return pd.DataFrame(rows)


def chart(comp, case, drv, best):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    d = drv.iloc[::-1]
    axes[0].barh(d.driver, d.importance_auc_drop, color="#2563eb")
    axes[0].set(title=f"What predicts cancelling ({best})", xlabel="Drop in AUC when the feature is shuffled")
    axes[1].plot(case.contact_top_pct, case.net_value / 1e3, marker="o", color="#16a34a")
    bestrow = case[case.recommended].iloc[0]
    axes[1].annotate(f"recommended: top {bestrow.contact_top_pct:.0f}%\n${bestrow.net_value / 1e3:,.0f}K net per 2 months",
                     (bestrow.contact_top_pct, bestrow.net_value / 1e3), textcoords="offset points", xytext=(10, -30))
    axes[1].set(title="Retention offer: net value by how many we contact (Sep-2025 test)",
                xlabel="% of subscribers contacted (highest risk first)", ylabel="Net value ($K)")
    fig.tight_layout(); fig.savefig(CHARTS / "churn_model.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    con = sqlite3.connect(DB_PATH)
    cm = pd.read_sql("SELECT * FROM customer_months", con)
    cust = pd.read_sql("SELECT * FROM customers", con)
    snaps = pd.date_range(*TRAIN_SNAPSHOTS, freq="ME").strftime("%Y-%m-%d")
    train = pd.concat([snapshot(cm, cust, s) for s in snaps], ignore_index=True)
    test = snapshot(cm, cust, TEST_SNAPSHOT)
    print(f"train rows {len(train):,} ({len(snaps)} snapshots, churn {train.label.mean():.1%}); "
          f"test rows {len(test):,} (churn {test.label.mean():.1%})")

    results, fitted = [], {}
    for name, model in models().items():
        model.fit(train[CAT + NUM], train.label)
        p = model.predict_proba(test[CAT + NUM])[:, 1]
        fitted[name] = (model, p)
        results.append({"model": name, **{k: round(v, 3) for k, v in metrics(test.label.values, p).items()}})
    comp = pd.DataFrame(results)
    comp.to_csv(REPORTS / "churn_model_comparison.csv", index=False)
    best = comp.loc[comp.auc.idxmax(), "model"]
    model, p = fitted[best]

    drv = drivers(model, test)
    drv.to_csv(REPORTS / "churn_drivers.csv", index=False)
    case = business_case(test, p)
    case.to_csv(REPORTS / "retention_offer_business_case.csv", index=False)
    # the curve is flat near the top: contact the smallest group that gets 90% of the best net value
    best_pct = int(case.loc[case.net_value >= 0.9 * case.net_value.max(), "contact_top_pct"].min())
    case["recommended"] = case.contact_top_pct == best_pct

    groups = []
    for g in ["region", "age_band", "plan"]:
        for val, sub in test.assign(p=p).groupby(g):
            groups.append({"group": g, "value": val, "customers": len(sub), "actual_churn_pct": round(100 * sub.label.mean(), 1),
                           "predicted_churn_pct": round(100 * sub.p.mean(), 1),
                           "auc": round(roc_auc_score(sub.label, sub.p), 3)})
    pd.DataFrame(groups).to_csv(REPORTS / "churn_model_by_group.csv", index=False)

    live = snapshot(cm, cust, SCORE_SNAPSHOT)
    live["churn_probability"] = model.predict_proba(live[CAT + NUM])[:, 1]
    late = late_delivery_impact(model, live)
    late.to_csv(REPORTS / "late_delivery_impact.csv", index=False)
    cutoff = np.quantile(live.churn_probability, 1 - best_pct / 100)
    work = live[live.churn_probability >= cutoff].copy()
    work[["main_reason", "suggested_action"]] = work.apply(lambda r: pd.Series(reason(r)), axis=1)
    work["monthly_gross_margin"] = work.gm_3m.round(2)
    work["expected_value_of_offer"] = (work.churn_probability * OFFER_SAVE_RATE * FUTURE_MONTHS
                                       * work.gm_3m.clip(lower=0) - OFFER_COST).round(2)
    cols = ["customer_id", "churn_probability", "main_reason", "suggested_action", "monthly_gross_margin",
            "expected_value_of_offer", "tenure_month", "plan", "region", "channel"]
    work = work.sort_values("churn_probability", ascending=False)[cols]
    work["churn_probability"] = work.churn_probability.round(3)
    work.to_csv(REPORTS / "retention_worklist_jan_2026.csv", index=False)
    chart(comp, case, drv, best)
    case.to_csv(REPORTS / "retention_offer_business_case.csv", index=False)

    pd.set_option("display.width", 200)
    print(comp.to_string(index=False)); print(f"best: {best}")
    print(drv.to_string(index=False))
    print(case.to_string(index=False))
    print(pd.DataFrame(groups).to_string(index=False))
    print(late.to_string(index=False))
    print(f"\nworklist: {len(work):,} customers (top {best_pct}%)"); print(work.main_reason.value_counts())
