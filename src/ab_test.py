"""Onboarding A/B test (Sep 1 - Oct 15 2025): did the new guided onboarding work?

Checks, in the order a careful analyst runs them:
  1. Sample ratio mismatch: was the 50/50 split really 50/50? If not, the test is broken.
  2. Primary metric: activation (ordered the first box within 14 days). Two-proportion z-test + 95% CI.
  3. Secondary metric: still subscribed 60 days after signup.
  4. Guardrails: support tickets and first-month revenue must not get worse.
  5. Power: was the test big enough to detect the effects we care about?
  6. Bayesian view: probability the new onboarding is better, which is easier for stakeholders to read.
  7. Business impact if we roll it out to every new customer.
"""
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import AB_ALPHA, CHARTS, DB_PATH, REPORTS

plt.style.use("seaborn-v0_8-whitegrid")
rng = np.random.default_rng(0)
Z = stats.norm.ppf(1 - AB_ALPHA / 2)
Z_POWER = stats.norm.ppf(0.80)


def load(con):
    q = """SELECT c.customer_id, c.experiment_variant AS variant, c.device, c.channel, c.activated,
                  c.signup_date, c.churn_date,
                  m.support_tickets AS tickets_month1, m.revenue AS revenue_month1
           FROM customers c JOIN customer_months m ON m.customer_id = c.customer_id AND m.tenure_month = 1
           WHERE c.experiment_variant IS NOT NULL"""
    d = pd.read_sql(q, con)
    days = (pd.to_datetime(d.churn_date) - pd.to_datetime(d.signup_date)).dt.days
    d["retained_60d"] = (d.churn_date.isna() | (days > 60)).astype(int)
    return d


def two_proportion(x_c, n_c, x_t, n_t):
    p_c, p_t = x_c / n_c, x_t / n_t
    pooled = (x_c + x_t) / (n_c + n_t)
    z = (p_t - p_c) / np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    diff = p_t - p_c
    prob_better = (rng.beta(1 + x_t, 1 + n_t - x_t, 200_000) > rng.beta(1 + x_c, 1 + n_c - x_c, 200_000)).mean()
    mde = (Z + Z_POWER) * np.sqrt(2 * p_c * (1 - p_c) / ((n_c + n_t) / 2))
    n_needed = int(np.ceil((Z + Z_POWER) ** 2 * (p_c * (1 - p_c) + p_t * (1 - p_t)) / diff ** 2)) if diff else None
    return {"control": p_c, "treatment": p_t, "lift_pts": 100 * diff, "ci_low_pts": 100 * (diff - Z * se),
            "ci_high_pts": 100 * (diff + Z * se), "p_value": 2 * stats.norm.sf(abs(z)),
            "prob_treatment_better": prob_better, "mde_pts_at_80pct_power": 100 * mde,
            "n_per_group_needed_for_this_lift": n_needed}


def welch(a, b):
    t, p = stats.ttest_ind(b, a, equal_var=False)
    diff = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"control": a.mean(), "treatment": b.mean(), "difference": diff,
            "ci_low": diff - Z * se, "ci_high": diff + Z * se, "p_value": p}


def analyse(d):
    c, t = d[d.variant == "control"], d[d.variant == "treatment"]
    srm_p = stats.chisquare([len(c), len(t)]).pvalue
    rows = []
    for metric, label in [("activated", "Activation (first box ordered within 14 days)"),
                          ("retained_60d", "Still subscribed after 60 days")]:
        r = two_proportion(c[metric].sum(), len(c), t[metric].sum(), len(t))
        rows.append({"metric": label, "type": "primary" if metric == "activated" else "secondary", **r})
    res = pd.DataFrame(rows)
    guard = []
    for metric, label, worse_if in [("tickets_month1", "Support tickets per customer (month 1)", "higher"),
                                    ("revenue_month1", "First-month revenue per activated customer ($)", "lower")]:
        a, b = c[metric], t[metric]
        if metric == "revenue_month1":
            a, b = a[c.activated == 1], b[t.activated == 1]
        g = welch(a, b)
        harmed = (g["ci_low"] > 0) if worse_if == "higher" else (g["ci_high"] < 0)
        guard.append({"guardrail": label, **g, "significantly_worse": bool(harmed)})
    seg = []
    for dev, sub in d.groupby("device"):
        sc, st = sub[sub.variant == "control"], sub[sub.variant == "treatment"]
        r = two_proportion(sc.activated.sum(), len(sc), st.activated.sum(), len(st))
        seg.append({"device": dev, "n": len(sub), "control_pct": 100 * r["control"], "treatment_pct": 100 * r["treatment"],
                    "lift_pts": r["lift_pts"], "p_value": r["p_value"]})
    seg = pd.DataFrame(seg)
    # Holm correction because we are now testing several segments at once
    order = seg.p_value.argsort().values
    adj = np.empty(len(seg))
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1, (len(seg) - rank) * seg.p_value.iloc[i]))
        adj[i] = running
    seg["p_value_holm"] = adj
    return len(c), len(t), srm_p, res, pd.DataFrame(guard), seg


def impact(con, lift_pts):
    """Value of one extra activated customer = 12-month gross margin of activated minus non-activated (2024 signups)."""
    q = """SELECT c.activated, SUM(m.gross_margin) / COUNT(DISTINCT c.customer_id) AS gm_12m
           FROM customers c JOIN customer_months m USING (customer_id)
           WHERE c.signup_date < '2025-01-01' AND m.tenure_month <= 12 GROUP BY c.activated"""
    v = pd.read_sql(q, con).set_index("activated").gm_12m
    signups = con.execute("SELECT COUNT(*) FROM customers WHERE signup_date >= '2025-01-01'").fetchone()[0]
    extra = signups * lift_pts / 100
    return {"signups_per_year": signups, "value_per_extra_activation": float(round(v[1] - v[0], 0)),
            "extra_activated_customers_per_year": round(extra), "extra_12m_gross_margin_per_year": float(round(extra * (v[1] - v[0]), -3))}


def chart(res):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(res))
    for k, (arm, color) in enumerate([("control", "#9ca3af"), ("treatment", "#2563eb")]):
        axes[0].bar(x + (k - 0.5) * 0.38, 100 * res[arm], 0.38, color=color, label=arm.capitalize())
    axes[0].set_xticks(x, ["Activation", "Retained 60 days"]); axes[0].set_ylim(50, 100); axes[0].legend()
    axes[0].set(title="Onboarding test: rate per group", ylabel="%")
    axes[1].errorbar(res.lift_pts, x, xerr=[res.lift_pts - res.ci_low_pts, res.ci_high_pts - res.lift_pts],
                     fmt="o", color="#2563eb", capsize=6)
    axes[1].axvline(0, color="black", lw=0.8); axes[1].set_yticks(x, ["Activation", "Retained 60 days"])
    axes[1].set(title="Lift with 95% confidence interval", xlabel="Percentage points (new onboarding - old)")
    fig.tight_layout(); fig.savefig(CHARTS / "ab_test.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    con = sqlite3.connect(DB_PATH)
    d = load(con)
    n_c, n_t, srm_p, res, guard, seg = analyse(d)
    prim, sec = res.iloc[0], res.iloc[1]
    imp = impact(con, prim.lift_pts)
    if srm_p < 0.01:
        decision = "Do not trust: sample ratio mismatch, fix the randomisation and re-run."
    elif prim.p_value < AB_ALPHA and not guard.significantly_worse.any():
        decision = ("Ship the new onboarding: activation is significantly higher and no guardrail got worse. "
                    + (("60-day retention also improved (p < 0.05), but the lift is smaller than the test was sized to "
                        "detect, so treat it as promising and confirm it over the next months.")
                       if sec.p_value < AB_ALPHA and sec.lift_pts < sec.mde_pts_at_80pct_power else
                       "60-day retention also improved significantly." if sec.p_value < AB_ALPHA else
                       "60-day retention points the same way but the test was too small to confirm it; keep monitoring."))
    else:
        decision = "Do not ship yet: no significant improvement in activation (or a guardrail got worse)."
    summary = pd.DataFrame([{"control_n": n_c, "treatment_n": n_t, "srm_p_value": round(srm_p, 3), "decision": decision, **imp}])

    res.round(4).to_csv(REPORTS / "ab_test_results.csv", index=False)
    guard.round(4).to_csv(REPORTS / "ab_test_guardrails.csv", index=False)
    seg.round(4).to_csv(REPORTS / "ab_test_by_device.csv", index=False)
    summary.to_csv(REPORTS / "ab_test_summary.csv", index=False)
    chart(res)

    pd.set_option("display.width", 220)
    print(f"control {n_c}, treatment {n_t}, SRM p = {srm_p:.3f}")
    print(res.round(4).to_string(index=False)); print(guard.round(3).to_string(index=False))
    print(seg.round(3).to_string(index=False)); print(imp); print(decision)
