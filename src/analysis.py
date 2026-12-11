"""Marketing and retention analysis.

1. Channel economics and budget optimiser: fit a diminishing-returns curve per paid channel,
   then move budget to where the next dollar buys the most 12-month gross margin.
2. Cohort retention and revenue bridge.
3. Customer segments (rule-based, easy to explain to a marketing team).
"""
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CHARTS, DB_PATH, PAID_CHANNELS, REPORTS, SQL_RESULTS

plt.style.use("seaborn-v0_8-whitegrid")
STEP = 1_000             # budget is moved in $1K steps
BOUNDS = (0.5, 1.5)      # each channel stays within 50-150% of today's spend (close to the range we observed)


# ---------------------------------------------------------------- 1. channels
def fit_response_curves(con):
    """log(signups) = a_channel + b_channel * log(spend) + month-of-year effect (shared).

    b is the spend elasticity: b = 0.6 means +10% spend gives about +6% signups.
    """
    q = """SELECT s.month, s.channel, s.spend, COUNT(c.customer_id) AS signups
           FROM marketing_spend s LEFT JOIN customers c
             ON c.channel = s.channel AND substr(c.signup_date, 1, 7) = substr(s.month, 1, 7)
           GROUP BY s.month, s.channel"""
    d = pd.read_sql(q, con)
    d = d[d.channel.isin(PAID_CHANNELS)].copy()
    d["moy"] = pd.to_datetime(d.month).dt.month
    X = []
    for ch in PAID_CHANNELS:
        X += [(d.channel == ch).astype(float), (d.channel == ch) * np.log(d.spend)]
    X += [(d.moy == m).astype(float) for m in range(2, 13)]
    X = np.column_stack(X)
    coef, *_ = np.linalg.lstsq(X, np.log(d.signups), rcond=None)
    resid = np.log(d.signups) - X @ coef
    r2 = 1 - resid.var() / np.log(d.signups).var()
    sigma2 = (resid ** 2).sum() / (len(d) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    season = np.r_[0, coef[8:]]                       # month-of-year effects, January = 0
    curves = pd.DataFrame({"channel": PAID_CHANNELS, "intercept": coef[0:8:2], "elasticity": coef[1:8:2],
                           "elasticity_se": se[1:8:2]})
    curves["avg_season"] = np.log(np.exp(season).mean())
    current = d[d.month >= "2025-01-01"].groupby("channel").spend.mean()
    curves["current_monthly_spend"] = curves.channel.map(current)
    return curves, r2


def signups_at(curve, spend):
    return np.exp(curve.intercept + curve.avg_season + curve.elasticity * np.log(spend))


def optimise_budget(curves, value_per_customer):
    """Greedy allocation: keep the total budget, give each $1K to the channel with the highest marginal value."""
    cur = curves.set_index("channel")
    total = cur.current_monthly_spend.sum()
    lo, hi = cur.current_monthly_spend * BOUNDS[0], cur.current_monthly_spend * BOUNDS[1]
    alloc = lo.copy()
    value = lambda ch, s: signups_at(cur.loc[ch], s) * value_per_customer[ch]
    while alloc.sum() + STEP <= total:
        gains = {ch: value(ch, alloc[ch] + STEP) - value(ch, alloc[ch]) for ch in alloc.index if alloc[ch] + STEP <= hi[ch]}
        best = max(gains, key=gains.get)
        alloc[best] += STEP
    rows = []
    for ch in cur.index:
        s0, s1 = cur.loc[ch, "current_monthly_spend"], alloc[ch]
        n0, n1 = signups_at(cur.loc[ch], s0), signups_at(cur.loc[ch], s1)
        marginal_cac = STEP / (signups_at(cur.loc[ch], s0 + STEP) - n0)
        rows.append({"channel": ch, "elasticity": round(cur.loc[ch, "elasticity"], 2),
                     "elasticity_95ci": f"{cur.loc[ch, 'elasticity'] - 1.96 * cur.loc[ch, 'elasticity_se']:.2f}"
                                        f" to {cur.loc[ch, 'elasticity'] + 1.96 * cur.loc[ch, 'elasticity_se']:.2f}",
                     "current_spend": round(s0, -2), "recommended_spend": round(s1, -2),
                     "change_pct": round(100 * (s1 / s0 - 1), 0),
                     "current_signups": round(n0), "recommended_signups": round(n1),
                     "marginal_cac_today": round(marginal_cac, 0),
                     "value_per_customer_12m": round(value_per_customer[ch], 0),
                     "gm12_current": n0 * value_per_customer[ch], "gm12_recommended": n1 * value_per_customer[ch]})
    return pd.DataFrame(rows)


def chart_channels(econ, plan):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    e = econ.sort_values("ltv12_to_cac")
    y = np.arange(len(e))
    axes[0].barh(y - 0.2, e.cac, 0.4, color="#dc2626", label="Cost to acquire (CAC)")
    axes[0].barh(y + 0.2, e.gross_margin_12m_per_customer, 0.4, color="#2563eb", label="12-month gross margin")
    for i, r in enumerate(e.itertuples()):
        axes[0].text(max(r.cac, r.gross_margin_12m_per_customer) + 8, i, f"{r.ltv12_to_cac:.1f}x", va="center", fontsize=9)
    axes[0].set_yticks(y, e.channel); axes[0].legend(loc="lower right")
    axes[0].set(title="What a customer costs vs what they earn us", xlabel="$ per customer")
    p = plan.sort_values("change_pct")
    axes[1].barh(p.channel, p.change_pct, color=np.where(p.change_pct >= 0, "#16a34a", "#dc2626"))
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set(title="Recommended budget change (same total budget)", xlabel="% change in monthly spend")
    fig.tight_layout(); fig.savefig(CHARTS / "channel_economics.png", dpi=120); plt.close(fig)


# ---------------------------------------------------------------- 2. retention
def chart_retention(cohorts, bridge):
    pivot = cohorts.pivot(index="cohort", columns="months_since_signup", values="retention_pct").iloc[:, :13]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    im = axes[0].imshow(pivot.values, cmap="Blues", aspect="auto", vmin=0, vmax=100)
    axes[0].set_xticks(range(pivot.shape[1]), pivot.columns)
    axes[0].set_yticks(range(len(pivot)), pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v) and j > 0:
                axes[0].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                             color="white" if v > 55 else "black")
    axes[0].set(title="Cohort retention: % still subscribed", xlabel="Months since signup", ylabel="Signup month")
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], fraction=0.03)
    b = bridge.dropna()
    x = pd.to_datetime(b.month)
    axes[1].bar(x, b.new_customer_revenue / 1e3, width=20, color="#2563eb", label="Revenue from new customers")
    axes[1].bar(x, -b.revenue_lost_to_churn / 1e3, width=20, color="#dc2626", label="Revenue lost to cancellations")
    axes[1].plot(x, b.change_vs_last_month / 1e3, color="black", marker="o", ms=3, label="Net change (incl. existing customers)")
    axes[1].axhline(0, color="black", lw=0.8); axes[1].legend(fontsize=8)
    axes[1].set(title="Monthly revenue bridge ($K)", ylabel="$K")
    fig.tight_layout(); fig.savefig(CHARTS / "retention.png", dpi=120); plt.close(fig)


# ---------------------------------------------------------------- 3. segments
SEGMENT_ACTIONS = {
    "Loyal regulars": "Protect: early access to new recipes, referral rewards (they bring the best customers).",
    "New (first 3 months)": "Onboard: recipe-picking reminders, first-month check-in, avoid a second deep discount.",
    "Skipping / fading": "Rescue: pause option instead of cancel, personalised menu, targeted credit (see churn model).",
    "Steady": "Grow: add-ons and upgrade to quarterly plan for a lower price per box.",
    "Recently cancelled": "Win back within 90 days: 'we miss you' offer on their favourite recipes.",
    "Lapsed": "Low priority: include in seasonal campaigns only.",
}


def segments(con, as_of="2025-12-01"):
    m = pd.read_sql("SELECT * FROM customer_months", con)
    c = pd.read_sql("SELECT customer_id, churn_date FROM customers", con)
    last = m[m.month == as_of].set_index("customer_id")
    recent = m[m.month >= "2025-10-01"].groupby("customer_id")
    recent3 = recent.agg(skipped_3m=("skipped_weeks", "sum"), sessions_3m=("app_sessions", "mean"))
    earlier = m[m.month < "2025-10-01"].groupby("customer_id").app_sessions.mean().rename("sessions_before")
    life = m.groupby("customer_id").agg(boxes=("boxes", "sum"), months=("month", "count"), revenue=("revenue", "sum"))
    d = c.set_index("customer_id").join(life).join(recent3).join(earlier)
    d["active"] = d.index.isin(last[last.churned == 0].index)
    d["tenure"] = last.tenure_month.reindex(d.index)
    d["dec_revenue"] = last.revenue.reindex(d.index).fillna(0)
    d["boxes_per_month"] = d.boxes / d.months
    fading = (d.skipped_3m >= 5) | (d.sessions_3m < 0.5 * d.sessions_before)
    d["segment"] = np.select(
        [d.active & (d.tenure <= 3), d.active & fading, d.active & (d.tenure >= 6) & (d.boxes_per_month >= 3),
         d.active, d.churn_date >= "2025-10-01"],
        ["New (first 3 months)", "Skipping / fading", "Loyal regulars", "Steady", "Recently cancelled"], "Lapsed")
    active_rev = d.loc[d.active, "dec_revenue"].sum()
    s = d.groupby("segment").agg(customers=("revenue", "size"), avg_lifetime_revenue=("revenue", "mean"),
                                 avg_boxes_per_month=("boxes_per_month", "mean"), dec_revenue=("dec_revenue", "sum"))
    active_segments = ["Loyal regulars", "New (first 3 months)", "Skipping / fading", "Steady"]
    s["share_of_active_revenue_pct"] = np.where(s.index.isin(active_segments), 100 * s.dec_revenue / active_rev, np.nan)
    s = s.drop(columns="dec_revenue")
    s["action"] = s.index.map(SEGMENT_ACTIONS)
    order = list(SEGMENT_ACTIONS)
    return s.reindex(order).reset_index().round(1)


if __name__ == "__main__":
    con = sqlite3.connect(DB_PATH)
    econ = pd.read_csv(SQL_RESULTS / "channel_economics.csv")
    curves, r2 = fit_response_curves(con)
    value = econ.set_index("channel").gross_margin_12m_per_customer
    curves.round(4).to_csv(REPORTS / "response_curves.csv", index=False)
    plan = optimise_budget(curves, value)
    gain_customers = plan.recommended_signups.sum() - plan.current_signups.sum()
    gain_gm = plan.gm12_recommended.sum() - plan.gm12_current.sum()
    plan = plan.drop(columns=["gm12_current", "gm12_recommended"])
    plan.to_csv(REPORTS / "budget_reallocation.csv", index=False)
    pd.DataFrame([{"response_curve_r2": round(r2, 3), "extra_signups_per_month": round(gain_customers),
                   "extra_12m_gross_margin_per_month": round(gain_gm, -2),
                   "extra_12m_gross_margin_per_year": round(12 * gain_gm, -3)}]).to_csv(
        REPORTS / "budget_reallocation_summary.csv", index=False)
    chart_channels(econ, plan)

    cohorts = pd.read_csv(SQL_RESULTS / "cohort_retention.csv")
    bridge = pd.read_csv(SQL_RESULTS / "revenue_bridge.csv")
    chart_retention(cohorts, bridge)
    m3 = cohorts[cohorts.months_since_signup == 3].assign(
        half=lambda x: np.where(x.cohort < "2025-01", "2024 cohorts", "2025 cohorts"))
    retention_summary = m3.groupby("half").apply(
        lambda g: np.average(g.retention_pct, weights=g.cohort_size), include_groups=False).round(1)
    retention_summary.rename("month_3_retention_pct").to_csv(REPORTS / "retention_summary.csv")

    seg = segments(con)
    seg.to_csv(REPORTS / "customer_segments.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"Response curves R^2 = {r2:.2f}")
    print(plan.to_string(index=False))
    print(f"Reallocation (same budget): {gain_customers:+.0f} signups/month, ${12 * gain_gm:,.0f} more 12-month gross margin per year")
    print("\nMonth-3 retention:", retention_summary.to_dict())
    print(seg.drop(columns="action").to_string(index=False))
