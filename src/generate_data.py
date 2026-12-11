"""Generate 2 years of synthetic data for a fictional meal-kit subscription company.

Every number is simulated, but the mechanics behave like a real subscription business:
  * Paid channels have diminishing returns: doubling spend gives fewer than double the signups.
  * Channels bring customers of different quality (coupon hunters churn fast, referrals stay).
  * Deep first-box discounts boost signups but raise early churn.
  * Each customer has a hidden engagement level that drifts month to month. Low engagement shows up
    as fewer app sessions and more skipped weeks before the customer cancels.
  * From May 2025 a fulfilment problem in the Southeast causes late deliveries. Frustration from late
    boxes and support tickets builds up and fades over a few months, raising the chance of cancelling.
  * Sep 1 - Oct 15 2025: new signups are split 50/50 between the old and a new guided onboarding.
"""
import numpy as np
import pandas as pd

from config import AB_END, AB_START, CHANNELS, GROSS_MARGIN, PLANS, RAW, REFERRAL_CREDIT, SEED

rng = np.random.default_rng(SEED)
MONTHS = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
SEASON = {1: 1.30, 2: 1.10, 3: 1.00, 4: 0.95, 5: 0.90, 6: 0.85, 7: 0.85, 8: 0.88, 9: 1.05, 10: 1.00, 11: 0.95, 12: 0.80}
REGIONS = ["Northeast", "Southeast", "Midwest", "Southwest", "West"]
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55+"]
DEVICES = ["iOS", "Android", "Web"]
PLAN_NAMES = list(PLANS)

# paid channels: monthly base spend, CAC at base spend, spend elasticity (diminishing returns)
PAID = {"Paid Search": (45_000, 105, 0.60), "Paid Social": (55_000, 135, 0.80),
        "Affiliate": (20_000, 85, 0.45), "Influencer": (25_000, 160, 0.70)}
CH_CHURN = {"Paid Search": 0.0, "Paid Social": 0.35, "Affiliate": 0.30, "Influencer": 0.45,
            "Organic Search": -0.25, "Referral": -0.50}
CH_ENGAGE = {"Paid Search": 0.0, "Paid Social": -0.2, "Affiliate": -0.1, "Influencer": -0.3,
             "Organic Search": 0.2, "Referral": 0.3}
DISCOUNTS = {  # first-box discount options and their probabilities per channel
    "Paid Search": ([0, .3], [.5, .5]), "Paid Social": ([0, .3, .5], [.1, .7, .2]),
    "Affiliate": ([.3, .5], [.2, .8]), "Influencer": ([0, .3, .5], [.1, .7, .2]),
    "Organic Search": ([0, .3], [.7, .3]), "Referral": ([0], [1])}
PLAN_CHURN = np.array([0.0, -0.40, -0.90])
AGE_CHURN = np.array([0.20, 0.0, -0.10, -0.15, -0.10])
DEVICE_CHURN = np.array([0.0, 0.0, 0.10])
INTERCEPT = -2.85
sigmoid = lambda x: 1 / (1 + np.exp(-x))


def tenure_effect(t):
    return np.select([t == 1, t == 2, t <= 6], [0.6, 0.3, 0.0], -0.3)


def main():
    cust = {k: [] for k in ["signup_date", "channel", "region", "age_band", "device", "plan",
                            "first_box_discount_pct", "experiment_variant", "activated"]}
    e0, e, signup_m, churn_m = [], np.array([]), [], []
    frustration = np.array([])     # bad experiences build up and fade over a few months
    spend_rows, month_rows = [], []
    ab_start, ab_end = pd.Timestamp(AB_START), pd.Timestamp(AB_END)

    for mi, month in enumerate(MONTHS):
        season, growth = SEASON[month.month], 1 + 0.012 * mi
        n_active = int(np.sum(np.array(churn_m) < 0)) if churn_m else 0
        new = {}
        for ch, (base, cac, b) in PAID.items():
            spend = base * growth * rng.uniform(0.5, 1.5)        # marketing runs regular spend tests
            k = (base / cac) / (base / 1000) ** b
            new[ch] = rng.poisson(k * (spend / 1000) ** b * season * rng.lognormal(0, 0.06))
            spend_rows.append((month, ch, round(spend, 2)))
        new["Organic Search"] = rng.poisson(190 * (1 + 0.025 * mi) * season)
        spend_rows.append((month, "Organic Search", round(18_000 * rng.uniform(0.9, 1.1), 2)))
        new["Referral"] = rng.poisson(0.011 * n_active + 20)
        spend_rows.append((month, "Referral", new["Referral"] * REFERRAL_CREDIT))

        # --- new customers
        days = month.days_in_month
        first_idx = len(signup_m)
        for ch in CHANNELS:
            n = new[ch]
            if n == 0:
                continue
            dates = month + pd.to_timedelta(rng.integers(0, days, n), unit="D")
            variant = np.where((dates >= ab_start) & (dates <= ab_end),
                               np.where(rng.random(n) < 0.5, "control", "treatment"), None)
            disc_opts, disc_p = DISCOUNTS[ch]
            disc = rng.choice(disc_opts, n, p=disc_p)
            act_p = 0.80 + 0.06 * (disc >= 0.5) + 0.04 * (variant == "treatment")
            cust["signup_date"] += list(dates)
            cust["channel"] += [ch] * n
            cust["region"] += list(rng.choice(REGIONS, n, p=[.22, .22, .2, .16, .2]))
            cust["age_band"] += list(rng.choice(AGE_BANDS, n, p=[.14, .34, .26, .16, .10]))
            cust["device"] += list(rng.choice(DEVICES, n, p=[.48, .32, .20]))
            cust["plan"] += list(rng.choice(PLAN_NAMES, n, p=[.70, .20, .10]))
            cust["first_box_discount_pct"] += list(disc * 100)
            cust["experiment_variant"] += list(variant)
            cust["activated"] += list(rng.random(n) < act_p)
            base_e = rng.normal(CH_ENGAGE[ch], 1.0, n) + 0.12 * (variant == "treatment")
            e0 += list(base_e)
            signup_m += [mi] * n
            churn_m += [-1] * n
        e = np.concatenate([e, np.array(e0[len(e):])])
        frustration = np.concatenate([frustration, np.zeros(len(e) - len(frustration))])

        # --- simulate every active customer for this month
        churn_arr = np.array(churn_m)
        idx = np.where(churn_arr < 0)[0]
        is_new = idx >= first_idx
        E0 = np.array(e0)
        e[idx] = np.where(is_new, e[idx], 0.8 * e[idx] + 0.2 * E0[idx] + rng.normal(0, 0.45, len(idx)))
        ee = e[idx]
        tenure = mi - np.array(signup_m)[idx] + 1
        plan_i = np.array([PLAN_NAMES.index(p) for p in np.array(cust["plan"], dtype=object)[idx]])
        ch = np.array(cust["channel"], dtype=object)[idx]
        region = np.array(cust["region"], dtype=object)[idx]
        device_i = np.array([DEVICES.index(d) for d in np.array(cust["device"], dtype=object)[idx]])
        age_i = np.array([AGE_BANDS.index(a) for a in np.array(cust["age_band"], dtype=object)[idx]])
        disc = np.array(cust["first_box_discount_pct"])[idx] / 100
        activated = np.array(cust["activated"])[idx]
        sdates = pd.DatetimeIndex(np.array(cust["signup_date"], dtype="datetime64[ns]")[idx])

        weeks = np.where(is_new, np.clip(np.ceil((days - sdates.day.values + 1) / 7), 1, 4), 4).astype(int)
        skipped = rng.binomial(weeks, sigmoid(-1.9 - 0.7 * ee))
        boxes = np.where(is_new & ~activated, 0, weeks - skipped)
        skipped = np.where(is_new & ~activated, weeks, skipped)
        price = np.array(list(PLANS.values()))[plan_i]
        revenue = boxes * price - np.where(is_new & (boxes > 0), disc * price, 0)
        sessions = rng.poisson(np.exp(1.7 + 0.7 * ee) * np.where(device_i == 2, 0.6, 1.0))
        late_rate = np.where((region == "Southeast") & (month >= pd.Timestamp("2025-05-01")), 0.14, 0.03)
        late = rng.poisson(late_rate * boxes)
        tickets = rng.poisson(0.08 + 0.6 * late)
        frustration[idx] = 0.6 * frustration[idx] + late + 0.5 * tickets

        logit = (INTERCEPT + np.vectorize(CH_CHURN.get)(ch) + PLAN_CHURN[plan_i] + AGE_CHURN[age_i]
                 + DEVICE_CHURN[device_i] - 0.75 * ee + 0.18 * skipped + 0.45 * frustration[idx]
                 + tenure_effect(tenure) + np.where(tenure <= 2, 1.3 * disc, 0)
                 + np.where((tenure == 1) & ~activated, 2.5, 0))
        churned = rng.random(len(idx)) < sigmoid(logit)
        for j in idx[churned]:
            churn_m[j] = mi
        month_rows.append(pd.DataFrame({
            "customer_id": idx + 1, "month": month, "tenure_month": tenure, "boxes": boxes,
            "skipped_weeks": skipped, "revenue": revenue.round(2),
            "gross_margin": (revenue - boxes * price * (1 - GROSS_MARGIN)).round(2),
            "app_sessions": sessions, "support_tickets": tickets, "late_deliveries": late,
            "churned": churned.astype(int)}))

    customers = pd.DataFrame(cust)
    customers.insert(0, "customer_id", np.arange(1, len(customers) + 1))
    cm = np.array(churn_m)
    customers["churn_date"] = [MONTHS[m] + pd.offsets.MonthEnd(0) if m >= 0 else pd.NaT for m in cm]
    customers["activated"] = customers.activated.astype(int)
    customers["signup_date"] = pd.to_datetime(customers.signup_date).dt.date
    customers["churn_date"] = pd.to_datetime(customers.churn_date).dt.date

    months = pd.concat(month_rows, ignore_index=True)
    months["month"] = months.month.dt.date
    spend = pd.DataFrame(spend_rows, columns=["month", "channel", "spend"])
    spend["month"] = spend.month.dt.date

    customers.to_csv(RAW / "customers.csv", index=False)
    months.to_csv(RAW / "customer_months.csv", index=False)
    spend.to_csv(RAW / "marketing_spend.csv", index=False)

    churn_rate = months.churned.mean()
    print(f"customers: {len(customers):,}  customer-months: {len(months):,}  "
          f"avg monthly churn: {churn_rate:.1%}  active at end: {customers.churn_date.isna().sum():,}")
    print(f"revenue 2025: ${months[pd.to_datetime(months.month).dt.year == 2025].revenue.sum():,.0f}  "
          f"marketing spend total: ${spend.spend.sum():,.0f}")


if __name__ == "__main__":
    main()
