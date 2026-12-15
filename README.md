# Subscription Growth & Retention Analytics

![CI](https://github.com/siddhipatel000/subscription-analytics/actions/workflows/ci.yml/badge.svg)

An end-to-end **marketing and customer analytics** project for a fictional meal-kit subscription company. It covers marketing ROI with a budget optimiser, cohort retention, a leakage-safe churn model with a retention business case, and a properly run **A/B test**.

> All data is **synthetic**, produced by `src/generate_data.py`: 38,603 customers, 229,523 customer-months, $4.5M of marketing spend, Jan 2024 – Dec 2025. The generator builds in realistic mechanics so the analysis has real patterns to find:
> - diminishing returns on ad spend
> - channels that bring customers of different quality
> - deep discounts that attract short-lived customers
> - engagement that fades before a customer cancels
> - a regional delivery problem
> - an onboarding experiment

## Business questions and answers

| Question | Answer |
|---|---|
| **Which marketing channels are worth the money?** | **Referral** customers return **12.8×** their acquisition cost in 12-month gross margin, Organic 6.1×, Paid Search 3.4×. **Influencer** returns only **1.5×** and Paid Social 1.9×: those customers cost the most and cancel the fastest. |
| **How should we split the ad budget?** | Diminishing-returns curves were fitted for each paid channel (R² 0.97). Then each $1K of the **same total budget** goes to the channel where it earns the most. Recommendation: **Paid Search +50%**, Influencer −50%, Affiliate −27%, Paid Social −9%. Result: about **+$157K a year** of 12-month gross margin, even with slightly *fewer* signups, because the plan optimises customer value, not volume. |
| **How well do we keep customers?** | The first two months decide everything: **28% cancel in month 1** and only **58% remain at month 3**. **50%-off first boxes** raise 2-month churn by 8–15 points in every channel compared with no discount. The top 10% of customers bring in 36% of all revenue. |
| **Who will cancel next, and what should we do?** | A churn model (AUC **0.74**, top-10% lift **2.8×**) predicts cancellations 2 months ahead. **Falling app use** is the strongest warning sign: churn is 21% for the least active quarter vs 4% for the most active. A $15 credit to the riskiest **30%** is worth about **$38K net every 2 months**. The January 2026 worklist names 4,390 customers, each with a reason and an action. |
| **Is anything operational hurting retention?** | Yes. Since May 2025 a **Southeast fulfilment problem** has quadrupled late deliveries (3 → 14 per 100 boxes). The model estimates about **50 extra cancellations every 2 months** in that region. The model also *under*-predicts Southeast churn (13.4% predicted vs 16.6% actual), which signals it should be retrained on recent data. |
| **Did the new onboarding work?** | **Ship it.** Activation rose **+4.7 points** (80.0% → 84.7%, p = 0.0008, 95% CI +1.9 to +7.4). No guardrail got worse, and the 50/50 split passed the sample-ratio check. 60-day retention rose 3.7 points (p = 0.04), but that is below the 5.0-point effect the test was sized to detect, so it's flagged as *promising, confirm later*. Rolled out to everyone, the new onboarding is worth about **$238K a year**. |
| **Who are our customers?** | Six explainable segments, each with an action. **Loyal regulars** (7,665 customers) make 56% of subscriber revenue; protect them and use them for referrals. **Skipping/fading** (1,331) need a pause option before they cancel. **Recently cancelled** (4,135) are the win-back audience. |

![Channel economics](output/charts/channel_economics.png)
![Retention](output/charts/retention.png)
![Churn model](output/charts/churn_model.png)
![A/B test](output/charts/ab_test.png)

**Interactive dashboard:** [open the live dashboard](https://siddhipatel000.github.io/subscription-analytics/output/dashboard.html), or download [`output/dashboard.html`](output/dashboard.html) and open it in a browser. It has 11 interactive charts with hover details, plus the budget plan, worklist and test results.

## Methods

**Marketing mix / budget optimiser (`analysis.py`)**
- Fits `log(signups) = a_channel + b_channel × log(spend) + month-of-year effect` on 24 months of spend variation.
- The elasticity `b` (0.46–0.84, reported with 95% CIs) measures diminishing returns.
- A greedy optimiser then hands out the current budget in $1K steps to the channel with the highest marginal 12-month gross margin. Each channel stays within 50–150% of today's spend, so the advice stays close to what the data has seen.

**Churn model (`churn_model.py`)**
- **Leakage-safe snapshot design.** Each row is a customer at a month-end. Features use only data up to that date, and the label is "cancels in the next 2 months".
- Training uses 14 monthly snapshots (Jun 2024 – Jul 2025). Testing uses Sep 2025, whose labels come entirely after the training period.
- A unit test proves that features computed from all data equal features computed from data cut off at the snapshot.
- Logistic regression is compared with gradient boosting on AUC, average precision, Brier score and top-decile capture.
- Drivers come from **permutation importance**, each with a plain-English pattern.
- Calibration and AUC are checked by region, age band and plan.
- **Business case:** expected margin saved (20% save rate × 12 months of the customer's margin) minus a $15 credit for each person contacted. It is calculated for every contact level. The recommendation is the smallest group that captures 90% of the best value.
- **What-if:** the same customers are re-scored with no late deliveries, which estimates the cancellations caused by the Southeast problem.

**A/B test (`ab_test.py`)**
- Sample-ratio-mismatch chi-square check.
- Two-proportion z-test with a 95% CI for the primary and secondary metrics.
- Welch t-tests on guardrails (support tickets, first-month revenue).
- Minimum detectable effect at 80% power, and the sample size needed.
- Bayesian probability that the new onboarding is better.
- Device breakdown with **Holm correction** for multiple testing.
- Annualised business impact.

**SQL (`sql/kpi_queries.sql`)**: monthly KPIs, channel economics, cohort retention, revenue bridge (`LAG`), discount vs early churn (`EXISTS`), late deliveries by region and quarter, and revenue concentration by decile (`NTILE`, running `SUM() OVER`).

## Pipeline

```
generate_data.py  ->  data/raw/*.csv            synthetic customers, monthly activity, marketing spend
build_db.py       ->  data/subscriptions.db     SQLite star schema + 7 KPI queries -> output/sql_results/
analysis.py       ->  channels, retention        response curves, budget optimiser, cohorts, segments
churn_model.py    ->  churn model                comparison, drivers, business case, late-delivery what-if, worklist
ab_test.py        ->  onboarding experiment      SRM, z-tests, guardrails, power, Bayesian, impact
dashboard.py      ->  output/dashboard.html      interactive dashboard
```

## Run it yourself

```bash
pip install -r requirements.txt
python src/run_all.py          # about 10 seconds
```

## Tests and CI

`tests/` holds 14 automated checks:
- **Data quality:** unique keys, continuous subscription months, no activity after cancelling, churn dates consistent between tables.
- **Logic:** SQL and pandas CAC agree, the optimiser keeps the total budget and its bounds, **no data leakage in churn features**, the model beats random and is calibrated by group, the z-test matches SciPy, and the A/B test passes its sample-ratio check.

GitHub Actions (`.github/workflows/ci.yml`) runs the full pipeline and the tests on every push.

```bash
pip install pytest
pytest -v
```

## Project structure

```
data/raw/            generated CSVs (the SQLite database is rebuilt by the pipeline)
sql/                 schema.sql, kpi_queries.sql
src/                 pipeline scripts; config.py holds every business assumption
output/charts/       PNG charts used in this README
output/reports/      CSV outputs (budget plan, churn worklist, A/B results, segments ...)
output/sql_results/  results of the SQL KPI queries
tests/               pytest data-quality and logic tests
.github/workflows/   CI: runs pipeline + tests on every push
```

## Tools

| Tool | Used for |
|---|---|
| **SQL (SQLite)** | Star schema, KPI queries with window functions (`LAG`, `NTILE`, running totals) |
| **pandas / NumPy** | Data generation, feature engineering, snapshots |
| **scikit-learn** | Logistic regression, gradient boosting, permutation importance |
| **SciPy** | Statistical tests (z-test, Welch t-test, chi-square), power analysis |
| **Matplotlib / Plotly** | Static charts and the interactive dashboard |
| **pytest + GitHub Actions** | Automated data-quality and leakage tests on every push |

## Assumptions to tune (`src/config.py`)

Gross margin 32% of box revenue · referral credit $40 · retention credit $15 with a 20% save rate · churn horizon 2 months · A/B significance level 5%.
