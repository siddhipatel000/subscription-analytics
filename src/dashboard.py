"""Build a single self-contained interactive HTML dashboard (Plotly) from the reports."""
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import OUT, REPORTS, SQL_RESULTS

BLUE, GREEN, RED, GREY, ORANGE = "#2563eb", "#16a34a", "#dc2626", "#9ca3af", "#f59e0b"
PALETTE = {"Paid Search": BLUE, "Paid Social": "#7c3aed", "Affiliate": ORANGE, "Influencer": RED}
LAYOUT = dict(template="plotly_white", margin=dict(l=50, r=20, t=50, b=40), height=420,
              font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=12))


def r(name):
    return pd.read_csv(REPORTS / name)


def s(name):
    return pd.read_csv(SQL_RESULTS / name)


def money(x):
    return f"${x / 1e6:,.1f}M" if abs(x) >= 1e6 else f"${x / 1e3:,.0f}K" if abs(x) >= 1e3 else f"${x:,.0f}"


def table(df, money_cols=(), pct_cols=(), max_rows=None):
    df = df.head(max_rows) if max_rows else df
    head = "".join(f"<th>{html.escape(str(c)).replace('_', ' ')}</th>" for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c, v in row.items():
            if c in money_cols and pd.notna(v):
                txt, cls = money(v), " class='neg'" if v < 0 else ""
            elif c in pct_cols and pd.notna(v):
                txt, cls = f"{v:.1f}%", ""
            elif isinstance(v, float):
                txt, cls = ("" if np.isnan(v) else f"{v:,.3g}" if abs(v) < 10 else f"{v:,.0f}"), ""
            else:
                txt, cls = html.escape(str(v)), ""
            cells.append(f"<td{cls}>{txt}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='tbl'><table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def fig_html(fig, first=False):
    fig.update_layout(**LAYOUT)
    return fig.to_html(full_html=False, include_plotlyjs=True if first else False,
                       config={"displaylogo": False, "responsive": True})


def build():
    kpi = s("monthly_kpis.csv")
    k25 = kpi[kpi.month >= "2025-01-01"]
    econ = s("channel_economics.csv")
    plan, plan_sum, curves = r("budget_reallocation.csv"), r("budget_reallocation_summary.csv").iloc[0], r("response_curves.csv")
    ab, ab_sum = r("ab_test_results.csv"), r("ab_test_summary.csv").iloc[0]
    case = r("retention_offer_business_case.csv")
    rec = case[case.recommended].iloc[0]
    late = r("late_delivery_impact.csv")
    kpis = [("Revenue 2025", money(k25.revenue.sum())),
            ("Subscribers (Dec 2025)", f"{kpi.active_customers.iloc[-1] - kpi.churned_customers.iloc[-1]:,}"),
            ("Avg monthly churn 2025", f"{100 * k25.churned_customers.sum() / k25.active_customers.sum():.1f}%"),
            ("Blended CAC 2025", f"${k25.marketing_spend.sum() / k25.new_customers.sum():,.0f}"),
            ("Budget reallocation", f"+{money(plan_sum.extra_12m_gross_margin_per_year)}/yr"),
            ("New onboarding", f"+{ab.lift_pts.iloc[0]:.1f} pts activation")]
    kpi_html = "".join(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for l, v in kpis)

    # ---- 1. channels
    e = econ.sort_values("ltv12_to_cac")
    f1 = go.Figure([go.Bar(y=e.channel, x=e.cac, orientation="h", name="Cost to acquire (CAC)", marker_color=RED),
                    go.Bar(y=e.channel, x=e.gross_margin_12m_per_customer, orientation="h", name="12-month gross margin",
                           marker_color=BLUE, text=[f"{v:.1f}x" for v in e.ltv12_to_cac], textposition="outside")])
    f1.update_layout(title="What a customer costs vs what they earn us in 12 months (label = return on CAC)",
                     barmode="group", xaxis_title="$ per customer")
    f2 = go.Figure()
    for c in curves.itertuples():
        xs = np.linspace(0.3 * c.current_monthly_spend, 1.7 * c.current_monthly_spend, 60)
        ys = np.exp(c.intercept + c.avg_season + c.elasticity * np.log(xs))
        f2.add_scatter(x=xs, y=ys, mode="lines", name=c.channel, line=dict(color=PALETTE[c.channel]))
        p = plan.set_index("channel").loc[c.channel]
        f2.add_scatter(x=[p.current_spend], y=[p.current_signups], mode="markers", showlegend=False,
                       marker=dict(color=PALETTE[c.channel], size=10, symbol="circle"),
                       hovertemplate=f"{c.channel} today<br>$%{{x:,.0f}} → %{{y:.0f}} signups<extra></extra>")
        f2.add_scatter(x=[p.recommended_spend], y=[p.recommended_signups], mode="markers", showlegend=False,
                       marker=dict(color=PALETTE[c.channel], size=12, symbol="star"),
                       hovertemplate=f"{c.channel} recommended<br>$%{{x:,.0f}} → %{{y:.0f}} signups<extra></extra>")
    f2.update_layout(title="Diminishing returns: monthly signups vs spend (● today, ★ recommended)",
                     xaxis_title="Monthly spend ($)", yaxis_title="Signups per month")
    plan_tbl = table(plan[["channel", "elasticity", "elasticity_95ci", "current_spend", "recommended_spend", "change_pct",
                           "marginal_cac_today", "value_per_customer_12m"]],
                     money_cols=("current_spend", "recommended_spend", "marginal_cac_today", "value_per_customer_12m"))

    # ---- 2. retention
    coh = s("cohort_retention.csv")
    pv = coh[coh.months_since_signup <= 12].pivot(index="cohort", columns="months_since_signup", values="retention_pct")
    f3 = go.Figure(go.Heatmap(z=pv.values, x=[str(c) for c in pv.columns], y=pv.index, colorscale="Blues", zmin=0, zmax=100,
                              text=np.where(np.isnan(pv.values), "", np.round(pv.values).astype("float").astype(str)),
                              hovertemplate="Cohort %{y}<br>Month %{x}: %{z:.1f}% still subscribed<extra></extra>"))
    f3.update_layout(title="Cohort retention: % of each signup month still subscribed", xaxis_title="Months since signup",
                     height=560, yaxis=dict(autorange="reversed"))
    br = s("revenue_bridge.csv").dropna()
    f4 = go.Figure([go.Bar(x=br.month, y=br.new_customer_revenue, name="From new customers", marker_color=BLUE),
                    go.Bar(x=br.month, y=-br.revenue_lost_to_churn, name="Lost to cancellations", marker_color=RED),
                    go.Scatter(x=br.month, y=br.change_vs_last_month, name="Net change (incl. existing customers)", mode="lines+markers",
                               line=dict(color="black"))])
    f4.update_layout(title="Monthly revenue bridge", barmode="relative", yaxis_title="$")
    disc = s("early_churn_by_discount.csv")
    disc["discount"] = disc.first_box_discount_pct.astype(int).astype(str) + "% off"
    f5 = go.Figure([go.Bar(x=g.channel, y=g.churned_within_2_months_pct, name=k,
                           marker_color={"0% off": GREEN, "30% off": ORANGE, "50% off": RED}[k])
                    for k, g in disc.groupby("discount")])
    f5.update_layout(title="Deep first-box discounts attract customers who leave fast", barmode="group",
                     yaxis_title="% cancelled within 2 months")

    # ---- 3. churn
    drv = r("churn_drivers.csv").iloc[::-1]
    f6 = go.Figure(go.Bar(y=drv.driver, x=drv.importance_auc_drop, orientation="h", marker_color=BLUE,
                          customdata=drv.what_we_see, hovertemplate="%{y}<br>%{customdata}<extra></extra>"))
    f6.update_layout(title="What predicts cancelling (hover for the pattern)", xaxis_title="Drop in AUC when shuffled")
    f7 = go.Figure(go.Scatter(x=case.contact_top_pct, y=case.net_value, mode="lines+markers", line=dict(color=GREEN),
                              customdata=case[["customers_contacted", "churners_reached"]],
                              hovertemplate="Contact top %{x}% (%{customdata[0]:,} people)<br>Reach %{customdata[1]:,} "
                                            "would-be churners<br>Net value $%{y:,.0f}<extra></extra>"))
    f7.add_annotation(x=rec.contact_top_pct, y=rec.net_value, text=f"recommended: top {rec.contact_top_pct}%", showarrow=True)
    f7.update_layout(title="Retention offer: net value by how many we contact (tested on Sep 2025)",
                     xaxis_title="% of subscribers contacted, highest risk first", yaxis_title="Net value per 2 months ($)")
    work = r("retention_worklist_jan_2026.csv")
    reasons = work.main_reason.value_counts()
    f8 = go.Figure(go.Bar(x=late.region, y=late.extra_cancellations_next_2m,
                          marker_color=[RED if x == late.extra_cancellations_next_2m.max() else GREY for x in late.extra_cancellations_next_2m],
                          customdata=late.gross_margin_at_risk,
                          hovertemplate="%{x}: %{y:.0f} extra cancellations<br>$%{customdata:,.0f} future margin at risk<extra></extra>"))
    f8.update_layout(title="Cancellations caused by late deliveries (next 2 months)", yaxis_title="Extra cancellations")
    comp_tbl = table(r("churn_model_comparison.csv"))
    work_tbl = table(work, money_cols=("monthly_gross_margin", "expected_value_of_offer"), max_rows=12)

    # ---- 4. A/B test
    f9 = go.Figure()
    for arm, color in [("control", GREY), ("treatment", BLUE)]:
        f9.add_bar(x=["Activation", "Retained 60 days"], y=100 * ab[arm], name=arm.capitalize(), marker_color=color,
                   text=[f"{100 * v:.1f}%" for v in ab[arm]], textposition="outside")
    f9.update_layout(title="Onboarding test: rate per group", yaxis=dict(range=[50, 100], title="%"), barmode="group")
    f10 = go.Figure(go.Scatter(x=ab.lift_pts, y=["Activation", "Retained 60 days"], mode="markers", marker=dict(size=12, color=BLUE),
                               error_x=dict(type="data", symmetric=False, array=ab.ci_high_pts - ab.lift_pts,
                                            arrayminus=ab.lift_pts - ab.ci_low_pts)))
    f10.add_vline(x=0, line_color="black")
    f10.update_layout(title="Lift with 95% confidence interval", xaxis_title="Percentage points")
    ab_tbl = table(ab[["metric", "lift_pts", "ci_low_pts", "ci_high_pts", "p_value", "prob_treatment_better",
                       "mde_pts_at_80pct_power"]])
    guard_tbl = table(r("ab_test_guardrails.csv"))
    dev_tbl = table(r("ab_test_by_device.csv"))

    # ---- 5. segments
    seg = r("customer_segments.csv")
    f11 = go.Figure(go.Bar(x=seg.segment, y=seg.customers, marker_color=[GREEN, BLUE, RED, "#7c3aed", ORANGE, GREY],
                           customdata=seg.share_of_active_revenue_pct,
                           hovertemplate="%{x}<br>%{y:,} customers<br>%{customdata:.1f}% of subscriber revenue<extra></extra>"))
    f11.update_layout(title="Customer segments (Dec 2025)", yaxis_title="Customers")
    seg_tbl = table(seg, money_cols=("avg_lifetime_revenue",), pct_cols=("share_of_active_revenue_pct",))

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Subscription Growth & Retention Dashboard</title>
<style>
body{{margin:0;font-family:Inter,-apple-system,"Segoe UI",sans-serif;background:#f5f6f8;color:#111827}}
header{{background:#111827;color:#fff;padding:28px 40px}} header h1{{margin:0;font-size:24px}}
header p{{margin:6px 0 0;color:#cbd5e1}}
nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid #e5e7eb;padding:10px 40px;z-index:10}}
nav a{{margin-right:18px;color:{BLUE};text-decoration:none;font-weight:600;font-size:14px}}
main{{max-width:1200px;margin:0 auto;padding:24px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:24px}}
.kpi{{background:#fff;border-radius:10px;padding:16px;box-shadow:0 1px 2px rgba(0,0,0,.06)}}
.kpi .v{{font-size:22px;font-weight:700}} .kpi .l{{color:#6b7280;font-size:13px;margin-top:4px}}
section{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:24px;box-shadow:0 1px 2px rgba(0,0,0,.06)}}
section h2{{margin:0 0 4px;font-size:20px}} .q{{color:#6b7280;margin:0 0 12px}} h3{{font-size:15px;margin:18px 0 8px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:20px}} @media(max-width:900px){{.grid2{{grid-template-columns:1fr}}}}
.tbl{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}}
th{{text-align:left;background:#f9fafb;color:#374151;padding:8px;border-bottom:1px solid #e5e7eb;text-transform:capitalize}}
td{{padding:7px 8px;border-bottom:1px solid #f1f5f9;vertical-align:top}} td.neg{{color:{RED};font-weight:600}}
.decision{{background:#ecfdf5;border-left:4px solid {GREEN};padding:12px 16px;border-radius:6px;font-weight:600}}
footer{{text-align:center;color:#9ca3af;font-size:12px;padding:20px}}
</style></head><body>
<header><h1>Subscription Growth & Retention Analytics</h1>
<p>Fictional meal-kit subscription · {kpi.new_customers.sum():,} customers · Jan 2024 – Dec 2025 · synthetic data</p></header>
<nav><a href="#channels">Marketing ROI</a><a href="#retention">Retention</a><a href="#churn">Churn prediction</a>
<a href="#abtest">A/B test</a><a href="#segments">Segments</a></nav>
<main>
<div class="kpis">{kpi_html}</div>

<section id="channels"><h2>1. Which marketing channels are worth the money?</h2>
<p class="q">Referral and organic customers cost the least and stay the longest. Each paid channel has diminishing returns,
fitted from 24 months of spend tests (R² {plan_sum.response_curve_r2:.2f}). Moving budget to where the next dollar earns the most
adds about {money(plan_sum.extra_12m_gross_margin_per_year)} a year of 12-month gross margin with the same total budget.</p>
{fig_html(f1, first=True)}{fig_html(f2)}<h3>Recommended monthly budget</h3>{plan_tbl}</section>

<section id="retention"><h2>2. How well do we keep customers?</h2>
<p class="q">The first two months decide everything: about 4 in 10 customers are gone by month 3. Hover any cell of the heatmap.</p>
{fig_html(f3)}<div class="grid2"><div>{fig_html(f4)}</div><div>{fig_html(f5)}</div></div></section>

<section id="churn"><h2>3. Who will cancel next, and what should we do?</h2>
<p class="q">The model predicts cancellations in the next 2 months using only data available at the time, and was tested on later
months than it was trained on. Falling app use is the strongest warning sign. Contacting the riskiest {rec.contact_top_pct}% with a
$15 credit is worth about {money(rec.net_value)} net every 2 months; contacting everyone would waste the gain.</p>
<div class="grid2"><div>{fig_html(f6)}</div><div>{fig_html(f7)}</div></div>
<div class="grid2"><div>{fig_html(f8)}</div><div><h3>Model comparison (Sep 2025 test)</h3>{comp_tbl}
<h3>January 2026 worklist: {len(work):,} customers by main reason</h3>
{table(reasons.rename_axis("reason").reset_index(name="customers"))}</div></div>
<h3>Highest-risk customers (first 12 of {len(work):,})</h3>{work_tbl}</section>

<section id="abtest"><h2>4. Did the new onboarding work?</h2>
<p class="q">{int(ab_sum.control_n):,} vs {int(ab_sum.treatment_n):,} new customers, randomly split (sample-ratio check p = {ab_sum.srm_p_value}).
If rolled out to everyone: about {int(ab_sum.extra_activated_customers_per_year):,} more active customers and
{money(ab_sum.extra_12m_gross_margin_per_year)} more gross margin a year.</p>
<p class="decision">{html.escape(ab_sum.decision)}</p>
<div class="grid2"><div>{fig_html(f9)}</div><div>{fig_html(f10)}</div></div>
<h3>Results</h3>{ab_tbl}<h3>Guardrails (must not get worse)</h3>{guard_tbl}
<h3>By device (exploratory, Holm-corrected for multiple tests)</h3>{dev_tbl}</section>

<section id="segments"><h2>5. Who are our customers?</h2>
<p class="q">Simple, explainable segments that a marketing team can act on.</p>
{fig_html(f11)}{seg_tbl}</section>
</main><footer>Synthetic data generated for demonstration · built with Python, SQL (SQLite), scikit-learn, SciPy and Plotly</footer>
</body></html>"""
    (OUT / "dashboard.html").write_text(page, encoding="utf-8")
    print(f"Wrote {OUT / 'dashboard.html'} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    build()
