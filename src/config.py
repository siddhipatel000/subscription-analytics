"""Shared paths and business assumptions for the subscription analytics project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "subscriptions.db"
SQL_DIR = ROOT / "sql"
OUT = ROOT / "output"
CHARTS = OUT / "charts"
REPORTS = OUT / "reports"
SQL_RESULTS = OUT / "sql_results"

HISTORY_START, HISTORY_END = "2024-01-01", "2025-12-31"
SEED = 7

PAID_CHANNELS = ["Paid Search", "Paid Social", "Affiliate", "Influencer"]
CHANNELS = PAID_CHANNELS + ["Organic Search", "Referral"]
PLANS = {"Monthly": 55.0, "Quarterly": 52.0, "Annual": 48.0}   # price per box; up to 4 boxes a month
GROSS_MARGIN = 0.32            # share of box revenue left after food, packaging and shipping
REFERRAL_CREDIT = 40.0         # credit given per referred customer (counted as referral "spend")

# Churn model: predict who cancels in the next 2 months, using only data up to the snapshot.
TRAIN_SNAPSHOTS = ("2024-06-30", "2025-07-31")   # one snapshot per month-end; last labels end 2025-09-30
TEST_SNAPSHOT = "2025-09-30"
SCORE_SNAPSHOT = "2025-12-31"
HORIZON_MONTHS = 2

# Retention offer business case
OFFER_COST = 15.0              # one-off credit on the next box for a contacted customer
OFFER_SAVE_RATE = 0.20         # share of would-be churners the offer keeps (industry rule of thumb)

# Onboarding A/B test
AB_START, AB_END = "2025-09-01", "2025-10-15"
AB_ALPHA = 0.05

for p in (RAW, CHARTS, REPORTS, SQL_RESULTS):
    p.mkdir(parents=True, exist_ok=True)
