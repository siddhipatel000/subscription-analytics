"""Load the raw CSVs into a SQLite database and run the named KPI queries in sql/kpi_queries.sql."""
import re
import sqlite3

import pandas as pd

from config import DB_PATH, RAW, SQL_DIR, SQL_RESULTS

TABLES = ["customers", "customer_months", "marketing_spend"]


def build():
    con = sqlite3.connect(DB_PATH)
    con.executescript((SQL_DIR / "schema.sql").read_text())
    for table in TABLES:
        pd.read_csv(RAW / f"{table}.csv").to_sql(table, con, if_exists="append", index=False)
    con.commit()
    return con


def run_queries(con):
    text = (SQL_DIR / "kpi_queries.sql").read_text()
    results = {}
    for name, body in re.findall(r"-- name: (\w+)\n(.*?)(?=-- name:|\Z)", text, flags=re.S):
        df = pd.read_sql(body.strip().rstrip(";"), con)
        df.to_csv(SQL_RESULTS / f"{name}.csv", index=False)
        results[name] = df
        print(f"{name}: {len(df)} rows")
    return results


if __name__ == "__main__":
    con = build()
    for t in TABLES:
        print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
    res = run_queries(con)
    pd.set_option("display.width", 200)
    print("\n", res["channel_economics"].to_string(index=False))
    print("\n", res["revenue_concentration"].head(3).to_string(index=False))
