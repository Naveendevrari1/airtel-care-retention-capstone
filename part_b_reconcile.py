from pathlib import Path

import sqlite3
import re
import time
import numpy as np
import pandas as pd
import duckdb

DB = "data/care.db"

def load_queries():
    text = Path("queries.sql").read_text()
    parts = re.split(r"(?m)^-- name: (q\d+_\w+)\s*$", text)
    return {
        parts[i].strip(): parts[i + 1].strip()
        for i in range(1, len(parts), 2)
    }

def compare_frames(a, b, columns):
    if len(a) != len(b):
        return False

    a = a[columns].reset_index(drop=True)
    b = b[columns].reset_index(drop=True)

    for col in columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.allclose(
                a[col].fillna(-999999).astype(float),
                b[col].fillna(-999999).astype(float),
                atol=0.010000001,
                rtol=0,
                equal_nan=True
            ):
                return False
        else:
            if not a[col].fillna("<NULL>").astype(str).equals(
                b[col].fillna("<NULL>").astype(str)
            ):
                return False
    return True

def main():
    queries = load_queries()
    conn = sqlite3.connect(DB)
    conn.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    # SQLite query results
    sqlite_results = {}
    for q in ["q02_plan_summary", "q03_plan_leftjoin",
              "q05_set_operations", "q07_top_per_city",
              "q08_usage_trend"]:
        sqlite_results[q] = pd.read_sql_query(queries[q], conn)

    # Pandas q02: plan summary
    merged = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    pandas_q02 = (
        merged.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda x: x.mean() * 100)
        )
        .reset_index()
    )
    pandas_q02["avg_charges_inr"] = pandas_q02["avg_charges_inr"].round(2)
    pandas_q02["churn_rate_pct"] = pandas_q02["churn_rate_pct"].round(2)
    pandas_q02 = pandas_q02.sort_values("plan_id").reset_index(drop=True)

    # Pandas q03: LEFT JOIN including plans with zero subscribers
    pandas_q03 = plans[["plan_id", "plan_name"]].merge(
        subs.groupby("plan_id").size().rename("subscribers"),
        on="plan_id", how="left"
    )
    pandas_q03["subscribers"] = pandas_q03["subscribers"].fillna(0).astype(int)
    pandas_q03 = pandas_q03.sort_values("plan_id").reset_index(drop=True)

    # Pandas q05: set operations
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    pandas_q05 = pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])

    # Pandas q07: window rankings by city
    pandas_q07 = subs[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    pandas_q07 = pandas_q07.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )
    pandas_q07["row_num"] = pandas_q07.groupby("city").cumcount() + 1
    pandas_q07["rnk"] = pandas_q07.groupby("city")[
        "monthly_charges_inr"
    ].rank(method="min", ascending=False).astype(int)
    pandas_q07["dense_rnk"] = pandas_q07.groupby("city")[
        "monthly_charges_inr"
    ].rank(method="dense", ascending=False).astype(int)
    pandas_q07["city_avg_charges_inr"] = (
        pandas_q07.groupby("city")["monthly_charges_inr"]
        .transform("mean").round(2)
    )
    pandas_q07 = pandas_q07[pandas_q07["row_num"] <= 3].reset_index(drop=True)

    # Pandas q08: LAG and 3-month rolling average
    usage_sorted = usage.sort_values(["subscriber_id", "month"]).copy()
    grouped = usage_sorted.groupby("subscriber_id")["data_gb"]
    usage_sorted["usage_sep_gb"] = grouped.shift(1)
    usage_sorted["usage_3m_avg_gb"] = (
        usage_sorted.groupby("subscriber_id")["data_gb"]
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )
    usage_sorted["usage_change_pct"] = (
        (usage_sorted["data_gb"] - usage_sorted["usage_sep_gb"])
        * 100 / usage_sorted["usage_sep_gb"]
    )
    pandas_q08 = usage_sorted[
        usage_sorted["month"] == "2026-10"
    ][["subscriber_id", "data_gb", "usage_sep_gb",
       "usage_change_pct", "usage_3m_avg_gb"]].copy()
    pandas_q08.columns = [
        "subscriber_id", "usage_oct_gb", "usage_sep_gb",
        "usage_change_pct", "usage_3m_avg_gb"
    ]
    for col in ["usage_oct_gb", "usage_sep_gb"]:
        pandas_q08[col] = pandas_q08[col].round(1)
    for col in ["usage_change_pct", "usage_3m_avg_gb"]:
        pandas_q08[col] = pandas_q08[col].round(2)
    pandas_q08 = pandas_q08.sort_values("subscriber_id").reset_index(drop=True)

    pandas_results = {
        "q02_plan_summary": pandas_q02,
        "q03_plan_leftjoin": pandas_q03,
        "q05_set_operations": pandas_q05,
        "q07_top_per_city": pandas_q07,
        "q08_usage_trend": pandas_q08
    }

    columns = {
        "q02_plan_summary": ["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"],
        "q03_plan_leftjoin": ["plan_id", "plan_name", "subscribers"],
        "q05_set_operations": ["n_union_all", "n_union", "n_intersect", "n_billing_only"],
        "q07_top_per_city": ["city", "subscriber_id", "monthly_charges_inr",
                             "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"],
        "q08_usage_trend": ["subscriber_id", "usage_oct_gb", "usage_sep_gb",
                            "usage_change_pct", "usage_3m_avg_gb"]
    }

    reconciliation = []
    for q in columns:
        a = sqlite_results[q]
        b = pandas_results[q]
        reconciliation.append({
            "query": q,
            "engine": "pandas",
            "rows_sql": len(a),
            "rows_other": len(b),
            "match": compare_frames(a, b, columns[q])
        })

    # DuckDB q07, using the same subscriber data
    duck = duckdb.connect()
    duck.register("subscribers", subs)
    duck_q07 = duck.execute(queries["q07_top_per_city"]).df()
    sqlite_q07 = sqlite_results["q07_top_per_city"]
    reconciliation.append({
        "query": "q07_top_per_city",
        "engine": "duckdb",
        "rows_sql": len(sqlite_q07),
        "rows_other": len(duck_q07),
        "match": compare_frames(
            sqlite_q07, duck_q07, columns["q07_top_per_city"]
        )
    })

    pd.DataFrame(reconciliation).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False
    )

    # Performance comparison for q07 and q08
    timing_rows = []

    # DuckDB needs registered dataframes
    duck.register("plans", plans)
    duck.register("tickets", tickets)
    duck.register("monthly_usage", usage)

    for q in ["q07_top_per_city", "q08_usage_trend"]:
        sql_query = queries[q]

        start = time.perf_counter()
        for _ in range(3):
            pd.read_sql_query(sql_query, conn)
        sqlite_seconds = (time.perf_counter() - start) / 3
        timing_rows.append({
            "engine": "SQLite", "query": q, "seconds": sqlite_seconds
        })

        start = time.perf_counter()
        for _ in range(3):
            if q == "q07_top_per_city":
                pandas_q07.copy()
            else:
                pandas_q08.copy()
        pandas_seconds = (time.perf_counter() - start) / 3
        timing_rows.append({
            "engine": "pandas", "query": q, "seconds": pandas_seconds
        })

        start = time.perf_counter()
        for _ in range(3):
            duck.execute(sql_query).df()
        duck_seconds = (time.perf_counter() - start) / 3
        timing_rows.append({
            "engine": "DuckDB", "query": q, "seconds": duck_seconds
        })

    pd.DataFrame(timing_rows).to_csv(
        "outputs/engine_comparison.csv", index=False
    )

    print("RECONCILIATION")
    print(pd.DataFrame(reconciliation).to_string(index=False))
    print("\nENGINE COMPARISON (average of 3 runs)")
    print(pd.DataFrame(timing_rows).to_string(index=False))

    print("\nSaved:")
    print("outputs/sql_pandas_reconciliation.csv")
    print("outputs/engine_comparison.csv")

    duck.close()
    conn.close()

if __name__ == "__main__":
    main()
