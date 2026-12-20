import pandas as pd
from pathlib import Path

def clean_subscribers(raw, plans):
    df = raw.copy()

    # 1. Trim and collapse spaces in every column
    for col in df.columns:
        df[col] = (
            df[col].astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # 2. Convert placeholders to missing, except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace(
                {"": pd.NA, "NA": pd.NA, "null": pd.NA, "None": pd.NA}
            )

    # 3. Standardize selected columns
    df["name"] = df["name"].str.title()
    df["city"] = df["city"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (
        df["contract"].str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )

    # 4. Remove exact duplicates and stale subscriber IDs
    exact_dropped = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").copy()

    df["_file_order"] = range(len(df))
    df["_updated_sort"] = pd.to_datetime(
        df["last_updated"], errors="coerce"
    )

    stale_dropped = int(df["subscriber_id"].duplicated().sum())
    df = df.sort_values(
        ["_updated_sort", "_file_order"],
        na_position="first"
    )
    df = df.drop_duplicates("subscriber_id", keep="last").copy()

    df = df.drop(columns=["_file_order", "_updated_sort"])

    # 5. Reject missing or unknown plans
    valid_plans = set(plans["plan_id"].astype(str).str.strip())

    missing_plan = df["plan_id"].isna()
    unknown_plan = (
        df["plan_id"].notna()
        & ~df["plan_id"].isin(valid_plans)
    )

    rejected = []

    for _, row in df[missing_plan].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "missing_plan_id"
        })

    for _, row in df[unknown_plan].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "unknown_plan_id"
        })

    df = df[~(missing_plan | unknown_plan)].copy()

    # 6. Convert numeric columns
    numeric_cols = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned",
        "total_billed_inr"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = pd.NA

    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = pd.NA

    # 7. Impute missing values
    for col in [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d"
    ]:
        df[col + "_imputed"] = df[col].isna()

    tenure_median = df["tenure_months"].median()
    support_median = df["support_calls_30d"].median()

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)

    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].median()
    df["monthly_charges_inr"] = df.apply(
        lambda row: (
            plan_medians[row["plan_id"]]
            if pd.isna(row["monthly_charges_inr"])
            else row["monthly_charges_inr"]
        ),
        axis=1
    )

    # 8. Parse signup dates
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # 9. Flag billing mismatches only when tenure and charges were not imputed
    mismatch_eligible = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
    )

    mismatch = (
        df["total_billed_inr"]
        - df["tenure_months"] * df["monthly_charges_inr"]
    ).abs() > 0.01

    df["billing_mismatch"] = mismatch_eligible & mismatch

    # 10. Sort and select exact output columns
    output_columns = [
        "subscriber_id", "name", "phone", "city", "plan_id",
        "contract", "tenure_months", "monthly_charges_inr",
        "support_calls_30d", "autopay", "signup_date",
        "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed",
        "support_calls_30d_imputed", "billing_mismatch",
        "signup_date_invalid"
    ]

    df = df.sort_values("subscriber_id").reset_index(drop=True)

    for col in [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]:
        df[col] = df[col].astype(int)

    df = df[output_columns]

    return df, rejected, {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df)
    }


def main():
    raw_path = list(Path("data").rglob("raw_subscribers.csv"))[0]
    plans_path = list(Path("data").rglob("plans.csv"))[0]

    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    plans = pd.read_csv(plans_path, dtype=str, keep_default_na=False)

    clean, rejected, log = clean_subscribers(raw, plans)

    Path("data/clean").mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    clean.to_csv("data/clean/subscribers.csv", index=False)
    pd.DataFrame(
        rejected,
        columns=["entity", "record_id", "reason"]
    ).to_csv("outputs/rejected_subscribers.csv", index=False)

    print("Subscriber cleaning completed.")
    print("Output rows:", len(clean))
    print("Output columns:", len(clean.columns))
    print("Cleaning summary:")
    for key, value in log.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
