from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(".")
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

tickets = pd.read_csv(ROOT / "data/clean/tickets.csv")
agents = pd.read_csv(ROOT / "data/agents.csv")

# Closed tickets only
df = tickets.loc[tickets["resolution_hours"].notna()].copy()
df["created_at"] = pd.to_datetime(df["created_at"])

values = df["resolution_hours"].astype(float)
population_mean = values.mean()
population_std = values.std(ddof=0)

# --------------------------------------------------
# TASK 1: DESCRIPTIVES AND OUTLIERS
# --------------------------------------------------
descriptives = pd.DataFrame([
    ("n", len(values)),
    ("mean", values.mean()),
    ("median", values.median()),
    ("std_sample", values.std(ddof=1)),
    ("std_population", values.std(ddof=0)),
    ("skew", values.skew()),
    ("q1", values.quantile(0.25)),
    ("q3", values.quantile(0.75))
], columns=["metric", "value"])

descriptives.to_csv(OUT / "descriptives.csv", index=False)

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1

outlier_rows = []

for k in [1.0, 1.5, 3.0]:
    upper_fence = q3 + k * iqr
    count = int((values > upper_fence).sum())
    outlier_rows.append((f"IQR_{k}", k, count))

z_scores = np.abs((values - population_mean) / population_std)
outlier_rows.append(("z_score", 3, int((z_scores > 3).sum())))

pd.DataFrame(
    outlier_rows,
    columns=["method", "parameter", "count"]
).to_csv(OUT / "outliers.csv", index=False)

# --------------------------------------------------
# TASK 2: SAMPLING AND CENTRAL LIMIT THEOREM
# --------------------------------------------------
population_city_share = df["city"].value_counts(normalize=True)

def city_tvd(sample):
    sample_share = sample["city"].value_counts(normalize=True)
    all_cities = population_city_share.index.union(sample_share.index)
    p = population_city_share.reindex(all_cities, fill_value=0)
    q = sample_share.reindex(all_cities, fill_value=0)
    return 0.5 * np.abs(p - q).sum()

samples = {}

samples["srs"] = df.sample(400, random_state=7)

samples["stratified"] = (
    df.groupby("city", group_keys=False)
      .sample(frac=400 / len(df), random_state=7)
)

samples["convenience"] = (
    df.sort_values(["city", "ticket_id"]).head(400)
)

sampling_rows = []

for method, sample in samples.items():
    sampling_rows.append({
        "method": method,
        "n": len(sample),
        "mean_error": abs(sample["resolution_hours"].mean() - population_mean),
        "city_tvd": city_tvd(sample)
    })

pd.DataFrame(sampling_rows).to_csv(
    OUT / "sampling.csv", index=False
)

rng = np.random.default_rng(42)
population_values = values.to_numpy()

sample_means = np.array([
    rng.choice(population_values, size=50, replace=True).mean()
    for _ in range(500)
])

empirical_sd = float(np.std(sample_means, ddof=1))
theoretical_se = float(population_std / np.sqrt(50))

clt_result = {
    "empirical_sd_of_means": empirical_sd,
    "theoretical_se": theoretical_se,
    "ratio": empirical_sd / theoretical_se,
    "skew_of_means": float(pd.Series(sample_means).skew()),
    "skew_of_population": float(values.skew())
}

with open(OUT / "clt.json", "w") as f:
    json.dump(clt_result, f, indent=2)

# --------------------------------------------------
# TASK 3: FIVE HYPOTHESIS TESTS
# --------------------------------------------------
test_rows = []

def add_test(test_id, description, statistic, degrees_freedom, p_value):
    decision = "reject_H0" if p_value < 0.05 else "fail_to_reject_H0"
    test_rows.append({
        "test_id": test_id,
        "description": description,
        "statistic": statistic,
        "df": degrees_freedom,
        "p_value": p_value,
        "decision": decision
    })

# T1: One-sample t-test, H0 mean = 24
n1 = len(values)
t1_stat = (values.mean() - 24) / (values.std(ddof=1) / np.sqrt(n1))
t1_p = 2 * stats.t.sf(abs(t1_stat), df=n1 - 1)
add_test("T1", "One-sample mean resolution time equals 24 hours",
         t1_stat, n1 - 1, t1_p)

# T2: Weekday vs weekend, specified pooled df and Welch SE
weekday = df.loc[df["created_at"].dt.dayofweek < 5, "resolution_hours"].astype(float)
weekend = df.loc[df["created_at"].dt.dayofweek >= 5, "resolution_hours"].astype(float)

n_wd, n_we = len(weekday), len(weekend)
t2_se = np.sqrt(
    weekday.var(ddof=1) / n_wd +
    weekend.var(ddof=1) / n_we
)
t2_stat = (weekday.mean() - weekend.mean()) / t2_se
t2_df = n_wd + n_we - 2
t2_p = 2 * stats.t.sf(abs(t2_stat), df=t2_df)

add_test("T2", "Weekday and weekend mean resolution times are equal",
         t2_stat, t2_df, t2_p)

# T3: Paired agent before-after
differences = (
    agents["hours_before"].astype(float) -
    agents["hours_after"].astype(float)
)
n3 = len(differences)
t3_stat = differences.mean() / (differences.std(ddof=1) / np.sqrt(n3))
t3_p = 2 * stats.t.sf(abs(t3_stat), df=n3 - 1)

add_test("T3", "Mean agent hours before and after are equal",
         t3_stat, n3 - 1, t3_p)

# T4: One-way ANOVA across four metro cities
metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
metro_groups = [
    df.loc[df["city"] == city, "resolution_hours"].astype(float)
    for city in metro_cities
]
t4_stat, t4_p = stats.f_oneway(*metro_groups)

add_test("T4", "Mean resolution time is equal across four metro cities",
         t4_stat, 3, t4_p)

# T5: Chi-square independence between city and channel
metro = df[df["city"].isin(metro_cities)]
contingency = pd.crosstab(metro["city"], metro["channel"])
t5_stat, t5_p, t5_df, _ = stats.chi2_contingency(contingency)

add_test("T5", "Channel mix is independent of metro city",
         t5_stat, t5_df, t5_p)

pd.DataFrame(test_rows).to_csv(
    OUT / "hypothesis_tests.csv", index=False
)

# --------------------------------------------------
# TASK 4: CONFIDENCE INTERVALS
# --------------------------------------------------
ci_rows = []

for city in metro_cities:
    city_values = df.loc[
        df["city"] == city, "resolution_hours"
    ].astype(float)

    n = len(city_values)
    mean = city_values.mean()
    standard_error = city_values.std(ddof=1) / np.sqrt(n)
    critical_value = stats.t.ppf(0.975, df=n - 1)

    ci_rows.append({
        "city": city,
        "n": n,
        "mean": mean,
        "ci_low": mean - critical_value * standard_error,
        "ci_high": mean + critical_value * standard_error
    })

pd.DataFrame(ci_rows).to_csv(
    OUT / "confidence_intervals.csv", index=False
)

# --------------------------------------------------
# TASK 4: SIMULATED TYPE I ERROR AND POWER
# --------------------------------------------------
error_rows = []

scenarios = [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]

for true_mean, sample_size in scenarios:
    shifted_values = population_values + (true_mean - population_mean)
    rng = np.random.default_rng(11)
    critical_value = stats.t.ppf(0.975, df=sample_size - 1)

    rejected = 0

    for _ in range(2000):
        sample = rng.choice(
            shifted_values,
            size=sample_size,
            replace=True
        )

        statistic = (
            sample.mean() - 24
        ) / (
            sample.std(ddof=1) / np.sqrt(sample_size)
        )

        if abs(statistic) > critical_value:
            rejected += 1

    error_rows.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejected / 2000
    })

pd.DataFrame(error_rows).to_csv(
    OUT / "error_rates.csv", index=False
)

print("PART C STATISTICS COMPLETED")
print("Closed tickets:", len(df))
print("Generated files:")
for filename in [
    "descriptives.csv",
    "outliers.csv",
    "sampling.csv",
    "clt.json",
    "hypothesis_tests.csv",
    "confidence_intervals.csv",
    "error_rates.csv"
]:
    print("outputs/" + filename)
