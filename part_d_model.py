from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

ROOT = Path(".")
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42

# --------------------------------------------------
# FIXED DATA AND FEATURE SETUP
# --------------------------------------------------
df = pd.read_csv(OUT / "subscriber_features.csv")

numeric_candidates = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

categorical_candidates = ["line", "contract"]

candidates = numeric_candidates + categorical_candidates

# Empty ticket counts mean zero tickets.
df[["tickets_90d", "high_priority_tickets"]] = (
    df[["tickets_90d", "high_priority_tickets"]].fillna(0)
)

y = df["churned"].astype(int)

X_encoded = pd.get_dummies(
    df[candidates],
    columns=categorical_candidates,
    drop_first=True
).astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# --------------------------------------------------
# TASK 1: SPLIT AND BASELINE
# --------------------------------------------------
lazy_predictions = np.zeros(len(y_test), dtype=int)

baseline = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": float(accuracy_score(y_test, lazy_predictions)),
    "lazy_recall": float(recall_score(y_test, lazy_predictions, zero_division=0))
}

with open(OUT / "split_and_baseline.json", "w") as f:
    json.dump(baseline, f, indent=2)

# --------------------------------------------------
# TASK 2: LEAKAGE SCAN
# --------------------------------------------------
leak_features = [
    "retention_offer_declined",
    "cancellation_reason"
]

scan_data = df[numeric_candidates].copy()
scan_data["avg_resolution_hours"] = scan_data[
    "avg_resolution_hours"
].fillna(scan_data["avg_resolution_hours"].median())

scan_data["retention_offer_declined"] = df[
    "retention_offer_declined"
].astype(float)

scan_data["cancellation_reason"] = (
    df["cancellation_reason"].fillna("").astype(str).str.strip().ne("")
).astype(int)

leakage_rows = []

for feature in numeric_candidates + leak_features:
    score = roc_auc_score(y, scan_data[feature].astype(float))
    direction_free_auc = max(score, 1 - score)

    leakage_rows.append({
        "feature": feature,
        "single_feature_auc": direction_free_auc,
        "flagged": bool(direction_free_auc >= 0.90)
    })

leakage_scan = pd.DataFrame(leakage_rows)
leakage_scan.to_csv(OUT / "leakage_scan.csv", index=False)

# --------------------------------------------------
# LOGISTIC REGRESSION: CLEAN VS WITH LEAKS
# --------------------------------------------------
def fit_and_measure(X, variant):
    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    )

    pipeline.fit(Xtr, ytr)

    probabilities = pipeline.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, probabilities)

    coefficients = np.abs(
        pipeline.named_steps["logisticregression"].coef_[0]
    )

    largest = float(coefficients.max())
    other = np.delete(coefficients, coefficients.argmax())
    median_other = float(np.median(other))

    return {
        "variant": variant,
        "test_auc": float(auc),
        "largest_abs_coefficient": largest,
        "median_abs_other_coefficients": median_other
    }


clean_result = fit_and_measure(X_encoded, "clean")

X_with_leaks = X_encoded.copy()
X_with_leaks["retention_offer_declined"] = scan_data[
    "retention_offer_declined"
]
X_with_leaks["cancellation_reason"] = scan_data[
    "cancellation_reason"
]

leak_result = fit_and_measure(X_with_leaks, "with_leaks")

pd.DataFrame(
    [clean_result, leak_result]
).to_csv(OUT / "leakage_model_comparison.csv", index=False)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------
print("PART D TASKS 1 AND 2 COMPLETED")

print("\nSPLIT AND BASELINE")
print(json.dumps(baseline, indent=2))

print("\nLEAKAGE SCAN")
print(leakage_scan.to_string(index=False))

print("\nLEAKAGE MODEL COMPARISON")
print(pd.DataFrame([clean_result, leak_result]).to_string(index=False))

print("\nSaved:")
print("outputs/split_and_baseline.json")
print("outputs/leakage_scan.csv")
print("outputs/leakage_model_comparison.csv")

# --------------------------------------------------
# TASK 3: COMPARE 16 MODEL FAMILIES
# --------------------------------------------------
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = [
    ("lr", LogisticRegression(max_iter=1000, random_state=42)),
    ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
    ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
    ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
    ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
    ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
    ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
    ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
    ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
    ("dt_entropy_d4", DecisionTreeClassifier(
        criterion="entropy", max_depth=4, random_state=42
    )),
    ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
    ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
    ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
    ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
    ("gb_lr0.1", GradientBoostingClassifier(
        learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42
    )),
    ("gb_lr0.5", GradientBoostingClassifier(
        learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42
    ))
]

model_rows = []

for model_name, model in models:
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=["f1", "roc_auc", "accuracy"],
        return_train_score=True,
        n_jobs=1
    )

    auc_mean = scores["test_roc_auc"].mean()
    auc_std = scores["test_roc_auc"].std(ddof=1)

    model_rows.append({
        "model": model_name,
        "cv_f1_mean": scores["test_f1"].mean(),
        "cv_f1_std": scores["test_f1"].std(ddof=1),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "train_accuracy_mean": scores["train_accuracy"].mean(),
        "fit_seconds_mean": scores["fit_time"].mean()
    })

model_comparison = pd.DataFrame(model_rows)
model_comparison.to_csv(OUT / "model_comparison.csv", index=False)

print("\n===== 16 MODEL COMPARISON =====")
print(model_comparison.round(4).to_string(index=False))

print("\nSaved: outputs/model_comparison.csv")
print("Models evaluated:", len(model_comparison))

# ============================================================
# PART D TASK 4: IMBALANCE THREE WAYS
# ============================================================

from imblearn.over_sampling import SMOTE
from sklearn.metrics import precision_score, f1_score

# Fit preprocessing only on training data
imb_imputer = SimpleImputer(strategy="median")
imb_scaler = StandardScaler()

X_train_imp = imb_imputer.fit_transform(X_train)
X_test_imp = imb_imputer.transform(X_test)

X_train_scaled = imb_scaler.fit_transform(X_train_imp)
X_test_scaled = imb_scaler.transform(X_test_imp)

y_train_array = np.asarray(y_train)
y_test_array = np.asarray(y_test)

strategies = {}

# 1. No correction
lr_none = LogisticRegression(max_iter=1000, random_state=42)
lr_none.fit(X_train_scaled, y_train_array)
strategies["none"] = (
    lr_none.predict(X_test_scaled),
    lr_none.predict_proba(X_test_scaled)[:, 1]
)

# 2. Balanced class weights
lr_balanced = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)
lr_balanced.fit(X_train_scaled, y_train_array)
strategies["class_weight_balanced"] = (
    lr_balanced.predict(X_test_scaled),
    lr_balanced.predict_proba(X_test_scaled)[:, 1]
)

# 3. SMOTE on training data only
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train_array
)

lr_smote = LogisticRegression(max_iter=1000, random_state=42)
lr_smote.fit(X_train_smote, y_train_smote)

strategies["smote"] = (
    lr_smote.predict(X_test_scaled),
    lr_smote.predict_proba(X_test_scaled)[:, 1]
)

# Evaluate all strategies on the same untouched test set
imbalance_results = []

for strategy, (predictions, probabilities) in strategies.items():
    imbalance_results.append({
        "strategy": strategy,
        "accuracy": accuracy_score(y_test_array, predictions),
        "precision": precision_score(
            y_test_array, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test_array, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test_array, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test_array, probabilities)
    })

imbalance_df = pd.DataFrame(imbalance_results)
imbalance_df.to_csv("outputs/imbalance_comparison.csv", index=False)

# Record SMOTE training counts in the existing JSON
with open("outputs/split_and_baseline.json", "r") as f:
    split_info = json.load(f)

split_info["smote_train_rows"] = int(len(y_train_smote))
split_info["smote_train_churners"] = int(np.sum(y_train_smote))

with open("outputs/split_and_baseline.json", "w") as f:
    json.dump(split_info, f, indent=2)

print("\n===== PART D TASK 4 COMPLETED =====")
print(imbalance_df.round(4).to_string(index=False))

print("\nSMOTE TRAINING COUNTS")
print("Rows:", len(y_train_smote))
print("Churners:", int(np.sum(y_train_smote)))

print("\nSaved:")
print("outputs/imbalance_comparison.csv")
print("outputs/split_and_baseline.json")

# ============================================================
# PART D TASK 5: THRESHOLD BY MONEY
# ============================================================

threshold_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

threshold_model.fit(X_train, y_train)

test_probabilities = threshold_model.predict_proba(X_test)[:, 1]
y_test_array = np.asarray(y_test)

thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)

threshold_results = []

for threshold in thresholds:
    predictions = (test_probabilities >= threshold).astype(int)

    tp = int(np.sum((predictions == 1) & (y_test_array == 1)))
    fp = int(np.sum((predictions == 1) & (y_test_array == 0)))
    fn = int(np.sum((predictions == 0) & (y_test_array == 1)))

    precision = precision_score(
        y_test_array, predictions, zero_division=0
    )
    recall = recall_score(
        y_test_array, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test_array, predictions, zero_division=0
    )

    net_value = tp * 0.35 * 4800 - (tp + fp) * 500

    threshold_results.append({
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": net_value
    })

threshold_df = pd.DataFrame(threshold_results)
threshold_df.to_csv("outputs/threshold_table.csv", index=False)

# Best threshold by net business value
best_value_index = threshold_df["net_value_inr"].idxmax()
best_value_row = threshold_df.loc[best_value_index]

# Best threshold by F1; ascending thresholds ensure lower threshold wins ties
best_f1_index = threshold_df["f1"].idxmax()
best_f1_row = threshold_df.loc[best_f1_index]

chosen_threshold = {
    "threshold": float(best_value_row["threshold"]),
    "net_value_inr": float(best_value_row["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1_row["threshold"]),
    "net_value_at_f1_optimal_inr": float(
        best_f1_row["net_value_inr"]
    )
}

with open("outputs/chosen_threshold.json", "w") as f:
    json.dump(chosen_threshold, f, indent=2)

print("\n===== PART D TASK 5 COMPLETED =====")
print(threshold_df.round(4).to_string(index=False))

print("\nCHOSEN THRESHOLD")
print(json.dumps(chosen_threshold, indent=2))

print("\nSaved:")
print("outputs/threshold_table.csv")
print("outputs/chosen_threshold.json")

# ============================================================
# PART D TASK 6: READ MODEL AND SCORE EVERY SUBSCRIBER
# ============================================================

from sklearn.model_selection import cross_val_predict


# Rebuild the complete feature matrix inside this script process
feature_data = pd.read_csv("outputs/subscriber_features.csv")

numeric_cols = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

categorical_cols = ["line", "contract"]

model_data = feature_data[numeric_cols + categorical_cols].copy()
model_data["tickets_90d"] = model_data["tickets_90d"].fillna(0)
model_data["high_priority_tickets"] = model_data["high_priority_tickets"].fillna(0)

X = pd.get_dummies(
    model_data,
    columns=categorical_cols,
    drop_first=True
).astype(float)

y = feature_data["churned"].astype(int)

# 1. Save coefficients from logistic regression fitted on training rows
fitted_lr = threshold_model.named_steps["logisticregression"]

coefficient_df = pd.DataFrame({
    "feature": X.columns,
    "coefficient": fitted_lr.coef_[0]
})

coefficient_df.to_csv("outputs/lr_coefficients.csv", index=False)

# 2. Generate out-of-fold probabilities for all subscribers
oof_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probabilities = cross_val_predict(
    threshold_model,
    X,
    y,
    cv=oof_cv,
    method="predict_proba"
)[:, 1]

# 3. Use the chosen business threshold
with open("outputs/chosen_threshold.json", "r") as f:
    threshold_info = json.load(f)

final_threshold = float(threshold_info["threshold"])

# Read subscriber IDs in the original feature-table order
subscriber_data = pd.read_csv("outputs/subscriber_features.csv")

risk_bands = np.where(
    oof_probabilities >= final_threshold,
    "High",
    np.where(
        oof_probabilities >= final_threshold / 2,
        "Medium",
        "Low"
    )
)

# 4. Save churn scores
churn_scores = pd.DataFrame({
    "subscriber_id": subscriber_data["subscriber_id"],
    "churn_probability": np.round(oof_probabilities, 4),
    "risk_band": risk_bands
})

churn_scores.to_csv("outputs/churn_scores.csv", index=False)

# 5. Calculate summary metrics
actual_churn = np.asarray(y)

band_summary = {}

for band in ["High", "Medium", "Low"]:
    mask = risk_bands == band

    band_summary[band] = {
        "rows": int(mask.sum()),
        "churn_rate": (
            float(actual_churn[mask].mean())
            if mask.sum() > 0 else 0.0
        )
    }

churn_summary = {
    "oof_roc_auc": float(
        roc_auc_score(actual_churn, oof_probabilities)
    ),
    "threshold": final_threshold,
    "rows_per_band": {
        band: details["rows"]
        for band, details in band_summary.items()
    },
    "churn_rate_per_band": {
        band: details["churn_rate"]
        for band, details in band_summary.items()
    }
}

with open("outputs/churn_scores_summary.json", "w") as f:
    json.dump(churn_summary, f, indent=2)

print("\n===== PART D TASK 6 COMPLETED =====")

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print(coefficient_df.round(4).to_string(index=False))

print("\nOUT-OF-FOLD ROC-AUC")
print(round(churn_summary["oof_roc_auc"], 4))

print("\nRISK BAND SUMMARY")
print(json.dumps(churn_summary, indent=2))

print("\nCHURN SCORE PREVIEW")
print(churn_scores.head(10).to_string(index=False))

print("\nSaved:")
print("outputs/lr_coefficients.csv")
print("outputs/churn_scores.csv")
print("outputs/churn_scores_summary.json")
