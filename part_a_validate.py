
import pandas as pd
from collections import Counter
from pathlib import Path
from schema_check import validate_record

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

stages = {
    "raw": DATA_DIR / "raw_subscribers.csv",
    "clean": DATA_DIR / "clean" / "subscribers.csv"
}

report = []

for stage, file_path in stages.items():
    df = pd.read_csv(file_path, dtype=str, keep_default_na=False)

    violation_counts = Counter()
    rows_with_violation = 0

    for record in df.to_dict("records"):
        violations = validate_record(record)

        if violations:
            rows_with_violation += 1

        for field, rule in violations:
            violation_counts[(field, rule)] += 1

    for (field, rule), count in sorted(violation_counts.items()):
        report.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    report.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violation
    })

result = pd.DataFrame(
    report,
    columns=["stage", "field", "rule", "violations"]
)

OUTPUT_DIR.mkdir(exist_ok=True)
result.to_csv(OUTPUT_DIR / "validation_report.csv", index=False)

print(result.to_string(index=False))
print("\nValidation report saved successfully.")
