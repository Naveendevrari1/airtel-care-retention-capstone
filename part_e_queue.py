
import json
import pandas as pd


def main():
    extraction = pd.read_csv("outputs/extraction_results.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")

    # Keep only successfully extracted tickets
    accepted = extraction[
        extraction["status"] == "accepted"
    ].copy()

    # Attach ticket details and customer risk information
    data = accepted.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="inner",
        validate="one_to_one"
    )

    data = data.merge(
        scores,
        on="subscriber_id",
        how="inner",
        validate="many_to_one"
    )

    data = data.merge(
        features[["subscriber_id", "churned"]],
        on="subscriber_id",
        how="inner",
        validate="many_to_one"
    )

    urgency_order = {
        "urgent": 0,
        "normal": 1,
        "low": 2
    }

    risk_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    data["urgency_order"] = data["urgency"].map(urgency_order)
    data["risk_order"] = data["risk_band"].map(risk_order)

    if data[["urgency_order", "risk_order"]].isna().any().any():
        raise ValueError("Unexpected urgency or risk band found.")

    # Queue 1: urgency only
    urgency_queue = data.sort_values(
        ["urgency_order", "created_at", "ticket_id"],
        kind="stable"
    ).head(25).copy()

    # Queue 2: urgency first, then churn risk
    risk_queue = data.sort_values(
        ["urgency_order", "risk_order", "created_at", "ticket_id"],
        kind="stable"
    ).head(25).copy()

    # Save the risk-aware priority queue
    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability"
    ]

    risk_queue[output_columns].to_csv(
        "outputs/priority_queue.csv",
        index=False
    )

    # Calculate distinct-subscriber churn rates
    base_churn_rate = features["churned"].mean()

    urgency_subscribers = urgency_queue.drop_duplicates(
        "subscriber_id"
    )

    risk_subscribers = risk_queue.drop_duplicates(
        "subscriber_id"
    )

    urgency_churn_rate = urgency_subscribers["churned"].mean()
    risk_churn_rate = risk_subscribers["churned"].mean()

    risk_aware_lift = (
        risk_churn_rate / base_churn_rate
        if base_churn_rate else 0
    )

    urgency_only_low_band_tickets = int(
        (urgency_queue["risk_band"] == "Low").sum()
    )

    evaluation = {
        "base_churn_rate": float(base_churn_rate),
        "urgency_only_distinct_subscribers": int(
            urgency_subscribers["subscriber_id"].nunique()
        ),
        "urgency_only_churn_rate": float(urgency_churn_rate),
        "risk_aware_distinct_subscribers": int(
            risk_subscribers["subscriber_id"].nunique()
        ),
        "risk_aware_churn_rate": float(risk_churn_rate),
        "risk_aware_lift": float(risk_aware_lift),
        "urgency_only_low_band_tickets": urgency_only_low_band_tickets
    }

    with open("outputs/queue_evaluation.json", "w") as f:
        json.dump(evaluation, f, indent=2)

    print("\n===== QUEUE INPUT SUMMARY =====")
    print("Accepted extraction rows:", len(accepted))
    print("Merged rows:", len(data))
    print("Urgency-only queue:", len(urgency_queue))
    print("Risk-aware queue:", len(risk_queue))

    print("\n===== RISK-AWARE PRIORITY QUEUE =====")
    print(risk_queue[output_columns].to_string(index=False))

    print("\n===== QUEUE EVALUATION =====")
    print(json.dumps(evaluation, indent=2))

    print("\nSaved priority_queue.csv and queue_evaluation.json")


if __name__ == "__main__":
    main()
