
import json
import pandas as pd

from contract import build_prompt, clean_for_prompt, parse, check
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback = ""
    last_failure = "parse"

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError:
            last_failure = "parse"
            feedback = (
                "Your previous response was invalid: "
                "the response was not a valid JSON object."
            )
            continue

        problems = check(result)

        if not problems:
            return {
                "ticket_id": ticket_id,
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "issue_type": result["issue_type"],
                "urgency": result["urgency"]
            }

        last_failure = "validation"
        feedback = (
            "Your previous response was invalid: "
            + "; ".join(problems)
        )

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": ""
    }


def run_experiment(tickets, max_attempts):
    results = []
    total_calls = 0
    total_prompt_chars = 0

    for _, row in tickets.iterrows():
        feedback = ""

        for attempt in range(1, max_attempts + 1):
            prompt = build_prompt(row["text"], feedback)
            total_prompt_chars += len(prompt)
            total_calls += 1

            raw = mock_extract(prompt, row["ticket_id"], attempt)

            try:
                result = parse(raw)
            except ValueError:
                feedback = (
                    "Your previous response was invalid: "
                    "the response was not a valid JSON object."
                )
                last_failure = "parse"
                continue

            problems = check(result)

            if not problems:
                results.append({
                    "ticket_id": row["ticket_id"],
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "issue_type": result["issue_type"],
                    "urgency": result["urgency"]
                })
                break

            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )
            last_failure = "validation"

        else:
            results.append({
                "ticket_id": row["ticket_id"],
                "status": "rejected",
                "attempts": max_attempts,
                "failure_reason": last_failure,
                "issue_type": "",
                "urgency": ""
            })

    accepted = sum(r["status"] == "accepted" for r in results)

    return results, {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": len(results) - accepted,
        "mean_attempts": total_calls / len(tickets),
        "prompt_chars": total_prompt_chars
    }


def main():
    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets = tickets.sort_values("ticket_id").head(300).copy()

    tickets["text_clean"] = tickets["text"].apply(clean_for_prompt)

    chars_before = int(tickets["text"].str.len().sum())
    chars_after = int(tickets["text_clean"].str.len().sum())

    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100
    )

    tradeoff_rows = []
    results_for_two = None

    for attempts in [1, 2, 3]:
        results, metrics = run_experiment(
            tickets[["ticket_id", "text_clean"]].rename(
                columns={"text_clean": "text"}
            ),
            attempts
        )

        tradeoff_rows.append(metrics)

        if attempts == 2:
            results_for_two = results

    tradeoff = pd.DataFrame(tradeoff_rows)
    tradeoff.to_csv("outputs/extraction_tradeoff.csv", index=False)

    extraction_results = pd.DataFrame(results_for_two)
    extraction_results.to_csv(
        "outputs/extraction_results.csv",
        index=False
    )

    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump({
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": round(reduction_pct, 2)
        }, f, indent=2)

    accepted_results = extraction_results[
        extraction_results["status"] == "accepted"
    ].merge(
        tickets[["ticket_id", "category"]],
        on="ticket_id",
        how="left"
    )

    category_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    expected_types = accepted_results["category"].map(category_map)

    agreement = (
        accepted_results["issue_type"] == expected_types
    ).mean()

    with open("outputs/extraction_quality.json", "w") as f:
        json.dump({
            "accepted": len(accepted_results),
            "issue_type_agreement": float(agreement)
        }, f, indent=2)

    print("\n===== PART E1 COMPLETED =====")
    print("\nTRADE-OFF")
    print(tradeoff.to_string(index=False))

    print("\nPROMPT CLEANING")
    print(json.dumps({
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2)
    }, indent=2))

    print("\nEXTRACTION QUALITY")
    print(json.dumps({
        "accepted": len(accepted_results),
        "issue_type_agreement": round(float(agreement), 4)
    }, indent=2))

    print("\nRESULT COUNTS")
    print(extraction_results["status"].value_counts().to_dict())

    print("\nSaved E1 output files.")


if __name__ == "__main__":
    main()
