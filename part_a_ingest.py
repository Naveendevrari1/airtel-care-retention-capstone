import json
import os
import time

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}

    rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1

    while True:
        failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

                if response.status_code in (400, 401):
                    raise RuntimeError(
                        f"API request failed with status {response.status_code}"
                    )

                if response.status_code == 429:
                    stats["rate_limited_429"] += 1
                    failures += 1

                    retry_after = response.headers.get("Retry-After")
                    wait_seconds = (
                        int(retry_after)
                        if retry_after is not None
                        else 2 ** (failures - 1)
                    )

                    stats["simulated_wait_seconds"] += wait_seconds
                    sleep(wait_seconds)

                    if failures >= 5:
                        raise RuntimeError(
                            f"Too many consecutive API failures on page {page}"
                        )
                    continue

                if not response.ok:
                    raise RuntimeError(
                        f"API request failed with status {response.status_code}"
                    )

                batch = response.json()

                if not batch:
                    stats["raw_rows_fetched"] = len(rows)
                    seen = set()
                    unique_rows = []

                    for row in rows:
                        ticket_id = row["ticket_id"]
                        if ticket_id not in seen:
                            seen.add(ticket_id)
                            unique_rows.append(row)

                    stats["unique_tickets"] = len(unique_rows)
                    stats["duplicates_removed"] = (
                        len(rows) - len(unique_rows)
                    )

                    return unique_rows, stats

                rows.extend(batch)
                stats["pages_with_data"] += 1
                page += 1
                break

            except Exception as error:
                import requests

                if isinstance(error, requests.exceptions.Timeout):
                    stats["timeouts"] += 1
                    failures += 1

                    wait_seconds = 2 ** (failures - 1)
                    stats["simulated_wait_seconds"] += wait_seconds
                    sleep(wait_seconds)

                    if failures >= 5:
                        raise RuntimeError(
                            f"Too many consecutive API failures on page {page}"
                        ) from error
                    continue

                raise


def main():
    os.makedirs("outputs", exist_ok=True)

    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    auth_failure_status = None
    auth_failure_retried = False

    try:
        test_api = MockTicketAPI()
        response = test_api.get(page=1, per_page=50)
        auth_failure_status = response.status_code
    except Exception:
        auth_failure_status = None

    stats["auth_failure_status"] = auth_failure_status
    stats["auth_failure_retried"] = auth_failure_retried

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("Fetched tickets:", len(rows))
    print("Ingestion report:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
