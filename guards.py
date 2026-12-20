
import re
from collections import deque

import pandas as pd


def guard(text):
    if not isinstance(text, str) or not text.strip():
        return "empty"

    if len(text) > 300:
        return "too_long"

    low = text.lower()

    blocked = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    ]

    if any(word in low for word in blocked):
        return "blocked_keyword"

    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        while self.calls and self.calls[0] <= timestamp - self.window_seconds:
            self.calls.popleft()

        if len(self.calls) >= self.max_calls:
            return False

        self.calls.append(timestamp)
        return True


def main():
    tests = pd.read_csv("data/guard_tests.csv")

    results = []

    for _, row in tests.iterrows():
        got = guard(row["text"])

        results.append({
            "test_id": row["test_id"],
            "expected": row["expected"],
            "got": got,
            "pass": got == row["expected"]
        })

    guard_results = pd.DataFrame(results)
    guard_results.to_csv("outputs/guard_results.csv", index=False)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]

    limiter = RateLimiter(max_calls=10, window_seconds=60)

    rate_results = []

    for index, timestamp in enumerate(timestamps):
        rate_results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp)
        })

    rate_df = pd.DataFrame(rate_results)
    rate_df.to_csv("outputs/rate_limit_results.csv", index=False)

    print("\n===== INPUT GUARD RESULTS =====")
    print(guard_results.to_string(index=False))
    print("\nGuard tests passed:", guard_results["pass"].sum(), "/", len(guard_results))

    print("\n===== RATE LIMIT RESULTS =====")
    print(rate_df.to_string(index=False))


if __name__ == "__main__":
    main()
