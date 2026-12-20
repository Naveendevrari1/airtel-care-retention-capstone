
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = "data/care.db"

def main():
    Path("data").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    # Create a fresh database for a repeatable build
    db_file = Path(DB_PATH)
    if db_file.exists():
        db_file.unlink()

    conn = sqlite3.connect(DB_PATH)

    try:
        conn.execute("PRAGMA foreign_keys = ON")

        with open("schema.sql", "r") as f:
            conn.executescript(f.read())

        # Load source CSV files
        plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
        subscribers = pd.read_csv(
            "data/clean/subscribers.csv", dtype=str, keep_default_na=False
        )
        agents = pd.read_csv("data/agents.csv", dtype=str, keep_default_na=False)
        tickets = pd.read_csv(
            "data/clean/tickets.csv", dtype=str, keep_default_na=False
        )
        usage = pd.read_csv(
            "data/clean/monthly_usage.csv", dtype=str, keep_default_na=False
        )

        # Plans
        conn.executemany(
            """INSERT INTO plans
            (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
            VALUES (?, ?, ?, ?, ?)""",
            [
                (r.plan_id, r.plan_name, r.line,
                 int(r.monthly_price_inr), int(r.data_cap_gb))
                for r in plans.itertuples(index=False)
            ]
        )

        # Subscribers: bookkeeping columns deliberately excluded
        conn.executemany(
            """INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, support_calls_30d,
             autopay, signup_date, cancellation_reason,
             retention_offer_declined, churned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    r.subscriber_id, r.name, r.phone, r.city, r.plan_id,
                    r.contract, int(r.tenure_months),
                    float(r.monthly_charges_inr), int(r.support_calls_30d),
                    1 if r.autopay == "Yes" else 0,
                    r.signup_date or None,
                    r.cancellation_reason or None,
                    int(r.retention_offer_declined), int(r.churned)
                )
                for r in subscribers.itertuples(index=False)
            ]
        )

        # Agents
        conn.executemany(
            """INSERT INTO agents
            (agent_id, agent_name, city, hours_before, hours_after)
            VALUES (?, ?, ?, ?, ?)""",
            [
                (r.agent_id, r.agent_name, r.city,
                 float(r.hours_before), float(r.hours_after))
                for r in agents.itertuples(index=False)
            ]
        )

        # Tickets: resolution_hours may be NULL for open tickets
        conn.executemany(
            """INSERT INTO tickets
            (ticket_id, subscriber_id, created_at, category, channel,
             priority, city, agent_id, resolution_hours, text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    r.ticket_id, r.subscriber_id, r.created_at,
                    r.category, r.channel, r.priority, r.city,
                    r.agent_id,
                    float(r.resolution_hours) if r.resolution_hours else None,
                    r.text
                )
                for r in tickets.itertuples(index=False)
            ]
        )

        # Monthly usage
        conn.executemany(
            """INSERT INTO monthly_usage
            (subscriber_id, month, data_gb)
            VALUES (?, ?, ?)""",
            [
                (r.subscriber_id, r.month, float(r.data_gb))
                for r in usage.itertuples(index=False)
            ]
        )

        conn.commit()

        # Save database row counts
        table_names = [
            "plans", "subscribers", "agents", "tickets", "monthly_usage"
        ]

        counts = []
        for table in table_names:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            counts.append({"table": table, "rows": count})

        pd.DataFrame(counts).to_csv(
            "outputs/db_counts.csv", index=False
        )

        print("DATABASE BUILD COMPLETED")
        print(pd.DataFrame(counts).to_string(index=False))

    finally:
        conn.close()


if __name__ == "__main__":
    main()


def run_constraint_tests():
    import sqlite3
    import pandas as pd

    conn = sqlite3.connect("data/care.db")
    conn.execute("PRAGMA foreign_keys = ON")

    results = []

    existing = conn.execute("""
        SELECT subscriber_id, name, phone, city, plan_id, contract,
               tenure_months, monthly_charges_inr, support_calls_30d,
               autopay, signup_date, cancellation_reason,
               retention_offer_declined, churned
        FROM subscribers
        WHERE subscriber_id = 'S0001'
    """).fetchone()

    def subscriber_values(subscriber_id, name, phone, plan_id="P01"):
        return (
            subscriber_id, name, str(phone), "Delhi", plan_id,
            "month-to-month", 12, 499.0, 0, 0,
            "2026-01-01", None, 0, 0
        )

    subscriber_sql = """
        INSERT INTO subscribers
        (subscriber_id, name, phone, city, plan_id, contract,
         tenure_months, monthly_charges_inr, support_calls_30d,
         autopay, signup_date, cancellation_reason,
         retention_offer_declined, churned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    def run_failure_test(test_name, operation):
        conn.execute("SAVEPOINT test_savepoint")
        try:
            operation()
            results.append({
                "test": test_name,
                "raised": False,
                "message": "No error raised"
            })
        except sqlite3.IntegrityError as e:
            results.append({
                "test": test_name,
                "raised": True,
                "message": str(e)
            })
        finally:
            conn.execute("ROLLBACK TO test_savepoint")
            conn.execute("RELEASE test_savepoint")

    # 1. Unknown plan foreign key
    run_failure_test(
        "fk_unknown_plan",
        lambda: conn.execute(
            subscriber_sql,
            subscriber_values("STEST_FK", "Test User", 9999999901, "P99")
        )
    )

    # 2. Duplicate primary key
    run_failure_test(
        "pk_duplicate",
        lambda: conn.execute(
            subscriber_sql,
            existing[:2] + ("9999999999",) + existing[3:]
        )
    )

    # 3. Duplicate phone number
    existing_phone = existing[2]
    run_failure_test(
        "unique_phone",
        lambda: conn.execute(
            subscriber_sql,
            subscriber_values("STEST_PHONE", "Test User", existing_phone)
        )
    )

    # 4. NULL name
    run_failure_test(
        "not_null_name",
        lambda: conn.execute(
            subscriber_sql,
            subscriber_values("STEST_NULL", None, 9999999902)
        )
    )

    # 5. Unknown subscriber foreign key in tickets
    run_failure_test(
        "fk_unknown_subscriber",
        lambda: conn.execute("""
            INSERT INTO tickets
            (ticket_id, subscriber_id, created_at, category, channel,
             priority, city, agent_id, resolution_hours, text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            "TSTEST001", "S9999", "2026-12-20 10:00:00",
            "billing", "call", "High", "Delhi", "A01", 2.5,
            "Constraint test"
        ))
    )

    # 6. Check default country and support_calls_30d
    conn.execute("SAVEPOINT defaults_savepoint")
    conn.execute("""
        INSERT INTO subscribers
        (subscriber_id, name, phone, city, plan_id, contract,
         tenure_months, monthly_charges_inr, autopay, signup_date,
         cancellation_reason, retention_offer_declined, churned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        "STEST_DEFAULT", "Default Test", "9999999903",
        "Delhi", "P01", "month-to-month", 12, 499.0,
        0, "2026-01-01", None, 0, 0
    ))

    default_values = conn.execute("""
        SELECT country, support_calls_30d
        FROM subscribers
        WHERE subscriber_id = 'STEST_DEFAULT'
    """).fetchone()

    results.append({
        "test": "defaults",
        "raised": False,
        "message": (
            f"country={default_values[0]};"
            f"support_calls_30d={default_values[1]}"
        )
    })

    conn.execute("ROLLBACK TO defaults_savepoint")
    conn.execute("RELEASE defaults_savepoint")

    pd.DataFrame(results).to_csv(
        "outputs/constraint_tests.csv", index=False
    )

    conn.close()

    print("CONSTRAINT TESTS COMPLETED")
    print(pd.DataFrame(results).to_string(index=False))


run_constraint_tests()
