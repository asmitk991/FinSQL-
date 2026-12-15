"""Reference query checks and optional measured NL-to-SQL evaluation."""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Callable
import pandas as pd
from .database import query_read_only
from .sql_safety import validate_sql

@dataclass(frozen=True)
class BenchmarkCase:
    question: str
    expected_sql: str
    assertion: Callable[[pd.DataFrame], bool]
    expected_description: str

CASES = [
    BenchmarkCase("How many transactions are in the database?", "SELECT COUNT(*) AS transaction_count FROM transactions", lambda d: int(d.iloc[0,0]) >= 500, "At least 500 rows"),
    BenchmarkCase("Show spending by category, highest first.", "SELECT category, ROUND(SUM(amount), 2) AS total FROM transactions WHERE transaction_type = 'debit' GROUP BY category ORDER BY total DESC", lambda d: len(d) > 0 and d.total.is_monotonic_decreasing, "Non-empty descending category totals"),
    BenchmarkCase("What is the average transaction amount?", "SELECT ROUND(AVG(amount), 2) AS average_amount FROM transactions", lambda d: not d.empty and float(d.iloc[0,0]) > 0, "Positive average"),
    BenchmarkCase("List the five merchants with most transactions.", "SELECT merchant, COUNT(*) AS transaction_count FROM transactions GROUP BY merchant ORDER BY transaction_count DESC LIMIT 5", lambda d: len(d) == 5 and d.transaction_count.is_monotonic_decreasing, "Five merchants in descending order"),
    BenchmarkCase("How many debit and credit transactions are there?", "SELECT transaction_type, COUNT(*) AS transaction_count FROM transactions GROUP BY transaction_type ORDER BY transaction_type", lambda d: set(d.transaction_type) == {"credit", "debit"}, "Both transaction types"),
    BenchmarkCase("What was total debit spending in 2024?", "SELECT ROUND(SUM(amount), 2) AS total FROM transactions WHERE transaction_type = 'debit' AND transaction_date >= '2024-01-01' AND transaction_date < '2025-01-01'", lambda d: not d.empty and float(d.iloc[0,0]) > 0, "Positive 2024 debit total"),
    BenchmarkCase("Which payment methods were used?", "SELECT DISTINCT payment_method FROM transactions ORDER BY payment_method", lambda d: len(d) >= 3 and d.payment_method.is_unique, "At least three unique methods"),
    BenchmarkCase("Show the 10 largest transactions.", "SELECT transaction_id, merchant, amount FROM transactions ORDER BY amount DESC LIMIT 10", lambda d: len(d) == 10 and d.amount.is_monotonic_decreasing, "Ten transactions in descending amount"),
    BenchmarkCase("How much income was credited by category?", "SELECT category, ROUND(SUM(amount), 2) AS total FROM transactions WHERE transaction_type = 'credit' GROUP BY category", lambda d: len(d) > 0 and all(d.category == "Income"), "Credit rows are Income"),
    BenchmarkCase("Show monthly debit totals for 2025.", "SELECT substr(transaction_date, 1, 7) AS month, ROUND(SUM(amount), 2) AS total FROM transactions WHERE transaction_type = 'debit' AND transaction_date >= '2025-01-01' AND transaction_date < '2026-01-01' GROUP BY month ORDER BY month", lambda d: len(d) > 0 and d.month.is_monotonic_increasing and all(d.month.str.startswith("2025-")), "Ordered 2025 months"),
]

def run_reference_benchmark(db_path: str) -> tuple[pd.DataFrame, dict[str, float]]:
    rows = []
    total_latency = 0.0
    for case in CASES:
        start = time.perf_counter()
        valid = success = correct = False
        error = ""
        try:
            sql = validate_sql(case.expected_sql); valid = True
            result = query_read_only(db_path, sql); success = True
            correct = bool(case.assertion(result))
        except Exception as exc:
            error = str(exc)
        latency = (time.perf_counter() - start) * 1000
        total_latency += latency
        rows.append({"Question": case.question, "SQL valid": valid, "Execution success": success, "Assertion passed": correct, "Latency (ms)": round(latency, 2), "Details": error or case.expected_description})
    frame = pd.DataFrame(rows)
    n = len(frame)
    metrics = {"execution_accuracy": float(frame["Assertion passed"].mean()), "valid_sql_rate": float(frame["SQL valid"].mean()), "query_success_rate": float(frame["Execution success"].mean()), "avg_latency_ms": total_latency/n if n else 0.0}
    return frame, metrics

def run_llm_benchmark(db_path: str, provider) -> tuple[pd.DataFrame, dict[str, float]]:
    rows = []
    for case in CASES:
        start = time.perf_counter(); valid = success = correct = False; details = ""
        try:
            candidate = provider.generate_sql(case.question, "transactions(transaction_id INTEGER, user_id INTEGER, transaction_date TEXT, merchant TEXT, category TEXT, amount REAL, transaction_type TEXT, payment_method TEXT)")
            sql = validate_sql(candidate); valid = True
            result = query_read_only(db_path, sql); success = True
            correct = bool(case.assertion(result))
            details = "Assertion passed" if correct else "Returned rows failed expected result assertion"
        except Exception as exc:
            details = str(exc)
        latency = (time.perf_counter()-start)*1000
        rows.append({"Question":case.question,"SQL valid":valid,"Execution success":success,"Assertion passed":correct,"Latency (ms)":round(latency,2),"Details":details})
    frame = pd.DataFrame(rows); n=len(frame)
    return frame, {"execution_accuracy":float(frame["Assertion passed"].mean()),"valid_sql_rate":float(frame["SQL valid"].mean()),"query_success_rate":float(frame["Execution success"].mean()),"avg_latency_ms":float(frame["Latency (ms)"].mean())}
