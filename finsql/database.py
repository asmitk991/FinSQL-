"""Synthetic transaction database and constrained read-only query execution."""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    transaction_date TEXT NOT NULL,
    merchant TEXT NOT NULL,
    category TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0),
    transaction_type TEXT NOT NULL CHECK (transaction_type IN ('debit', 'credit')),
    payment_method TEXT NOT NULL
)
"""
COLUMNS = ["transaction_id", "user_id", "transaction_date", "merchant", "category", "amount", "transaction_type", "payment_method"]

MERCHANTS = {
    "Groceries": [("Whole Foods", 18, 150), ("Trader Joe's", 12, 95), ("Walmart", 15, 180), ("Costco", 35, 260)],
    "Dining": [("Starbucks", 3, 18), ("Chipotle", 10, 28), ("Local Bistro", 22, 110), ("DoorDash", 15, 75)],
    "Transportation": [("Uber", 8, 55), ("Lyft", 8, 50), ("Shell", 25, 100), ("Metro Transit", 2, 18)],
    "Shopping": [("Amazon", 12, 190), ("Target", 12, 135), ("Best Buy", 30, 500), ("IKEA", 25, 320)],
    "Utilities": [("City Electric", 45, 170), ("Comcast", 50, 125), ("Verizon", 35, 110)],
    "Entertainment": [("Netflix", 8, 25), ("Spotify", 5, 17), ("AMC Theatres", 15, 65)],
    "Healthcare": [("CVS Pharmacy", 6, 65), ("City Clinic", 35, 240)],
    "Travel": [("Delta Airlines", 90, 650), ("Marriott", 85, 450)],
    "Income": [("Acme Payroll", 1800, 4200), ("Interest Payment", 2, 40), ("Freelance Client", 250, 1800)],
}
PAYMENT_METHODS = ["credit_card", "debit_card", "bank_transfer", "mobile_wallet"]


def seed_database(db_path: str | Path, *, rows: int = 800, seed: int = 20250308) -> Path:
    """Create a reproducible synthetic database. Existing populated databases are preserved."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(SCHEMA_SQL)
        count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        if count == 0:
            rng = random.Random(seed)
            start = date(2024, 1, 1)
            end = date(2025, 12, 31)
            span = (end - start).days
            cats = list(MERCHANTS)
            weights = [20, 18, 13, 14, 8, 7, 6, 5, 9]
            batch = []
            for tid in range(1, rows + 1):
                category = rng.choices(cats, weights=weights, k=1)[0]
                merchant, low, high = rng.choice(MERCHANTS[category])
                trans_type = "credit" if category == "Income" else "debit"
                batch.append((tid, rng.randint(1001, 1060), (start + timedelta(days=rng.randint(0, span))).isoformat(), merchant, category, round(rng.uniform(low, high), 2), trans_type, rng.choice(PAYMENT_METHODS)))
            conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", batch)
            conn.commit()
    return path


def get_schema(db_path: str | Path) -> str:
    with sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True) as conn:
        rows = conn.execute("PRAGMA table_info(transactions)").fetchall()
    return "transactions(" + ", ".join(f"{r[1]} {r[2]}" for r in rows) + ")"


def query_read_only(db_path: str | Path, sql: str, *, timeout_seconds: float = 3.0, max_rows: int = 1000) -> pd.DataFrame:
    """Run SQL against the one allowed table with SQLite read-only and runtime limits."""
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout_seconds)
    try:
        conn.execute("PRAGMA query_only = ON")
        deadline_checks = max(1, int(timeout_seconds * 1000 / 5))
        remaining = [deadline_checks]
        def progress() -> int:
            remaining[0] -= 1
            return int(remaining[0] <= 0)
        conn.set_progress_handler(progress, 1000)
        def authorize(action: int, arg1: str | None, arg2: str | None, db: str, trigger: str | None) -> int:
            if action in (sqlite3.SQLITE_READ,):
                if arg1 == "transactions": return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION): return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        conn.set_authorizer(authorize)
        cur = conn.execute(sql)
        columns = [item[0] for item in cur.description or []]
        records = cur.fetchmany(max_rows + 1)
        if len(records) > max_rows:
            raise ValueError(f"Query returned more than the {max_rows:,}-row display limit. Add a filter or aggregation.")
        return pd.DataFrame.from_records(records, columns=columns)
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            raise TimeoutError(f"Query exceeded the {timeout_seconds:g}-second execution limit.") from exc
        raise
    finally:
        conn.close()
