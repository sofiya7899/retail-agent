"""Small public-schema fixtures for deterministic SQL and end-to-end graph tests."""

import sqlite3
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest

from retail_agent.data.offline import SQLiteWarehouse
from retail_agent.identity import load_user
from retail_agent.storage.reports_repo import ReportsRepo
from retail_agent.tools.analytics import Analytics


def make_warehouse() -> SQLiteWarehouse:
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.executescript("""
        CREATE TABLE orders(order_id, user_id, status, created_at, num_of_item, gender);
        CREATE TABLE order_items(id, order_id, user_id, product_id, status, created_at, sale_price);
        CREATE TABLE products(id, category, department, brand, name, cost, retail_price);
        CREATE TABLE users(id, age, gender, state, country, city, traffic_source, created_at);
    """)
    for p, category in enumerate(("Jeans", "Shorts")):
        for index, brand in enumerate(("Blue", "Amber")):
            db.execute("INSERT INTO products VALUES (?,?,?,?,?,?,?)", (
                p * 2 + index + 1, category, "Men", brand, f"{brand} {category}", 8.0, 40.0,
            ))
    for i in range(32):
        state, city = ("California", "Oakland") if i < 16 else ("Texas", "Austin")
        gender = "F" if i % 2 == 0 else "M"
        source = "Search" if i % 2 == 0 else "Organic"
        db.execute("INSERT INTO users VALUES (?,?,?,?,?,?,?,?)", (
            i + 1, 25 + i % 10, gender, state, "United States", city, source, "2024-01-01",
        ))
        for month in range(23):
            # Six California buyers cross 90 inactive days in November 2026.
            if (i < 6 and month >= 20) or (i == 9 and 16 <= month <= 18):
                continue
            stamp = date(2025 + month // 12, month % 12 + 1, 10 + i % 10).isoformat()
            _order(db, i, month, gender, stamp)
    db.commit()
    return SQLiteWarehouse(db)


def _order(db: sqlite3.Connection, i: int, month: int, gender: str, stamp: str) -> None:
    key = 1000 * (i + 1) + month
    status = {14: "Returned", 15: "Cancelled"}.get(i % 16, "Complete")
    db.execute("INSERT INTO orders VALUES (?,?,?,?,?,?)", (key, i + 1, status, stamp, 2, gender))
    for j in range(2):
        price = float(20 + (i // 16) * 10 + month % 4 + j * 2 + i % 2)
        product = 1 + j * 2 + i % 2
        db.execute("INSERT INTO order_items VALUES (?,?,?,?,?,?,?)", (
            2 * key + j, key, i + 1, product, status, stamp, price,
        ))


@pytest.fixture
def warehouse() -> Iterator[SQLiteWarehouse]:
    backend = make_warehouse()
    try:
        yield backend
    finally:
        backend.db.close()


@pytest.fixture
def analytics(warehouse: SQLiteWarehouse) -> Analytics:
    return Analytics(warehouse, load_user("alice"), date(2026, 12, 18), "private-test-value")


@pytest.fixture
def exec_analytics(warehouse: SQLiteWarehouse) -> Analytics:
    return Analytics(warehouse, load_user("exec"), date(2026, 12, 18), "test")


@pytest.fixture
def reports(tmp_path: Path) -> ReportsRepo:
    return ReportsRepo(tmp_path / "reports.sqlite3", "alice", "conversation")
