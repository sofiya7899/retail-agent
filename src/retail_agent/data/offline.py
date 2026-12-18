"""SQLite execution of compiler output against caller-provided synthetic tables."""

import hashlib
import json
import re
import sqlite3
from datetime import date, timedelta
from typing import Any

from .warehouse import CompiledQuery, QueryResult, WarehouseError


def _trunc(value: str, unit: str) -> str:
    day = date.fromisoformat(value[:10])
    match unit.upper():
        case "WEEK(MONDAY)" | "ISOWEEK":
            day -= timedelta(days=day.weekday())
        case "WEEK":
            day -= timedelta(days=(day.weekday() + 1) % 7)
        case "MONTH":
            day = day.replace(day=1)
        case "QUARTER":
            day = day.replace(month=1 + (day.month - 1) // 3 * 3, day=1)
        case "YEAR":
            day = day.replace(month=1, day=1)
        case "DAY":
            pass
        case _:
            raise ValueError(unit)
    return day.isoformat()


def _diff(end: str, start: str, unit: str) -> int:
    left, right = date.fromisoformat(end[:10]), date.fromisoformat(start[:10])
    if unit == "DAY":
        return (left - right).days
    if unit == "MONTH":
        return (left.year - right.year) * 12 + left.month - right.month
    if unit == "YEAR":
        return left.year - right.year
    raise ValueError(unit)


def _adapt(query: CompiledQuery) -> tuple[str, dict[str, Any]]:
    sql = query.sql.replace("bigquery-public-data.thelook_ecommerce.", "")
    if "UNNEST(@periods) AS period" in sql:
        for unit, modifier in (("WEEK", "+7 days"), ("MONTH", "+1 month"), ("QUARTER", "+3 months")):
            sql = sql.replace(f"DATE_ADD(period, INTERVAL 1 {unit})", f"DATE(value, '{modifier}')")
        sql = sql.replace("UNNEST(@periods) AS period", "json_each(@periods)")
        sql = sql.replace("period, DATE(value,", "value AS period, DATE(value,")
    sql = sql.replace(" AS STRING)", " AS TEXT)").replace("COUNTIF(", "SUM(")
    sql = re.sub(r",\s*(WEEK\(MONDAY\)|ISOWEEK|WEEK|MONTH|QUARTER|YEAR|DAY)\s*\)",
                 r", '\1')", sql)
    params: dict[str, Any] = {}
    for key, value in query.params.items():
        if key == "periods":
            params[key] = json.dumps(value, default=str)
        elif isinstance(value, (tuple, list)):
            names = [f"{key}_{i}" for i in range(len(value))]
            sql = sql.replace(f"UNNEST(@{key})", "(" + ", ".join("@" + n for n in names) + ")")
            params.update(zip(names, value, strict=True))
        else:
            params[key] = value.isoformat() if isinstance(value, date) else value
    return sql, params


class SQLiteWarehouse:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.db = connection
        self.db.row_factory = sqlite3.Row
        function = self.db.create_function
        function("IF", 3, lambda cond, a, b: a if cond else b)
        function("SAFE_DIVIDE", 2, lambda a, b: a / b if b and a is not None else None)
        function("CONCAT", -1, lambda *args: "".join(map(str, args)))
        function("SHA256", 1, lambda text: hashlib.sha256(text.encode()).digest())
        function("TO_HEX", 1, lambda raw: raw.hex())
        function("DATE_TRUNC", 2, _trunc)
        function("DATE_DIFF", 3, _diff)
        function("GREATEST", -1, max)
        function("LEAST", -1, min)

    def run(self, query: CompiledQuery) -> QueryResult:
        try:
            sql, params = _adapt(query)
            return QueryResult([dict(row) for row in self.db.execute(sql, params)])
        except sqlite3.Error:
            raise WarehouseError() from None
