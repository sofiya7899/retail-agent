import sqlite3
from contextlib import closing
from datetime import date
from unittest.mock import Mock

import pytest

from retail_agent.data.bigquery import BigQueryWarehouse
from retail_agent.data.offline import SQLiteWarehouse
from retail_agent.data.warehouse import CompiledQuery, WarehouseError

QUERY = CompiledQuery(
    "SELECT DATE_TRUNC(DATE(@day), MONTH) AS period, SAFE_DIVIDE(5, @n) AS ratio "
    "FROM `bigquery-public-data.thelook_ecommerce.products` WHERE category IN UNNEST(@scope)",
    {"day": date(2026, 11, 12), "n": 2, "scope": ["Jeans", "Shorts"]},
)


def test_sqlite_uses_parameters() -> None:
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("CREATE TABLE products(category); INSERT INTO products VALUES ('Jeans'),('A');")
        assert SQLiteWarehouse(db).run(QUERY).rows == [{"period": "2026-11-01", "ratio": 2.5}]


@pytest.mark.parametrize("estimate", [None, 101])
def test_no_execution_without_affordable_estimate(estimate: int | None) -> None:
    client = Mock()
    client.query.return_value.total_bytes_processed = estimate
    with pytest.raises(WarehouseError, match="too_expensive"):
        BigQueryWarehouse("example", 100, client=client).run(QUERY)
    assert client.query.call_count == 1
    assert client.query.call_args.kwargs["job_config"].dry_run


def test_billing_cap_and_parameter_types() -> None:
    client = Mock()
    client.query.return_value.total_bytes_processed = 50
    client.query.return_value.result.return_value = [{"ratio": 2.5}]
    result = BigQueryWarehouse("example", 100, client=client).run(QUERY)
    assert result.rows[0]["ratio"] == 2.5
    assert result.bytes_processed == 50
    preflight, actual = client.query.call_args_list
    assert preflight.args == actual.args == (QUERY.sql,)
    config = actual.kwargs["job_config"]
    assert config.maximum_bytes_billed == 100
    assert not config.dry_run
    assert [p.to_api_repr()["parameterType"]["type"] for p in config.query_parameters] == [
        "DATE", "INT64", "ARRAY"
    ]


def test_provider_message_is_private() -> None:
    client = Mock()
    client.query.side_effect = RuntimeError("private info")
    with pytest.raises(WarehouseError, match="^warehouse_error$"):
        BigQueryWarehouse("example", 100, client=client).run(QUERY)
