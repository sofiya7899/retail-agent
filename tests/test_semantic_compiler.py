"""Parse the compiler output as GoogleSQL and execute that same output on synthetic rows."""

import re
from datetime import date

import pytest
import sqlglot
from sqlglot import exp

from retail_agent.data.offline import SQLiteWarehouse
from retail_agent.data.warehouse import CompiledQuery
from retail_agent.identity import User
from retail_agent.semantic.catalog import DIMENSIONS, METRICS
from retail_agent.semantic.compiler import compile_metric, compile_retention
from retail_agent.semantic.plans import Filter, MetricQuery, PlanError, RetentionQuery, TimeRange

ALICE = User(user_id="alice", categories=("Jeans",))
EXEC = User(user_id="exec", categories=("*",))
AS_OF = date(2026, 12, 18)
SALT = "private-test-salt"
NOVEMBER = TimeRange(preset="last_month")


def _check_query(query: CompiledQuery, user: User = ALICE) -> None:
    statement, = sqlglot.parse(query.sql, read="bigquery")
    assert isinstance(statement, exp.Select)
    for table in statement.find_all(exp.Table):
        if table.db:
            assert table.catalog == "bigquery-public-data"
            assert table.db == "thelook_ecommerce"
            assert table.name in {"order_items", "orders", "products", "users"}
    assert query.sql.count("p.category IN UNNEST(@allowed_categories)") == 1
    assert query.params["allowed_categories"] == user.categories
    assert query.params["unrestricted"] == user.unrestricted
    assert set(re.findall(r"@(\w+)", query.sql)) == query.params.keys()
    assert "Jeans" not in query.sql and SALT not in query.sql


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("metrics", [list(METRICS)[:8], list(METRICS)[8:]])
def test_all_metrics_cross_all_dimensions(
    warehouse: SQLiteWarehouse, dimension: str, metrics: list[str]
) -> None:
    query = compile_metric(MetricQuery(metrics=metrics, dimensions=[dimension]), ALICE, AS_OF, SALT)
    _check_query(query)
    rows = warehouse.run(query).rows
    assert rows and set(rows[0]) == {dimension, *metrics}


def test_only_join_required_tables(warehouse: SQLiteWarehouse) -> None:
    query = compile_metric(MetricQuery(metrics=["revenue"]), ALICE, AS_OF, SALT)
    assert ".orders`" not in query.sql and ".users`" not in query.sql
    plan = MetricQuery(metrics=["orders"], dimensions=["customer_country"], filters=[
        Filter(dimension="order_status", value="Complete"),
        Filter(dimension="customer_state", op="in", value=["Texas", "California"]),
        Filter(dimension="order_month", value="2026-11-01"),
    ])
    query = compile_metric(plan, ALICE, AS_OF, SALT)
    _check_query(query)
    assert ".orders`" in query.sql and ".users`" in query.sql
    assert query.params["filter_2"] == date(2026, 11, 1)
    assert "California" not in query.sql and "Complete" not in query.sql
    assert warehouse.run(query).rows == [{"customer_country": "United States", "orders": 22}]


def test_user_text_is_bound_or_rejected(warehouse: SQLiteWarehouse) -> None:
    value = "' OR 1=1 --"
    plan = MetricQuery(metrics=["orders"], filters=[Filter(dimension="brand", value=value)])
    query = compile_metric(plan, ALICE, AS_OF, SALT)
    assert query.params["filter_0"] == value and value not in query.sql
    assert warehouse.run(query).rows == []
    with pytest.raises(PlanError):
        compile_metric(MetricQuery(metrics=["orders"], order_by=value), ALICE, AS_OF, SALT)


def test_pseudonyms_are_salted_inside_the_warehouse(warehouse: SQLiteWarehouse) -> None:
    plan = MetricQuery(metrics=["revenue"], dimensions=["customer"], limit=3)
    with pytest.raises(PlanError):
        compile_metric(plan, ALICE, AS_OF, "")
    rows = warehouse.run(compile_metric(plan, ALICE, AS_OF, SALT)).rows
    other = warehouse.run(compile_metric(plan, ALICE, AS_OF, "different-salt")).rows
    assert len(rows) == plan.limit + 1 and rows != other
    for row in rows:
        assert set(row) == {"customer", "revenue"}
        assert re.fullmatch("CUST-[a-f0-9]{16}", row["customer"])


def test_time_series_comparison_limit_is_per_window(warehouse: SQLiteWarehouse) -> None:
    plan = MetricQuery(
        metrics=["revenue"], time_grain="month", time_range=TimeRange(preset="last_6_months"),
        compare_to="previous_period", limit=2, order_by="-period",
    )
    query = compile_metric(plan, ALICE, AS_OF, SALT)
    _check_query(query)
    rows = warehouse.run(query).rows
    assert [(r["comparison"], r["period"]) for r in rows] == [
        ("current", "2026-11-01"), ("current", "2026-10-01"), ("current", "2026-09-01"),
        ("baseline", "2026-05-01"), ("baseline", "2026-04-01"), ("baseline", "2026-03-01"),
    ]


def test_ranking_threshold_counts_paying_buyers_before_limit_per_window(
    warehouse: SQLiteWarehouse,
) -> None:
    # Keep four November buyers and every return/cancellation. October stays eligible.
    warehouse.db.execute("""
        DELETE FROM order_items WHERE created_at LIKE '2026-11-%' AND status = 'Complete'
            AND user_id NOT IN (7, 8, 9, 10)
    """)
    plan = MetricQuery(metrics=["orders", "revenue"], dimensions=["customer"],
                       time_range=NOVEMBER, compare_to="previous_period", limit=1, order_by="revenue")
    query = compile_metric(plan, ALICE, AS_OF, SALT)
    _check_query(query)
    rows = warehouse.run(query).rows
    assert [r["comparison"] for r in rows] == ["baseline", "baseline"]
    assert all(r["orders"] > 0 and r["revenue"] > 0 for r in rows)


def test_two_items_per_order_are_not_two_purchases(warehouse: SQLiteWarehouse) -> None:
    plan = MetricQuery(
        metrics=["items_sold", "orders", "customers", "avg_item_price", "items_per_order",
                 "repeat_customer_share", "return_rate", "cancel_rate"], time_range=NOVEMBER,
    )
    query = compile_metric(plan, EXEC, AS_OF, SALT)
    _check_query(query, EXEC)
    row, = warehouse.run(query).rows
    assert row["items_sold"] == 44 and row["orders"] == row["customers"] == 22
    assert row["items_per_order"] == 2 and row["repeat_customer_share"] == 0
    assert row["return_rate"] == row["cancel_rate"] == pytest.approx(2 / 26)


def test_first_order_uses_history_inside_scope_before_filters(warehouse: SQLiteWarehouse) -> None:
    # Each buyer bought Shorts a month earlier. Alice cannot see any of those items.
    warehouse.db.execute(
        "UPDATE order_items SET created_at='2024-12-10', order_id=-order_id "
        "WHERE product_id IN (3,4) AND created_at LIKE '2025-01-%'"
    )
    plan = MetricQuery(
        metrics=["new_customers", "repeat_customer_share"], time_grain="month",
        filters=[Filter(dimension="product_category", value="Jeans")],
        time_range=TimeRange(preset="custom", start=date(2025, 1, 1), end=date(2025, 2, 28)),
    )
    alice = warehouse.run(compile_metric(plan, ALICE, AS_OF, SALT)).rows
    assert [r["new_customers"] for r in alice] == [28, 0]
    assert [r["repeat_customer_share"] for r in alice] == [0, 0]
    both = warehouse.run(compile_metric(plan, EXEC, AS_OF, SALT)).rows
    assert [r["new_customers"] for r in both] == [0, 0]
    plan.time_grain = None
    row, = warehouse.run(compile_metric(plan, ALICE, AS_OF, SALT)).rows
    assert row["repeat_customer_share"] == 1


def test_small_groups_do_not_leak_in_metrics_or_bias_retention(warehouse: SQLiteWarehouse) -> None:
    warehouse.db.execute("UPDATE users SET city='Small' WHERE id <= 3")
    query = compile_metric(MetricQuery(metrics=["orders"], dimensions=["customer_city"]),
                           ALICE, AS_OF, SALT)
    assert {r["customer_city"] for r in warehouse.run(query).rows} == {"Austin", "Oakland"}
    plan = RetentionQuery(segment_by="customer_city", time_range=NOVEMBER)
    retention = compile_retention(plan, ALICE, AS_OF, SALT)
    assert warehouse.run(retention).rows == []
    warehouse.db.execute("UPDATE users SET city='Tiny' WHERE id BETWEEN 4 AND 6")
    rows = warehouse.run(retention).rows
    assert {r["segment"] for r in rows} == {"Austin", "Oakland", "(other)"}
    assert sum(r["churned"] for r in rows) == 6 and sum(r["at_risk"] for r in rows) == 28


@pytest.mark.parametrize("grain", ["week", "month", "quarter"])
def test_retention_uses_prior_history_without_raw_ids(warehouse: SQLiteWarehouse, grain: str) -> None:
    plan = RetentionQuery(
        grain=grain, time_range=TimeRange(preset="last_6_months"),
        filters=[Filter(dimension="customer_state", value="California")],
    )
    query = compile_retention(plan, ALICE, AS_OF, SALT)
    _check_query(query)
    rows = warehouse.run(query).rows
    assert rows and all(set(r) == {"segment", "period", "at_risk", "churned"} for r in rows)
    if grain == "month":
        assert rows[-1] == {"period": "2026-11-01", "segment": "all", "at_risk": 14, "churned": 6}


def test_unsold_orders_cannot_pad_a_sales_cohort(warehouse: SQLiteWarehouse) -> None:
    # Five participants but just one buyer. The other four only returned or cancelled.
    warehouse.db.execute("UPDATE users SET city='Sample' WHERE id IN (1, 15, 16, 31, 32)")
    filters = [Filter(dimension="customer_city", value="Sample")]
    for metrics in (["revenue", "customers"], ["revenue", "return_rate"], ["orders"]):
        plan = MetricQuery(metrics=metrics, filters=filters)
        assert warehouse.run(compile_metric(plan, ALICE, AS_OF, SALT)).rows == []

    rates = MetricQuery(metrics=["return_rate", "cancel_rate"], filters=filters)
    rows = warehouse.run(compile_metric(rates, ALICE, AS_OF, SALT)).rows
    assert len(rows) == 1
    assert rows[0]["return_rate"] > 0 and rows[0]["cancel_rate"] > 0
    warehouse.db.execute("UPDATE users SET city='Other' WHERE id=32")
    assert warehouse.run(compile_metric(rates, ALICE, AS_OF, SALT)).rows == []
