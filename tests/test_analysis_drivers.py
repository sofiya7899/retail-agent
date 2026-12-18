"""Small, independently checkable baskets for the driver attribution."""

import json
from datetime import date
from math import log

import pytest

from retail_agent.analysis.drivers import explain
from retail_agent.semantic.plans import DriverQuery, Filter, MetricQuery, PlanError, TimeRange


def sales(revenue: float, customers: int, orders: int, items: int) -> dict:
    return {"revenue": revenue, "customers": customers, "orders": orders, "items_sold": items}


def segment_plan(metric: str, *mix: str) -> DriverQuery:
    return DriverQuery(
        metric=metric,
        segment_dimension="customer_state",
        segment_a="California",
        segment_b="Texas",
        period_a=TimeRange(preset="last_month"),
        filters=[Filter(dimension="customer_gender", value="F")],
        mix_dimensions=list(mix),
    )


@pytest.mark.parametrize(
    "metric,gap",
    [
        ("revenue", 440),
        ("spend_per_customer", 80),
        ("aov", 20),
    ],
)
def test_log_decomposition_and_scoped_requests(metric: str, gap: float) -> None:
    plan = segment_plan(metric)
    seen = []

    def query(q: MetricQuery) -> list[dict]:
        seen.append(q)
        return [sales(600, 5, 15, 30) if len(seen) == 1 else sales(160, 4, 8, 8)]

    result = explain(plan, query)
    assert result["gap"] == gap
    assert result["currency"] == "USD"
    assert result["gap_pct_of_b"] == pytest.approx(100 * gap / result["b"][metric])
    assert sum(result["contributions"].values()) == pytest.approx(gap)
    assert sum(result["share_of_gap_pct"].values()) == pytest.approx(100)
    assert result["method"] == "log_mean"
    assert result["contributions"]["avg_item_price"] == 0
    if metric == "spend_per_customer":
        assert result["contributions"]["orders_per_customer"] == pytest.approx(
            gap * log(3 / 2) / log(120 / 40)
        )
    assert [q.filters[-1].value for q in seen] == ["California", "Texas"]
    assert all(q.filters[:-1] == plan.filters and q.time_range == plan.period_a for q in seen)
    assert all(set(q.metrics) == set(sales(0, 0, 0, 0)) and not q.dimensions for q in seen)
    json.dumps(result, allow_nan=False)


def test_offsetting_factors_have_nonzero_contributions_at_equal_totals() -> None:
    data = iter([[sales(100, 2, 4, 4)], [sales(100, 2, 2, 2)]])
    result = explain(segment_plan("spend_per_customer"), lambda q: next(data))
    assert all(v is None for v in result["share_of_gap_pct"].values())
    effects = result["contributions"]
    assert effects["orders_per_customer"] == pytest.approx(50 * log(2))
    assert effects["avg_item_price"] == pytest.approx(-50 * log(2))
    assert sum(effects.values()) == pytest.approx(0)


def test_zero_prices_use_finite_midpoint_effects_and_periods_preserve_filters() -> None:
    ranges = [TimeRange(preset="last_month"), TimeRange(preset="last_quarter")]
    plan = DriverQuery(metric="revenue", compare="periods", period_a=ranges[0], period_b=ranges[1])
    seen = []

    def query(q: MetricQuery) -> list[dict]:
        seen.append(q.time_range)
        assert not q.filters
        return [sales(100, 2, 4, 10) if len(seen) == 1 else sales(0, 1, 1, 1)]

    result = explain(plan, query)
    assert seen == ranges
    assert result["method"] == "midpoint"
    assert result["gap_pct_of_b"] is None
    assert sum(result["contributions"].values()) == pytest.approx(100)
    json.dumps(result, allow_nan=False)


def test_customer_mix_and_rate_split_with_no_imputed_price_change_on_exit() -> None:
    dimension = "traffic_source"
    data = iter(
        [
            [sales(90, 4, 4, 4)],
            [sales(40, 4, 4, 4)],
            [
                {dimension: "Search", **sales(60, 3, 3, 3)},
                {dimension: "Email", **sales(30, 1, 1, 1)},
            ],
            [{dimension: "Search", **sales(40, 4, 4, 4)}],
        ]
    )
    result = explain(segment_plan("spend_per_customer", dimension), lambda q: next(data))
    mix = result["mix"][dimension]
    assert mix["share_basis"] == "customers"
    assert mix["volume_effect"] == 0
    assert mix["mix_effect"] == pytest.approx(3.75)
    assert mix["rate_effect"] == pytest.approx(8.75)
    assert mix["mix_effect"] + mix["rate_effect"] == result["gap"]
    email = next(g for g in mix["leading_groups"] if g["group"] == "Email")
    assert email["rate_b"] is None and email["rate_effect"] == 0


@pytest.mark.parametrize("metric", ["revenue", "aov", "spend_per_customer"])
def test_overlapping_groups_reconcile_on_item_mix(metric: str) -> None:
    dimension = "product_category"
    data = iter(
        [
            [sales(110, 2, 2, 6)],
            [sales(70, 2, 3, 4)],
            [
                {dimension: "Jeans", **sales(30, 1, 1, 1)},
                {dimension: "Shorts", **sales(80, 2, 2, 5)},
            ],
            [
                {dimension: "Jeans", **sales(50, 2, 2, 2)},
                {dimension: "Shorts", **sales(20, 2, 2, 2)},
            ],
        ]
    )
    requests = []

    def query(q: MetricQuery) -> list[dict]:
        requests.append(q)
        return next(data)

    result = explain(segment_plan(metric, dimension), query)
    assert [q.dimensions for q in requests] == [[], [], [dimension], [dimension]]
    assert [q.filters for q in requests[:2]] == [q.filters for q in requests[2:]]
    mix = result["mix"][dimension]
    assert mix["share_basis"] == "items_sold"
    assert sum(g["share_a"] for g in mix["leading_groups"]) == pytest.approx(1)
    effects = [mix[k] for k in ("volume_effect", "mix_effect", "rate_effect")]
    assert sum(effects) == pytest.approx(result["gap"])


def test_truncated_groups_are_not_reported_as_a_complete_decomposition() -> None:
    dimension = "order_month"

    def query(q: MetricQuery) -> list[dict]:
        if q.dimensions:
            return [{dimension: date(2026, 11, 1), **sales(40, 1, 1, 1)}]
        return [sales(70, 2, 2, 2)]

    result = explain(segment_plan("aov", dimension), query)
    assert "unavailable" in result["mix"][dimension]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "rows,code",
    [
        ([], "empty_result"),
        ([sales(0, 0, 0, 0)], "empty_result"),
        ([sales(float("nan"), 1, 1, 1)], "warehouse_error"),
    ],
)
def test_no_fabricated_evidence(rows: list[dict], code: str) -> None:
    with pytest.raises(PlanError) as error:
        explain(segment_plan("aov"), lambda q: rows)
    assert error.value.code == code


def test_invalid_plan_does_not_run_queries() -> None:
    with pytest.raises(PlanError) as error:
        explain(DriverQuery(metric="revenue"), lambda q: pytest.fail("unexpected query"))
    assert error.value.code == "invalid_arguments"
