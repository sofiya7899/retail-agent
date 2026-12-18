from datetime import date

import pytest
from pydantic import ValidationError

from retail_agent.identity import User
from retail_agent.semantic.plans import (
    DriverQuery,
    Filter,
    MetricQuery,
    PlanError,
    RetentionQuery,
    TimeRange,
)
from retail_agent.semantic.validate import (
    comparison_period,
    completed_periods,
    resolve_period,
    validate_plan,
)

USER = User(user_id="alice", categories=("Jeans",))
AS_OF = date(2026, 12, 18)


@pytest.mark.parametrize(("preset", "start", "end"), [
    ("last_week", "2026-12-07", "2026-12-13"),
    ("last_month", "2026-11-01", "2026-11-30"),
    ("last_6_months", "2026-06-01", "2026-11-30"),
    ("last_12_months", "2025-12-01", "2026-11-30"),
    ("last_quarter", "2026-07-01", "2026-09-30"),
    ("this_year", "2026-01-01", "2026-12-18"),
])
def test_presets(preset: str, start: str, end: str) -> None:
    result = resolve_period(TimeRange(preset=preset), AS_OF)
    assert result == (date.fromisoformat(start), date.fromisoformat(end))


def test_calendar_month_and_leap_year_baselines() -> None:
    window = TimeRange(preset="last_month")
    assert comparison_period(window, "previous_period", AS_OF) == (
        date(2026, 10, 1), date(2026, 10, 31)
    )
    assert comparison_period(window, "same_period_last_year", date(2025, 3, 5)) == (
        date(2024, 2, 1), date(2024, 2, 29)
    )


def test_retention_omits_partial_periods_on_both_boundaries() -> None:
    window = TimeRange(preset="custom", start=date(2026, 10, 12), end=AS_OF)
    assert completed_periods(window, "month", AS_OF) == [(date(2026, 11, 1), date(2026, 11, 30))]


@pytest.mark.parametrize(("options", "code", "hint"), [
    ({"metrics": ["revenew"]}, "unknown_metric", "revenue"),
    ({"dimensions": ["customer_stat"]}, "unknown_dimension", "customer_state"),
    ({"filters": [Filter(dimension="customer_state", value="Califonia")]},
     "invalid_filter_value", "California"),
    ({"filters": [Filter(dimension="order_status", value="Returnd")]},
     "invalid_filter_value", "Returned"),
    ({"filters": [Filter(dimension="product_category", value="Shorts")]},
     "invalid_filter_value", "Jeans"),
    ({"purpose": "trend"}, "missing_grain_for_trend", "month"),
    ({"order_by": "hidden_column"}, "invalid_arguments", "revenue"),
    ({"time_range": {"preset": "custom", "start": "2018-01-01", "end": "2018-12-31"}},
     "period_out_of_range", "last_month"),
])
def test_validation_returns_public_hints(options: dict, code: str, hint: str) -> None:
    query = MetricQuery.model_validate({"metrics": ["revenue"], **options})
    with pytest.raises(PlanError) as error:
        validate_plan(query, USER, AS_OF)
    assert error.value.code == code
    assert hint in error.value.suggestions


@pytest.mark.parametrize("plan", [
    MetricQuery(metrics=["orders"], dimensions=["customer", "customer_city"]),
    MetricQuery(metrics=["revenue"], dimensions=["customer", "product"], time_grain="day"),
    MetricQuery(metrics=["revenue"], dimensions=["customer"], time_grain="day"),
    MetricQuery(metrics=["orders"], dimensions=["customer", "order_status"]),
    MetricQuery(metrics=["orders"], dimensions=["customer"],
                time_range=TimeRange(preset="custom", start=AS_OF, end=AS_OF)),
    MetricQuery(metrics=["orders"], dimensions=["customer"],
                filters=[Filter(dimension="product", value="Blue Jeans")]),
    MetricQuery(metrics=["orders"], dimensions=["customer"],
                filters=[Filter(dimension="order_week", value="2026-11-09")]),
    MetricQuery(metrics=["orders"], dimensions=["customer"],
                filters=[Filter(dimension="customer_gender", value="F")]),
    MetricQuery(metrics=["orders"], filters=[Filter(dimension="customer", value="123")]),
    MetricQuery(metrics=["orders"], filters=[Filter(dimension="brand", op="in", value="Blue")]),
    MetricQuery(metrics=["orders"], dimensions=["brand", "brand"]),
    DriverQuery(metric="aov", compare="periods", period_a=TimeRange()),
    DriverQuery(metric="revenue", segment_dimension="customer", segment_a="A", segment_b="B"),
    RetentionQuery(segment_by="customer"),
])
def test_reject_invalid_combinations(plan: MetricQuery | DriverQuery | RetentionQuery) -> None:
    with pytest.raises(PlanError) as error:
        validate_plan(plan, USER, AS_OF)
    assert error.value.code == "invalid_arguments"


def test_reject_large_or_unexpected_inputs() -> None:
    with pytest.raises(ValidationError):
        MetricQuery.model_validate({"metrics": ["orders"], "sql": "unexpected"})
    with pytest.raises(ValidationError):
        MetricQuery(metrics=["orders"], limit=101)
    with pytest.raises(PlanError) as error:
        validate_plan(MetricQuery(metrics=["orders"] * 9), USER, AS_OF)
    assert error.value.code == "too_many_members"
