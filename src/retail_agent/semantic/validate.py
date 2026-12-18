"""Validate plans at the compiler boundary. Diagnostics expose only public catalog values."""

from datetime import date
from difflib import get_close_matches

from retail_agent.identity import User

from .catalog import BUYER_DIMENSIONS, CATEGORIES, DIMENSIONS, METRICS, STATES, STATUSES
from .periods import comparison_period, completed_periods, resolve_period
from .plans import DriverQuery, Filter, MetricQuery, PlanError, RetentionQuery

__all__ = ["comparison_period", "completed_periods", "resolve_period", "validate_plan"]

_DATE_FIELDS = {"order_month", "order_quarter", "order_week"}
_VALUES = {
    "customer_state": STATES,
    "order_status": STATUSES,
    "customer_gender": ("F", "M"),
    "customer_age_band": ("<18", "18-24", "25-34", "35-44", "45-54", "55+"),
    "customer_tenure_band": ("0-29", "30-89", "90-364", "365+"),
    "product_department": ("Men", "Women"),
}


def _members(names: list[str], maximum: int, kind: str = "dimension") -> None:
    catalog = METRICS if kind == "metric" else DIMENSIONS
    if len(names) > maximum:
        raise PlanError("too_many_members", f"Use up to {maximum} {kind}s per request.")
    if len(names) != len(set(names)):
        raise PlanError("invalid_arguments", f"List each {kind} once.")
    for name in names:
        if name not in catalog:
            matches = get_close_matches(name, catalog) or list(catalog)[:3]
            raise PlanError(f"unknown_{kind}", f"Choose a catalog {kind}.", matches)


def _check_value(dimension: str, value: str, user: User) -> None:
    choices = _VALUES.get(dimension)
    if dimension == "product_category":
        choices = CATEGORIES if user.unrestricted else user.categories
    if choices and value not in choices:
        hints = get_close_matches(value, choices) or list(choices)[:3]
        raise PlanError("invalid_filter_value", f"Choose a valid {dimension}.", hints)
    if not value.strip() or len(value) > 256:
        raise PlanError("invalid_filter_value", "Use a value of 1–256 characters.")
    if dimension in _DATE_FIELDS:
        try:
            date.fromisoformat(value)
        except ValueError:
            raise PlanError("invalid_filter_value", "Use an ISO date (YYYY-MM-DD).") from None


def _filters(filters: list[Filter], user: User) -> None:
    if len(filters) > 8:
        raise PlanError("too_many_members", "Use up to eight filters.")
    for item in filters:
        _members([item.dimension], 1)
        if item.dimension == "customer":
            raise PlanError("invalid_arguments", "Customer pseudonyms are for rankings only.")
        if isinstance(item.value, list) != (item.op in {"in", "not_in"}):
            raise PlanError("invalid_arguments", "Use lists for in/not_in and scalars for eq/ne.")
        values = item.value if isinstance(item.value, list) else [item.value]
        if not 1 <= len(values) <= 100:
            raise PlanError("invalid_filter_value", "Provide 1–100 filter values.")
        for value in values:
            _check_value(item.dimension, value, user)


def _metric(plan: MetricQuery, as_of: date) -> None:
    _members(plan.metrics, 8, "metric")
    _members(plan.dimensions, 4)
    windows = [resolve_period(plan.time_range, as_of)]
    if plan.compare_to:
        windows.append(comparison_period(plan.time_range, plan.compare_to, as_of))
    if "customer" in plan.dimensions and (
        len(plan.dimensions) != 1 or plan.time_grain
        or any(f.dimension != "product_category" for f in plan.filters)
        or any((end - start).days + 1 < 7 for start, end in windows)
    ):
        raise PlanError(
            "invalid_arguments",
            "Rank customers alone over at least seven days, with optional category filters.",
            ["Use aggregate metrics for finer detail."],
        )
    fields = [*plan.dimensions, *plan.metrics]
    if plan.time_grain:
        fields.append("period")
    elif plan.purpose == "trend" and not _DATE_FIELDS.intersection(fields):
        raise PlanError("missing_grain_for_trend", "Set time_grain.", ["week", "month", "quarter"])
    if plan.order_by is not None and plan.order_by.removeprefix("-") not in fields:
        raise PlanError("invalid_arguments", "Order by a selected field.", fields)


def _driver(plan: DriverQuery, user: User, as_of: date) -> None:
    _members(plan.mix_dimensions, 3)
    if "customer" in plan.mix_dimensions or plan.segment_dimension == "customer":
        raise PlanError("invalid_arguments", "Choose groups instead of individual buyers.")
    if plan.period_a:
        resolve_period(plan.period_a, as_of)
    dimension, a, b = plan.segment_dimension, plan.segment_a, plan.segment_b
    if plan.compare == "periods":
        if plan.period_a is None or plan.period_b is None:
            raise PlanError("invalid_arguments", "Provide period_a and period_b.")
        if any(value is not None for value in (dimension, a, b)):
            raise PlanError("invalid_arguments", "Use shared filters for period comparisons.")
        resolve_period(plan.period_b, as_of)
        return
    if plan.period_b is not None:
        raise PlanError("invalid_arguments", "Use only period_a for the shared segment window.")
    if not dimension or not a or not b or a == b:
        raise PlanError("invalid_arguments", "Choose a dimension and two different segments.")
    _members([dimension], 1)
    _check_value(dimension, a, user)
    _check_value(dimension, b, user)


def validate_plan(plan: MetricQuery | RetentionQuery | DriverQuery, user: User, as_of: date) -> None:
    _filters(plan.filters, user)
    if isinstance(plan, MetricQuery):
        _metric(plan, as_of)
    elif isinstance(plan, DriverQuery):
        _driver(plan, user, as_of)
    else:
        if plan.segment_by is not None:
            _members([plan.segment_by], 1)
            if plan.segment_by not in BUYER_DIMENSIONS:
                raise PlanError(
                    "invalid_arguments", "Segment retention by a buyer attribute.",
                    list(BUYER_DIMENSIONS),
                )
        if not completed_periods(plan.time_range, plan.grain, as_of):
            raise PlanError("empty_result", "Include a complete period.", ["last_12_months"])
