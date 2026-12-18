"""Attribute A minus B in metric units. Each mix dimension is a separate attribution."""

from collections.abc import Callable
from math import fsum, isclose, isfinite, log, log1p

from retail_agent.semantic.plans import DriverQuery, Filter, MetricQuery, PlanError, TimeRange

type Query = Callable[[MetricQuery], list[dict]]
type Sales = dict[str, float]
type Groups = dict[str | None, Sales]

_BASE = ["revenue", "orders", "items_sold", "customers"]
_FACTORS = {
    "revenue": ("customers", "orders_per_customer", "items_per_order", "avg_item_price"),
    "spend_per_customer": ("orders_per_customer", "items_per_order", "avg_item_price"),
    "aov": ("items_per_order", "avg_item_price"),
}


def _plan(plan: DriverQuery, side: str) -> MetricQuery:
    filters = list(plan.filters)
    period = plan.period_a or TimeRange()
    if plan.compare == "segments":
        segment = plan.segment_a if side == "a" else plan.segment_b
        if not (plan.segment_dimension and segment):
            raise PlanError("invalid_arguments", "Specify a dimension and both segments.")
        filters.append(Filter(dimension=plan.segment_dimension, value=segment))
    else:
        if not (plan.period_a and plan.period_b):
            raise PlanError("invalid_arguments", "Specify both comparison periods.")
        period = plan.period_a if side == "a" else plan.period_b
    return MetricQuery(metrics=_BASE, filters=filters, time_range=period, purpose="driver")


def _sales(row: dict) -> Sales:
    if not row or not row.get("items_sold"):
        raise PlanError(
            "empty_result",
            "No sold items in a comparison group.",
            ["Broaden the time range or remove a filter."],
        )
    if any(row.get(key) is None or not isfinite(row[key]) for key in _BASE):
        raise PlanError("warehouse_error", "Incomplete sales totals.")
    revenue, orders, items, customers = (row[key] for key in _BASE)
    if not 0 < customers <= orders <= items:
        raise PlanError("warehouse_error", "Inconsistent sales counts.")
    return {
        "revenue": float(revenue),
        "orders": int(orders),
        "items_sold": int(items),
        "customers": int(customers),
        "orders_per_customer": orders / customers,
        "items_per_order": items / orders,
        "avg_item_price": float(revenue) / items,
        "aov": float(revenue) / orders,
        "spend_per_customer": float(revenue) / customers,
    }


def _total(rows: list[dict]) -> Sales:
    if len(rows) > 1:
        raise PlanError("warehouse_error", "Expected one aggregate per comparison group.")
    return _sales(rows[0] if rows else {})


def _log_ratio(x: float, y: float) -> float:
    # Preserve small changes without rounding an extreme decline to log(0).
    return log1p((x - y) / y) if abs(x - y) < y / 2 else log(x) - log(y)


def _decompose(a: Sales, b: Sales, metric: str) -> dict:
    """Logarithmic mean times each factor's log change, including the zero-gap limit."""
    x, y = a[metric], b[metric]
    keys = _FACTORS[metric]
    if min(x, y) <= 0:
        # Logs are undefined. Split each product by Δ(uv) = Δu mean(v) + mean(u) Δv.
        effects = {}
        multiplier = 1.0
        for key in keys:
            x, y = (x / a[key], y / b[key]) if key != "avg_item_price" else (1, 1)
            effects[key] = multiplier * (a[key] - b[key]) * (x + y) / 2
            multiplier *= (a[key] + b[key]) / 2
        return {"method": "midpoint", "contributions": effects}

    mean = x if x == y else (x - y) / _log_ratio(x, y)
    effects = {k: mean * _log_ratio(a[k], b[k]) for k in keys}
    return {"method": "log_mean", "contributions": effects}


def _groups(query: Query, plan: MetricQuery, dimension: str) -> Groups:
    rows = query(plan.model_copy(update={"dimensions": [dimension]}))
    if len(rows) > plan.limit:
        return {}  # A partial breakdown cannot explain a complete total.
    groups = {}
    for row in rows:
        if row.get("items_sold"):
            value = row[dimension]
            groups[None if value is None else str(value)] = _sales(row)
    return groups


def _matches(groups: Groups, total: Sales, key: str) -> bool:
    return isclose(fsum(row[key] for row in groups.values()), total[key], abs_tol=1e-8)


def _group_effect(
    a: Sales,
    b: Sales,
    left: Sales | None,
    right: Sales | None,
    weight: str,
    scale: float,
) -> dict:
    wa = left[weight] / a[weight] if left else 0
    wb = right[weight] / b[weight] if right else 0
    # Entry/exit has no observed rate change. Attribute the full difference to mix.
    ra = left["revenue"] / left[weight] if left else None
    rb = right["revenue"] / right[weight] if right else None
    if ra is not None and rb is not None:
        midpoint, delta = (ra + rb) / 2, ra - rb
    else:
        midpoint, delta = ra if rb is None else rb, 0
    return {
        "share_a": wa,
        "share_b": wb,
        "rate_a": ra,
        "rate_b": rb,
        "mix_effect": scale * (wa - wb) * midpoint,
        "rate_effect": scale * (wa + wb) / 2 * delta,
    }


def _mix(metric: str, a: Sales, b: Sales, left: Groups, right: Groups) -> dict:
    """metric = volume × sum(share × rate). Use item shares for overlapping groups."""
    pairs = ((left, a), (right, b))
    if not all(_matches(g, t, k) for g, t in pairs for k in ("items_sold", "revenue")):
        return {"unavailable": "Grouped totals do not reconcile. Try fewer groups."}

    denominator = {"spend_per_customer": "customers", "aov": "orders"}.get(metric)
    weight = denominator or "items_sold"
    if not all(_matches(g, t, weight) for g, t in pairs):
        weight = "items_sold"  # Distinct buyers/orders cannot be added across product groups.
    va = a[weight] / a[denominator] if denominator else a[weight]
    vb = b[weight] / b[denominator] if denominator else b[weight]
    volume_effect = (va - vb) * (a["revenue"] / a[weight] + b["revenue"] / b[weight]) / 2
    groups = [
        {
            "group": label,
            **_group_effect(a, b, left.get(label), right.get(label), weight, (va + vb) / 2),
        }
        for label in dict.fromkeys([*left, *right])
    ]
    groups.sort(key=lambda g: abs(g["mix_effect"]) + abs(g["rate_effect"]), reverse=True)
    return {
        "share_basis": weight,
        "rate_basis": f"revenue/{weight}",
        "volume_basis": f"{weight}/{denominator}" if denominator else weight,
        "volume_a": va,
        "volume_b": vb,
        "volume_effect": volume_effect,
        "mix_effect": fsum(g["mix_effect"] for g in groups),
        "rate_effect": fsum(g["rate_effect"] for g in groups),
        "group_count": len(groups),
        "leading_groups": groups[:5],
    }


def explain(plan: DriverQuery, query: Query) -> dict:
    """Run scoped aggregate queries and decompose their difference without raw rows."""
    qa, qb = _plan(plan, "a"), _plan(plan, "b")
    a = _total(query(qa))
    b = _total(query(qb))
    mix = {}
    for dimension in plan.mix_dimensions:
        left = _groups(query, qa, dimension)
        right = _groups(query, qb, dimension) if left else {}
        mix[dimension] = _mix(plan.metric, a, b, left, right)
    gap = a[plan.metric] - b[plan.metric]
    base = b[plan.metric]
    effects = _decompose(a, b, plan.metric)
    shares = {key: 100 * value / gap if gap else None
              for key, value in effects["contributions"].items()}
    return {
        "metric": plan.metric,
        "compare": plan.compare,
        "segment_dimension": plan.segment_dimension,
        "a": {
            **a,
            "segment": plan.segment_a,
            "period": qa.time_range.model_dump(mode="json", exclude_none=True),
        },
        "b": {
            **b,
            "segment": plan.segment_b,
            "period": qb.time_range.model_dump(mode="json", exclude_none=True),
        },
        "currency": "USD",
        "gap": gap,
        "gap_pct_of_b": 100 * gap / abs(base) if base else None,
        **effects,
        "share_of_gap_pct": shares,
        "mix": mix,
    }
