"""Compile validated catalog members to parameterized GoogleSQL at item grain."""

from datetime import date

from retail_agent.data.warehouse import CompiledQuery, Params
from retail_agent.identity import User

from .catalog import BUYER_DIMENSIONS
from .plans import Filter, MetricQuery, PlanError, RetentionQuery
from .validate import comparison_period, completed_periods, resolve_period, validate_plan

_MIN_BUYERS = 5
_DATASET = "bigquery-public-data.thelook_ecommerce"
_GRAINS = {"day": "DAY", "week": "WEEK(MONDAY)", "month": "MONTH", "quarter": "QUARTER", "year": "YEAR"}
_TENURE = "DATE_DIFF(DATE(i.created_at), DATE(u.created_at), DAY)"
_DIMENSIONS = {
    "order_month": "DATE_TRUNC(DATE(i.created_at), MONTH)",
    "order_quarter": "DATE_TRUNC(DATE(i.created_at), QUARTER)",
    "order_week": "DATE_TRUNC(DATE(i.created_at), WEEK(MONDAY))",
    "product_category": "p.category",
    "product_department": "p.department",
    "brand": "p.brand",
    "product": "p.name",
    "customer_state": "u.state",
    "customer_country": "u.country",
    "customer_city": "u.city",
    "customer_gender": "u.gender",
    "customer_age_band": (
        "CASE WHEN u.age IS NULL THEN NULL WHEN u.age < 18 THEN '<18' "
        "WHEN u.age < 25 THEN '18-24' WHEN u.age < 35 THEN '25-34' "
        "WHEN u.age < 45 THEN '35-44' WHEN u.age < 55 THEN '45-54' ELSE '55+' END"
    ),
    "traffic_source": "u.traffic_source",
    "order_status": "o.status",
    "customer": (
        "CONCAT('CUST-', SUBSTR(TO_HEX(SHA256(CONCAT(@salt, ':', CAST(i.user_id AS STRING)))), 1, 16))"
    ),
    "customer_tenure_band": (
        f"CASE WHEN u.created_at IS NULL THEN NULL WHEN {_TENURE} < 30 THEN '0-29' "
        f"WHEN {_TENURE} < 90 THEN '30-89' WHEN {_TENURE} < 365 THEN '90-364' ELSE '365+' END"
    ),
}
_REVENUE = "SUM(IF(sold, price, 0))"
_SOLD = "COUNTIF(sold)"
_ORDERS = "COUNT(DISTINCT IF(sold, order_id, NULL))"
_BUYERS = "COUNT(DISTINCT IF(sold, user_id, NULL))"
_MARGIN = "IF(COUNTIF(sold AND cost IS NULL) > 0, NULL, SUM(IF(sold, price - cost, 0)))"
_REPEAT = "COUNT(DISTINCT IF(reordered, user_id, NULL))"
_METRICS = {
    "revenue": _REVENUE,
    "orders": _ORDERS,
    "items_sold": _SOLD,
    "customers": _BUYERS,
    "aov": f"SAFE_DIVIDE({_REVENUE}, {_ORDERS})",
    "orders_per_customer": f"SAFE_DIVIDE({_ORDERS}, {_BUYERS})",
    "spend_per_customer": f"SAFE_DIVIDE({_REVENUE}, {_BUYERS})",
    "items_per_order": f"SAFE_DIVIDE({_SOLD}, {_ORDERS})",
    "avg_item_price": f"SAFE_DIVIDE({_REVENUE}, {_SOLD})",
    "gross_margin": _MARGIN,
    "margin_pct": f"SAFE_DIVIDE(100 * {_MARGIN}, {_REVENUE})",
    "return_rate": "SAFE_DIVIDE(COUNTIF(status = @returned), COUNT(*))",
    "cancel_rate": "SAFE_DIVIDE(COUNTIF(status = @cancelled), COUNT(*))",
    "new_customers": "COUNT(DISTINCT IF(sold AND order_id = first_order, user_id, NULL))",
    "repeat_customer_share": f"SAFE_DIVIDE({_REPEAT}, {_BUYERS})",
}


def _scope(
    fields: set[str], metrics: list[str], user: User, salt: str, params: Params
) -> str:
    """Apply grants before history windows, time bounds and analytical filters."""
    params.update(allowed_categories=user.categories, unrestricted=user.unrestricted,
                  cancelled="Cancelled", returned="Returned")
    if "customer" in fields:
        if not salt.strip():
            raise PlanError("invalid_arguments", "A pseudonym salt is required for rankings.")
        params["salt"] = salt
    sold = "i.status NOT IN (@cancelled, @returned)"
    columns = [
        "i.order_id", "i.user_id", "DATE(i.created_at) AS sold_on", "i.status",
        "i.sale_price AS price", f"{sold} AS sold",
    ]
    if {"gross_margin", "margin_pct"}.intersection(metrics):
        columns.append("p.cost")
    if "new_customers" in metrics:
        columns.append(
            "FIRST_VALUE(i.order_id) OVER (PARTITION BY i.user_id "
            f"ORDER BY IF({sold}, 0, 1), i.created_at, i.order_id) AS first_order"
        )
    columns.extend(f"{_DIMENSIONS[k]} AS {k}" for k in sorted(fields))
    source = [
        f"FROM `{_DATASET}.order_items` AS i",
        f"JOIN `{_DATASET}.products` AS p ON i.product_id = p.id",
    ]
    if fields.intersection(BUYER_DIMENSIONS) or "customer_tenure_band" in fields:
        source.append(f"JOIN `{_DATASET}.users` AS u ON i.user_id = u.id")
    if "order_status" in fields:
        source.append(f"JOIN `{_DATASET}.orders` AS o ON i.order_id = o.order_id")
    return (
        "scoped AS (\n  SELECT " + ", ".join(columns) + "\n  " + "\n  ".join(source)
        + "\n  WHERE (@unrestricted OR p.category IN UNNEST(@allowed_categories))\n)"
    )


def _filters(filters: list[Filter], params: Params) -> list[str]:
    clauses = []
    operators = {"eq": "=", "ne": "!=", "in": "IN", "not_in": "NOT IN"}
    for index, item in enumerate(filters):
        key = f"filter_{index}"
        cast = date.fromisoformat if item.dimension in {"order_week", "order_quarter", "order_month"} else str
        if isinstance(item.value, list):
            params[key] = [cast(value) for value in item.value]
            target = f"UNNEST(@{key})"
        else:
            params[key] = cast(item.value)
            target = f"@{key}"
        clauses.append(f"{item.dimension} {operators[item.op]} {target}")
    return clauses


def _window(plan: MetricQuery, as_of: date, params: Params, groups: list[str]) -> str:
    params["start_date"], params["end_date"] = resolve_period(plan.time_range, as_of)
    columns = ["s.*"]
    source = "scoped AS s"
    conditions = _filters(plan.filters, params)
    if plan.compare_to:
        params["prior_start"], params["prior_end"] = comparison_period(
            plan.time_range, plan.compare_to, as_of
        )
        # Joining both windows also handles overlapping year-over-year ranges.
        source += (
            " JOIN (SELECT 'current' AS comparison, @start_date AS lo, @end_date AS hi"
            " UNION ALL SELECT 'baseline', @prior_start, @prior_end) AS w ON sold_on BETWEEN lo AND hi"
        )
        groups.append("comparison")
        columns.append("w.comparison")
    else:
        conditions.append("sold_on BETWEEN @start_date AND @end_date")
    if plan.time_grain:
        groups.append("period")
        columns.append(f"DATE_TRUNC(sold_on, {_GRAINS[plan.time_grain]}) AS period")
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return f"matched AS (SELECT {', '.join(columns)} FROM {source}{where})"


def _aggregate(plan: MetricQuery, groups: list[str]) -> str:
    source = "matched"
    if "repeat_customer_share" in plan.metrics:
        # Distinct sold orders, not item counts. MIN != MAX works in both dialects.
        over = "OVER (PARTITION BY " + ", ".join(["user_id", *groups]) + ")"
        order = "IF(sold, order_id, NULL)"
        source = f"(SELECT *, MIN({order}) {over} != MAX({order}) {over} AS reordered FROM matched)"
    metrics = [f"{_METRICS[key]} AS {key}" for key in plan.metrics]
    columns = ", ".join([*groups, *metrics])
    group_by = " GROUP BY " + ", ".join(groups) if groups else ""
    if "customer" in groups:
        # Count eligible pseudonyms in each window before limiting the ranking.
        partition = "PARTITION BY comparison" if plan.compare_to else ""
        fields = ", ".join([*groups, *plan.metrics])
        return (
            f"SELECT {fields} FROM (SELECT {columns}, COUNT(*) OVER ({partition}) AS cohort_size"
            f" FROM {source}{group_by} HAVING {_BUYERS} > 0) WHERE cohort_size >= @min_buyers"
        )
    # Cancelled and returned items contribute to rates, but cannot pad a sales cohort.
    rates_only = set(plan.metrics) <= {"return_rate", "cancel_rate"}
    buyers = "COUNT(DISTINCT user_id)" if rates_only else _BUYERS
    return f"SELECT {columns} FROM {source}{group_by} HAVING {buyers} >= @min_buyers"


def _ordered(plan: MetricQuery, groups: list[str], aggregate: str) -> str:
    chronological = next((key for key in groups if key in {
        "period", "order_month", "order_quarter", "order_week"
    }), None)
    sort = plan.order_by or chronological or "-" + plan.metrics[0]
    key = sort.removeprefix("-")
    order = [key + (" DESC" if sort.startswith("-") else " ASC")]
    order.extend(name for name in groups if name not in {key, "comparison"})
    ordering = ", ".join(order)
    if not plan.compare_to:
        return f"{aggregate}\nORDER BY {ordering} LIMIT @row_limit"
    columns = ", ".join([*groups, *plan.metrics])
    return (
        f"SELECT {columns} FROM (\n"
        f"  SELECT *, ROW_NUMBER() OVER (PARTITION BY comparison ORDER BY {ordering}) AS position_no"
        f" FROM ({aggregate})\n)"
        " WHERE position_no <= @row_limit ORDER BY comparison DESC, position_no"
    )


def compile_metric(plan: MetricQuery, user: User, as_of: date, salt: str) -> CompiledQuery:
    validate_plan(plan, user, as_of)
    # One extra row in each window signals a partial result to the tool.
    params: Params = {"row_limit": plan.limit + 1, "min_buyers": _MIN_BUYERS}
    groups = list(plan.dimensions)
    fields = set(groups) | {f.dimension for f in plan.filters}
    scoped = _scope(fields, plan.metrics, user, salt, params)
    matched = _window(plan, as_of, params, groups)
    result = _ordered(plan, groups, _aggregate(plan, groups))
    return CompiledQuery(f"WITH {scoped},\n{matched}\n{result}", params)


def compile_retention(plan: RetentionQuery, user: User, as_of: date, salt: str) -> CompiledQuery:
    """For each opening cohort, count buyers outside the trailing window at the next boundary."""
    validate_plan(plan, user, as_of)
    periods = completed_periods(plan.time_range, plan.grain, as_of)
    params: Params = {
        "periods": [start for start, _ in periods], "days": plan.inactivity_days,
        "row_limit": 5001, "min_buyers": _MIN_BUYERS,
    }
    unit = {"month": "MONTH", "quarter": "QUARTER", "week": "WEEK"}[plan.grain]
    fields = {f.dimension for f in plan.filters}
    segment = "'all'"
    if plan.segment_by:
        fields.add(plan.segment_by)
        segment = f"COALESCE({plan.segment_by}, '(unknown)')"
    scoped = _scope(fields, [], user, salt, params)
    conditions = " AND ".join(["sold", *_filters(plan.filters, params)])
    # Relabel small segments consistently across time. If even their pooled cohort
    # falls below the floor, withhold the series rather than biasing an overall rate.
    sql = f"""WITH {scoped},
calendar AS (
  SELECT period, DATE_ADD(period, INTERVAL 1 {unit}) AS stop FROM UNNEST(@periods) AS period
), cohort AS (
  SELECT period, {segment} AS segment, user_id, MIN(DATE_DIFF(stop, sold_on, DAY)) AS recency
  FROM scoped JOIN calendar ON sold_on < stop AND DATE_DIFF(period, sold_on, DAY) <= @days
  WHERE {conditions}
  GROUP BY period, segment, user_id
  HAVING MIN(sold_on) < period
), counts AS (
  SELECT period, segment, COUNT(*) AS at_risk, COUNTIF(recency > @days) AS churned
  FROM cohort GROUP BY period, segment
), labeled AS (
  SELECT period, at_risk, churned,
    IF(MIN(at_risk) OVER (PARTITION BY segment) < @min_buyers, '(other)', segment) AS label
  FROM counts
), pooled AS (
  SELECT period, label, SUM(at_risk) AS at_risk, SUM(churned) AS churned
  FROM labeled GROUP BY period, label
)
SELECT period, label AS segment, at_risk, churned
FROM (SELECT *, MIN(at_risk) OVER () AS smallest FROM pooled)
WHERE smallest >= @min_buyers ORDER BY period, segment LIMIT @row_limit"""
    return CompiledQuery(sql, params)
