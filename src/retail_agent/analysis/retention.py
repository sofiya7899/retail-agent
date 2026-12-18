"""Churn rates and changes over contiguous, complete observation periods."""

from datetime import date
from statistics import fmean, pstdev

from retail_agent.semantic.plans import PlanError, RetentionQuery
from retail_agent.semantic.validate import completed_periods

type Counts = tuple[int, int]  # at risk, churned
type Segments = dict[str | None, Counts]

_WINDOW = 6
_MIN_HISTORY = 3
_SPIKE_Z = 2.0


def _cohorts(rows: list[dict], periods: list[str]) -> dict[str, Segments]:
    cohorts = {period: {} for period in periods}
    for row in rows:
        period = str(row["period"])
        if period not in cohorts:
            continue
        segment = row.get("segment", "all")
        risk, churned = row["at_risk"], row["churned"]
        if not 0 <= churned <= risk or segment in cohorts[period]:
            raise PlanError("warehouse_error", "Inconsistent retention counts.")
        if risk:
            cohorts[period][segment] = (risk, churned)
    return cohorts


def _total(groups: Segments) -> Counts:
    return sum(c[0] for c in groups.values()), sum(c[1] for c in groups.values())


def _score(rate: float, history: list[float]) -> dict:
    """Compare with prior rates only. A flat baseline has no defined z-score."""
    mean = fmean(history) if history else None
    std = pstdev(history) if history else None
    z = (rate - mean) / std if len(history) >= _MIN_HISTORY and std else None
    return {
        "baseline_periods": len(history),
        "baseline_mean": mean,
        "change_from_baseline_pp": (rate - mean) * 100 if mean is not None else None,
        "baseline_std": std,
        "z_score": z,
        "spike": z >= _SPIKE_Z if z is not None else None,
    }


def _series(cohorts: dict[str, Segments]) -> list[dict]:
    history: list[float] = []
    series = []
    for period, groups in cohorts.items():
        if not groups:
            history.clear()  # No eligible cohort. Do not silently bridge a missing period.
            continue
        risk, churned = _total(groups)
        rate = churned / risk
        series.append(
            {
                "period": period,
                "at_risk": risk,
                "churned": churned,
                "churn_rate": rate,
                "previous_churn_rate": history[-1] if history else None,
                "change_pp": (rate - history[-1]) * 100 if history else None,
                **_score(rate, history),
            }
        )
        history = [*history, rate][-_WINDOW:]
    return series


def _contributions(current: Segments, previous: Segments) -> list[dict]:
    """Each segment’s churned buyers divided by the total at risk sum to the overall rate."""
    now = _total(current)[0]
    then = _total(previous)[0]
    result = []
    for segment in dict.fromkeys([*current, *previous]):
        risk, churned = current.get(segment, (0, 0))
        old_risk, old_churned = previous.get(segment, (0, 0))
        result.append(
            {
                "segment": segment,
                "at_risk": risk,
                "churned": churned,
                "previous_at_risk": old_risk,
                "previous_churned": old_churned,
                "contribution_pp": 100 * (churned / now - old_churned / then),
            }
        )
    result.sort(key=lambda item: abs(item["contribution_pp"]), reverse=True)
    if len(result) > 10:
        totals = {k: sum(row[k] for row in result[10:]) for k in result[0] if k != "segment"}
        result = [*result[:10], {"remaining_segments": len(result) - 10, **totals}]
    # Pool counts before dividing. Absent cohorts have no rate, even if contribution is zero.
    for row in result:
        for prefix in ("", "previous_"):
            risk = row[prefix + "at_risk"]
            row[prefix + "churn_rate"] = row[prefix + "churned"] / risk if risk else None
    return result


def analyze(rows: list[dict], plan: RetentionQuery, as_of: date) -> dict:
    """Return rates as fractions and period-over-period changes in percentage points."""
    complete = completed_periods(plan.time_range, plan.grain, as_of)
    cohorts = _cohorts(rows, [start.isoformat() for start, _ in complete])
    series = _series(cohorts)
    if not series:
        raise PlanError(
            "empty_result",
            "No buyers at risk in complete periods.",
            ["Broaden the time range or remove a filter."],
        )
    latest = series[-1]
    contributions = []
    if plan.segment_by and latest["change_pp"] is not None:
        contributions = _contributions(cohorts[latest["period"]], cohorts[series[-2]["period"]])
    return {
        "grain": plan.grain,
        "inactivity_days": plan.inactivity_days,
        "series": series,
        "spike_rule": {"window": _WINDOW, "min_history": _MIN_HISTORY, "z_at_least": _SPIKE_Z},
        "spikes": [row["period"] for row in series if row["spike"]],
        "segment_by": plan.segment_by,
        "segment_contributions": contributions,
        "contribution_period": latest["period"] if contributions else None,
    }
