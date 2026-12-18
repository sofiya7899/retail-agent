"""Churn trend and segment checks, independent of the SQL producer."""

import json
from datetime import date
from statistics import fmean, pstdev

import pytest

from retail_agent.analysis.retention import analyze
from retail_agent.semantic.plans import PlanError, RetentionQuery, TimeRange

AS_OF = date(2026, 12, 18)


def cohort(period: str | date, lost: int, buyers: int = 100, segment: str = "all") -> dict:
    return {"period": period, "segment": segment, "at_risk": buyers, "churned": lost}


def test_spike_uses_six_prior_months_excluding_incomplete_current_month() -> None:
    lost = [90, 8, 10, 12, 8, 10, 12, 25, 100]
    rows = [cohort(date(2026, month, 1), count) for month, count in enumerate(lost, 4)]
    result = analyze(rows[::-1], RetentionQuery(time_range=TimeRange()), AS_OF)
    assert result["spikes"] == ["2026-11-01"]
    assert len(result["series"]) == 8
    latest = result["series"][-1]
    baseline = [n / 100 for n in lost[1:7]]
    assert latest["baseline_periods"] == 6
    assert latest["baseline_mean"] == pytest.approx(fmean(baseline))
    assert latest["z_score"] == pytest.approx((0.25 - fmean(baseline)) / pstdev(baseline))
    assert latest["change_pp"] == pytest.approx(13)
    assert not result["segment_contributions"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "grain,start,end,periods",
    [
        ("month", "2026-09-10", "2026-11-17", ["2026-09-01", "2026-10-01", "2026-11-01"]),
        ("quarter", "2026-05-01", "2026-12-01", ["2026-04-01", "2026-07-01", "2026-10-01"]),
        ("week", "2026-12-02", "2026-12-17", ["2026-11-30", "2026-12-07", "2026-12-14"]),
    ],
)
def test_custom_range_rejects_partial_periods_on_both_edges(
    grain: str,
    start: str,
    end: str,
    periods: list[str],
) -> None:
    window = TimeRange(
        preset="custom", start=date.fromisoformat(start), end=date.fromisoformat(end)
    )
    plan = RetentionQuery(grain=grain, time_range=window)
    result = analyze([cohort(period, 80) for period in periods], plan, AS_OF)
    assert [row["period"] for row in result["series"]] == [periods[1]]
    assert result["series"][0]["change_pp"] is None


def test_segment_breakdown_is_weighted_and_accounts_for_new_and_missing_segments() -> None:
    rows = [
        cohort("2026-10-01", 3, 10, "A"),
        cohort("2026-10-01", 1, 10, "B"),
        cohort("2026-11-01", 5, 10, "A"),
        cohort("2026-11-01", 3, 30, "C"),
    ]
    result = analyze(rows, RetentionQuery(segment_by="traffic_source"), AS_OF)
    assert result["contribution_period"] == "2026-11-01"
    latest = result["series"][-1]
    assert latest["churn_rate"] == pytest.approx(0.2)
    assert latest["change_pp"] == pytest.approx(0)
    effects = {s["segment"]: s["contribution_pp"] for s in result["segment_contributions"]}
    groups = {r["segment"]: r for r in result["segment_contributions"]}
    assert groups["A"]["previous_churn_rate"] == .3
    assert groups["A"]["churn_rate"] == .5
    assert groups["B"]["churn_rate"] is None
    assert groups["C"]["previous_churn_rate"] is None
    assert effects == pytest.approx({"A": -2.5, "B": -5.0, "C": 7.5})
    assert sum(effects.values()) == pytest.approx(latest["change_pp"])


def test_large_segment_breakdown_includes_remainder() -> None:
    rows = [cohort(f"2026-{m}-01", m - 10, 5, f"S{i}") for i in range(25) for m in (10, 11)]
    data = analyze(rows, RetentionQuery(segment_by="customer_state"), AS_OF)
    effects = data["segment_contributions"]
    assert len(effects) == 11 and effects[-1]["remaining_segments"] == 15
    assert sum(s["contribution_pp"] for s in effects) == pytest.approx(20)


@pytest.mark.parametrize("values", [[0, 0, 0, 5], [10, 12, 60]])
def test_flat_or_short_history_has_no_z_score(values: list[int]) -> None:
    rows = [cohort(date(2026, month, 1), n) for month, n in enumerate(values, 1)]
    data = analyze(rows, RetentionQuery(), AS_OF)
    assert not data["spikes"]
    assert data["series"][-1]["change_pp"] > 0
    assert data["series"][-1]["spike"] is None
    assert data["series"][-1]["z_score"] is None
    json.dumps(data, allow_nan=False)


def test_missing_cohort_breaks_history_without_false_change() -> None:
    rows = [cohort("2026-09-01", 3), cohort("2026-10-01", 0, 0), cohort("2026-11-01", 5)]
    data = analyze(rows, RetentionQuery(segment_by="customer_state"), AS_OF)
    latest = data["series"][-1]
    assert latest["change_pp"] is None and latest["baseline_periods"] == 0
    assert not data["segment_contributions"]


@pytest.mark.parametrize(
    "rows,code",
    [
        ([], "empty_result"),
        ([cohort("2026-11-01", 0, 0)], "empty_result"),
        ([cohort("2026-12-01", 100)], "empty_result"),
        ([cohort("2026-11-01", 2, 1)], "warehouse_error"),
    ],
)
def test_empty_or_invalid_counts_raise_typed_errors(rows: list[dict], code: str) -> None:
    with pytest.raises(PlanError) as error:
        analyze(rows, RetentionQuery(), AS_OF)
    assert error.value.code == code
