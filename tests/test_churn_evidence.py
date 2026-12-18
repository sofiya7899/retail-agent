from datetime import date
from math import isclose

from retail_agent.analysis.retention import analyze
from retail_agent.semantic.plans import RetentionQuery


def test_churn_changes_use_distinct_comparators_and_reset_after_gaps() -> None:
    rows = [
        {"period": date(2026, m, 1), "at_risk": 100, "churned": n}
        for m, n in [(7, 18), (8, 24), (9, 20), (11, 12)]
    ]
    series = analyze(rows, RetentionQuery(), date(2026, 12, 8))["series"]
    assert series[2]["previous_churn_rate"] == .24
    assert isclose(series[2]["change_pp"], -4)
    assert isclose(series[2]["change_from_baseline_pp"], -1)
    for row in (series[0], series[-1]):
        assert row["previous_churn_rate"] is None
        assert row["change_from_baseline_pp"] is None
