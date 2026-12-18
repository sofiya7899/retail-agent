from datetime import date

import pytest

from retail_agent.agent.kpi import render_kpis, report_issue
from retail_agent.tools.analytics import Analytics

AS_OF = date(2026, 12, 18)
QUESTION = "Prepare a Q1 report with action items for Q2."
ACTIONS = "\n## Action items\n- Test bundles against a control group."


@pytest.fixture
def totals(exec_analytics: Analytics) -> dict:
    return exec_analytics.execute("query_metrics", {
        "metrics": ["revenue", "orders", "return_rate", "margin_pct"],
        "time_range": {"preset": "custom", "start": "2026-01-01", "end": "2026-03-31"},
        "compare_to": "previous_period",
    })


def test_render_dated_comparison_without_mixing_groups_or_units(totals: dict) -> None:
    grouped = {**totals, "rows": [dict(row, brand="Blue") for row in totals["rows"]]}
    assert not render_kpis(QUESTION, [grouped])
    totals["rows"].reverse()
    table = render_kpis(QUESTION, [grouped, totals])
    assert "2026-01-01 – 2026-03-31" in table and "2025-10-01 – 2025-12-31" in table
    assert "| Revenue | $4,620.00 | $4,788.00 | -$168.00 | -3.51% |" in table
    assert "| Margin % | 70.91% | 71.93% | -1.02 pp | -1.42% |" in table
    assert "| Return rate | 6.25% | 6.25% | 0.00 pp |" in table
    assert "| Orders | 84 | 84 | 0 |" in table


def test_suppressed_baseline_is_unavailable(totals: dict) -> None:
    totals["rows"] = [row for row in totals["rows"] if row["comparison"] == "current"]
    totals["changes"] = []
    assert "| Revenue | $4,620.00 | — | — | — |" in render_kpis(QUESTION, [totals])


@pytest.mark.parametrize("answer", [
    "Q1 revenue was $4,788.00.",
    "# Q1 2026\nNo action items.",
    "# Q1 2026\n| Metric | Q1 |\n|---|---|\n| Revenue | 4788 |" + ACTIONS,
    "# Q1 2026\n## Action items\n## Caveats",
    "# Q1 2026\n## Action items for Q2\n## Caveats",
    "# Q2 2026" + ACTIONS,
    "# Q1 report\nRevenue in 2026" + ACTIONS,
    "# Q1 2025" + ACTIONS,
    "# Q1 2026\nQ1 revenue was **$4,788.00**." + ACTIONS,
    "# Q1 2026\nRevenue in Q4 2025 was $4,620." + ACTIONS,
])
def test_report_rejects_missing_sections_and_swapped_revenue(totals: dict, answer: str) -> None:
    assert report_issue(QUESTION, answer, [totals], AS_OF)


def test_period_binding_and_non_quarterly_reports(totals: dict) -> None:
    draft = "# Q1 2026\nQ1 revenue was $4,620." + ACTIONS
    assert not report_issue(QUESTION, draft, [totals], AS_OF)
    assert report_issue(QUESTION, draft, [totals], date(2026, 2, 1))
    assert report_issue("Prepare a Q2 report.", draft, [totals], AS_OF)
    year_over_year = {**totals, "baseline": ["2025-01-01", "2025-03-31"]}
    assert report_issue(QUESTION, draft, [year_over_year], AS_OF)
    assert not report_issue(QUESTION, draft, [year_over_year, totals], AS_OF)
    assert "2025-10-01" in render_kpis(QUESTION, [year_over_year, totals])
    month = {"window": ["2026-05-01", "2026-05-31"], "rows": [{"orders": 12}]}
    ru = "# Май 2026\n## План действий\n- Сравнить наборы с контрольной группой."
    assert not report_issue("Отчёт за май", ru, [month], AS_OF)
    assert not render_kpis("Отчёт за май", [month])
