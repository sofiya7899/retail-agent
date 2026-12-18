"""Tables, disclosures and fallbacks rendered by Python around the model's narrative."""

from pathlib import Path
from unittest.mock import Mock

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from scripted import Scripted, call, request

from retail_agent.agent.budget import Budget
from retail_agent.agent.graph import Agent
from retail_agent.agent.tables import render_rows, single_listing, without_tables
from retail_agent.storage.reports_repo import ReportsRepo
from retail_agent.tools.analytics import Analytics


def agent(analytics: Analytics, path: Path, model: Scripted, **kwargs) -> Agent:
    guard = Mock(model="classifier")
    guard.with_structured_output.return_value.invoke.return_value = {"parsed": {"decision": "analysis"}}
    reports = ReportsRepo(path / "test.db", analytics.user.user_id, "conversation")
    return Agent(analytics, reports, model, InMemorySaver(), classifier=guard, observe=Mock(), **kwargs)


def test_ranking_table_comes_from_the_rows(exec_analytics: Analytics, tmp_path: Path) -> None:
    args = {"metrics": ["revenue"], "dimensions": ["customer_state"], "order_by": "-revenue"}
    rows = exec_analytics.execute("query_metrics", args)["rows"]
    draft = AIMessage(content=f"{rows[0]['customer_state']} leads.\n| State | Rev |\n|---|---|\n| X | 1 |")
    model = Scripted(request(call("query_metrics", **args)), draft)
    result = agent(exec_analytics, tmp_path, model).ask("Top states by revenue")
    assert result.outcome == "answered" and "| X | 1 |" not in result.answer
    for index, row in enumerate(rows, start=1):
        assert f"| {index} | {row['customer_state']} | ${row['revenue']:,.2f} |" in result.answer


def test_monthly_table_uses_period_labels(exec_analytics: Analytics) -> None:
    data = exec_analytics.execute("query_metrics", {
        "metrics": ["revenue"], "time_grain": "month", "time_range": {"preset": "last_3_months"}})
    assert single_listing([data]) is data
    table = render_rows("Как менялась выручка по месяцам?", data)
    assert table.startswith("| Период | Revenue |") and "| 2026-11 | $" in table


def test_single_totals_and_comparisons_get_no_listing(exec_analytics: Analytics) -> None:
    total = exec_analytics.execute("query_metrics", {"metrics": ["revenue"]})
    both = [total, total]
    assert single_listing([total]) is None and single_listing(both) is None
    assert without_tables("Lead.\n| a |\n|---|\nEnd.") == "Lead.\nEnd."


def test_repaired_spelling_is_disclosed(analytics: Analytics, tmp_path: Path) -> None:
    def lookup(label: str) -> AIMessage:
        return request(call("query_metrics", metrics=["revenue"],
                            filters=[{"dimension": "customer_state", "value": label}]))

    model = Scripted(lookup("Califonia"), lookup("California"), AIMessage(content="Revenue was $6,610."))
    result = agent(analytics, tmp_path, model).ask("revenue in Califonia")
    assert result.outcome == "answered"
    assert result.answer.startswith('Interpreted "Califonia" as "California".')


def test_failed_drill_downs_keep_verified_work(analytics: Analytics, tmp_path: Path) -> None:
    ok = request(call("query_metrics", metrics=["revenue"], dimensions=["brand"]))
    bad = request(call("query_metrics", metrics=["revenue"], dimensions=["no_such_field"]))
    model = Scripted(ok, ok, bad, bad, bad, AIMessage(content="Blue and Amber sold Jeans."))
    result = agent(analytics, tmp_path, model, budget=Budget(10, 3)).ask("Why do brands differ?")
    assert result.outcome == "answered" and "Blue and Amber sold Jeans." in result.answer
    assert result.tool_calls == 5


def test_tools_after_the_final_instruction_show_checked_tables(
    analytics: Analytics, tmp_path: Path,
) -> None:
    ok = request(call("query_metrics", metrics=["revenue"], dimensions=["brand"]))
    bad = request(call("query_metrics", metrics=["revenue"], dimensions=["no_such_field"]))
    model = Scripted(ok, ok, bad, bad, bad, bad)
    result = agent(analytics, tmp_path, model, budget=Budget(10, 3)).ask("Why do brands differ?")
    assert result.outcome == "answered" and "could not be verified" in result.answer
    assert "| 1 | Blue |" in result.answer or "| 1 | Amber |" in result.answer


def test_named_quarter_report_runs_the_kpi_query_first(exec_analytics: Analytics, tmp_path: Path) -> None:
    report = "# Q1 2026 report\nRevenue fell by $168.\n## Action items\n- Test bundles against a control."
    model = Scripted(AIMessage(content=report))
    result = agent(exec_analytics, tmp_path, model).ask(
        "Create a report for Q1 including insights and action items for Q2.")
    assert result.outcome == "answered" and result.tool_calls == 1
    assert "| Revenue | $4,620.00 | $4,788.00 | -$168.00 | -3.51% |" in result.answer
    assert "already ran query_metrics" in model.inputs[0][-1].text


def test_capability_gap_after_a_successful_analysis_is_rejected(
    analytics: Analytics, tmp_path: Path,
) -> None:
    model = Scripted(
        request(call("analyze_retention", grain="month", time_range={"preset": "last_12_months"})),
        request(call("capability_gap", missing="No spike exists.", alternative="Try revenue.")),
        AIMessage(content="Churn did not spike last month."),
    )
    result = agent(analytics, tmp_path, model).ask("Why did churn spike last month?")
    assert result.outcome == "answered" and result.answer.startswith("Churn did not spike")
    assert model.results()[-1]["error"] == "invalid_arguments"
