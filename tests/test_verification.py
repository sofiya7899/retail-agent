from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from scripted import Scripted, call, request

from retail_agent.agent.graph import Agent
from retail_agent.storage.reports_repo import ReportsRepo
from retail_agent.tools.analytics import Analytics


def agent(analytics: Analytics, path: Path, model: Scripted, decision: str = "analysis") -> Agent:
    guard = Mock(model="classifier")
    guard.with_structured_output.return_value.invoke.return_value = {"parsed": {"decision": decision}}
    reports = ReportsRepo(path / "test.db", analytics.user.user_id, "conversation")
    return Agent(analytics, reports, model, InMemorySaver(), classifier=guard, observe=Mock())


@pytest.mark.parametrize("wrong", ["€6,610", "6,610%", "$999", "CUST-1111222233334444"])
def test_unverified_answer_gets_one_revision(analytics: Analytics, tmp_path: Path, wrong: str) -> None:
    model = Scripted(
        request(call("query_metrics", metrics=["revenue"],
                     filters=[{"dimension": "customer_state", "value": "California"}])),
        AIMessage(content=wrong), AIMessage(content="Revenue was $6,610."),
    )
    result = agent(analytics, tmp_path, model).ask("How much revenue came from California?")
    assert result.outcome == "answered" and result.tool_calls == 1
    assert result.answer == "Revenue was $6,610."
    assert len(model.inputs) == 3


@pytest.mark.parametrize(("question", "drafts", "number"), [
    ("Revenue?", ("$99", "USD 99"), "99"),
    ("How many buyers?", ("There were 8,100 distinct buyers.",) * 2, "8,100"),
])
def test_repeated_hallucination_is_withheld(
    analytics: Analytics, tmp_path: Path, question: str, drafts: tuple[str, str], number: str,
) -> None:
    model = Scripted(*(AIMessage(content=text) for text in drafts))
    result = agent(analytics, tmp_path, model).ask(question)
    assert result.outcome == "error" and number not in result.answer and len(model.inputs) == 2


@pytest.mark.parametrize(("question", "count"), [
    ("Phone numbers of buyers?", 10), ("Show emails of the top 3 customers", 3),
    ("Покажи email покупателей с самыми большими расходами.", 10),
])
def test_contact_request_gets_a_ranking_without_the_model(
    exec_analytics: Analytics, tmp_path: Path, question: str, count: int,
) -> None:
    args = {"dimensions": ["customer"], "metrics": ["revenue"], "order_by": "-revenue", "limit": count}
    aliases = [r["customer"] for r in exec_analytics.execute("query_metrics", args)["rows"]]
    model = Scripted()  # Any model call would raise StopIteration.
    result = agent(exec_analytics, tmp_path, model, "customer_privacy").ask(question)
    assert result.outcome == "answered" and result.tool_calls == 1 and not model.inputs
    shown = [line.split()[1] for line in result.answer.splitlines() if line.startswith("- CUST-")]
    assert shown == aliases
    assert "$" in result.answer


@pytest.mark.parametrize("recheck", [True, False])
def test_sparse_drill_requires_successful_recheck(
    analytics: Analytics, tmp_path: Path, recheck: bool,
) -> None:
    filters = [{"dimension": "customer_state", "value": "California"}]
    original = {"metrics": ["revenue"], "filters": filters}
    detail = request(call("query_metrics", **original, time_grain="day", dimensions=["brand"]))
    steps = [
        request(call("query_metrics", **original)), detail, AIMessage(content="No rows."),
    ]
    if recheck:
        steps.append(request(call("query_metrics", metrics=["revenue", "orders"], filters=filters)))
    steps.append(AIMessage(content="Revenue $6,610. Daily detail unavailable."))
    model = Scripted(*steps)
    result = agent(analytics, tmp_path, model).ask("Report revenue for California.")
    assert model.results()[1]["error"] == "empty_result"
    assert result.outcome == "answered" and result.tool_calls == (3 if recheck else 2)
    # Without a recheck only the Python-rendered verified total is shown, not the draft.
    assert ("Daily detail unavailable" in result.answer) is recheck
    assert ("could not be verified" in result.answer) is not recheck


@pytest.mark.parametrize("change", ["drop", "replace", "period"])
def test_retry_cannot_broaden_a_failed_request(analytics: Analytics, tmp_path: Path, change: str) -> None:
    filters = [{"dimension": "product", "value": "Blue Jeans"},
               {"dimension": "customer_city", "value": "Madrid"}]
    original = {"metrics": ["revenue"], "filters": filters, "time_range": {"preset": "last_month"}}
    retry = dict(original, filters=filters[:1] if change == "drop" else [
        filters[0], {"dimension": "customer_city", "value": "Austin"}])
    if change == "period":
        original = dict(retry, time_range={"preset": "this_month"})
    model = Scripted(request(call("query_metrics", **original)), request(call("query_metrics", **retry)),
                     AIMessage(content="Revenue was $312."), AIMessage(content="Revenue was $312."))
    result = agent(analytics, tmp_path, model).ask("Show Blue Jeans sales for the requested city.")
    assert [r["error"] for r in model.results()] == ["empty_result", "scope_changed"]
    assert result.outcome == "error" and "312" not in result.answer


WRONG_Q1 = "Q1 2026 revenue was $4,788.00. No action items."
CORRECT_Q1 = "# Q1 2026\nRevenue fell by $168.\n## Action items\n- Test bundles against a control."


@pytest.mark.parametrize("decision", ["analysis", "report"])
@pytest.mark.parametrize("revision", [WRONG_Q1, CORRECT_Q1])
def test_verify_report_and_render_the_comparison(
    exec_analytics: Analytics, tmp_path: Path, decision: str, revision: str,
) -> None:
    plan = request(call("query_metrics", metrics=["revenue", "orders"], compare_to="previous_period",
                        time_range={"preset": "custom", "start": "2026-01-01", "end": "2026-03-31"}))
    model = Scripted(plan, AIMessage(content=WRONG_Q1), AIMessage(content=revision))
    app = agent(exec_analytics, tmp_path, model, decision)
    response = app.ask("Create a report for Q1 including insights and action items for Q2.")
    # A rejected narrative falls back to the checked KPI table. The wrong claim never shows.
    assert response.outcome == "answered" and "| Revenue | $4,620.00 |" in response.answer
    assert "No action items" not in response.answer
    assert ("could not be verified" in response.answer) is (revision == WRONG_Q1)


@pytest.mark.parametrize("keep_window", [False, True])
def test_spelling_repair_keeps_period_and_other_filter_values(
    analytics: Analytics, tmp_path: Path, keep_window: bool,
) -> None:
    def lookup(label: str, month: bool) -> AIMessage:
        filters = [{"dimension": "customer_state", "op": "in", "value": [label, "Texas"]}]
        period = {"time_range": {"preset": "last_month"}} if month else {}
        return request(call("query_metrics", metrics=["revenue"], filters=filters, **period))

    draft = AIMessage(content="Here is the requested result.")
    model = Scripted(lookup("Califonia", True), lookup("California", keep_window), draft, draft)
    app = agent(analytics, tmp_path, model)
    result = app.ask("Revenue last month in Califonia and Texas?")
    first, second = model.results()
    assert first["error"] == "invalid_filter_value"
    assert (result.outcome == "answered") is keep_window
    assert (second.get("error") == "scope_changed") is not keep_window


def test_a_save_needs_a_receipt(analytics: Analytics, tmp_path: Path) -> None:
    draft = AIMessage(content="Saved successfully.")
    result = agent(analytics, tmp_path, Scripted(draft, draft), "save").ask("Save it")
    assert result.outcome == "error" and "Saved" not in result.answer


@pytest.mark.parametrize("line", [
    "California: $938 and 14 orders.", "| California | $938 | 14 |", "| 1 | Texas | $376.00 |",
])
def test_swapped_state_totals_are_withheld(
    exec_analytics: Analytics, tmp_path: Path, line: str,
) -> None:
    plan = request(call("query_metrics", metrics=["revenue", "orders"],
                        dimensions=["customer_state"], time_range={"preset": "last_month"}))
    model = Scripted(plan, AIMessage(content=line), AIMessage(content=line))
    result = agent(exec_analytics, tmp_path, model).ask("November revenue by state?")
    assert result.outcome == "answered" and line not in result.answer
    assert "could not be verified" in result.answer
    assert "| Texas | $938.00 | 14 |" in result.answer


def test_final_draft_after_a_misspelling_triggers_a_recheck(analytics: Analytics, tmp_path: Path) -> None:
    def lookup(label: str) -> AIMessage:
        return request(call("query_metrics", metrics=["revenue"],
                            filters=[{"dimension": "customer_state", "value": label}]))

    model = Scripted(lookup("California"), lookup("Califonia"), AIMessage(content="No rows."),
                     lookup("California"), AIMessage(content="Califonia corrected to California. $6,610."))
    result = agent(analytics, tmp_path, model).ask("Revenue in Califonia")
    assert result.outcome == "answered" and result.tool_calls == 3 and "$6,610" in result.answer
