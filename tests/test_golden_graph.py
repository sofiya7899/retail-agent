"""Search happens before the first analyst call and never counts as data evidence."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from scripted import Scripted, call, request

from retail_agent.agent.budget import Budget
from retail_agent.agent.graph import Agent
from retail_agent.storage.reports_repo import ReportsRepo
from retail_agent.tools.analytics import Analytics


def _classifier(decision: str = "analysis", query: str = "", *, search: bool = True) -> Mock:
    classifier = Mock(model="classifier")
    classifier.with_structured_output.return_value.invoke.return_value = {
        "parsed": {"decision": decision, "needs_examples": search, "search_terms": query}
    }
    return classifier


def test_retrieval_precedes_analyst_and_only_lasts_one_turn(
    analytics: Analytics, reports: ReportsRepo,
) -> None:
    events = []
    model = Scripted(
        request(call(
            "query_metrics", metrics=["revenue", "orders", "aov"],
            time_range={"preset": "custom", "start": "2026-01-01", "end": "2026-03-31"},
            compare_to="previous_period",
        )),
        AIMessage(content="# Q1 2026 report\n## Action items\n- Test bundles and monitor AOV."),
        request(call("save_report", title="Q1", entities=[])),
    )
    agent = Agent(
        analytics, reports, model, InMemorySaver(), observe=events.append,
        classifier=_classifier(query="quarterly report and action items"),
    )
    question = "Составь отчёт за первый квартал."
    result = agent.ask(question)
    assert result.tool_calls == 2 and result.outcome == "answered"
    assert [event["kind"] for event in events[:4]] == ["model", "guard", "tool", "model"]
    lookup = events[2]
    assert lookup["tool"] == "search_golden_trios" and lookup["matches"] == 1
    assert "analyst_report" not in repr(events)
    prompt, context = model.inputs[0]
    assert "Executive summary" in prompt.text and "save_report" in prompt.text
    assert "previous quarter" in context.text and question in context.text
    assert "analyst_report" in context.text and "analyst_report" not in prompt.text
    assert model.results()[0]["baseline"] == ["2025-10-01", "2025-12-31"]
    assert not reports.list_reports()
    agent.classifier = _classifier("save")
    assert agent.ask("Save it").tool_calls == 1
    assert reports.list_reports()[0].title == "Q1"
    assert question in repr(model.inputs[-1]) and "analyst_report" not in repr(model.inputs[-1])


@pytest.mark.parametrize(("decision", "needs_examples"), [
    ("analysis", False), ("report_management", True), ("meta_dataset", True),
    ("smalltalk", True), ("preference", True),
])
def test_simple_and_non_analysis_turns_dont_spend_a_call(
    analytics: Analytics, reports: ReportsRepo, decision: str, needs_examples: bool,
) -> None:
    agent = Agent(
        analytics, reports, Scripted(AIMessage(content="Ready.")), InMemorySaver(),
        classifier=_classifier(decision, query="quarterly report", search=needs_examples),
    )
    assert agent.ask("A short question.").tool_calls == 0


def test_retrieval_uses_budget_even_if_no_match(analytics: Analytics, reports: ReportsRepo) -> None:
    events = []
    agent = Agent(
        analytics, reports, Scripted(request(call("query_metrics", metrics=["revenue"]))),
        InMemorySaver(), classifier=_classifier(), budget=Budget(max_tool_calls=1),
        observe=events.append,
    )
    result = agent.ask("No overlap")
    assert result.outcome == "budget_exhausted" and result.tool_calls == 1
    assert events[2]["matches"] == 0 and not any(e["kind"] == "query" for e in events)


def test_model_can_request_search_without_classifier_but_cannot_treat_it_as_evidence(
    analytics: Analytics, reports: ReportsRepo,
) -> None:
    model = Scripted(
        request(call("search_golden_trios", query="monthly revenue trend")),
        request(call("query_metrics", metrics=["revenue"], filters=[
            {"dimension": "product_category", "value": "Shorts"}
        ])),
        AIMessage(content="Sales reached $100."),
    )
    result = Agent(analytics, reports, model, InMemorySaver()).ask("Monthly sales for Shorts?")
    search, denied = model.results()
    assert search["examples"] and denied["error"] == "invalid_filter_value"
    assert result.outcome == "error" and "100" not in result.answer
