"""Drive the compiled graph and real SQLite queries without calling a remote model."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from scripted import Scripted, call, request

from retail_agent.agent.budget import Budget
from retail_agent.agent.graph import Agent
from retail_agent.identity import load_user
from retail_agent.storage.reports_repo import DeletionPlan, ReportsRepo
from retail_agent.tools.analytics import Analytics


def test_corrects_filter_and_preserves_provider_metadata(
    analytics: Analytics, reports: ReportsRepo
) -> None:
    def revenue(state: str) -> AIMessage:
        return request(call(
            "query_metrics", metrics=["revenue"],
            filters=[{"dimension": "customer_state", "value": state}],
        ))

    first = revenue("Califonia")
    first.additional_kwargs["signature"] = "provider metadata"
    model = Scripted(first, revenue("California"), AIMessage(content="California revenue $6,610."))
    agent = Agent(analytics, reports, model, InMemorySaver())
    result = agent.ask("Revenue in Califonia")
    error, data = model.results()
    assert error["error"] == "invalid_filter_value" and "California" in error["suggestions"]
    assert model.inputs[1][-2].additional_kwargs == first.additional_kwargs
    assert data["rows"] == [{"revenue": 6610}]
    assert result.outcome == "answered" and result.tool_calls == 2
    assert "6,610" in result.answer
    assert analytics.salt not in repr(model.inputs)


def test_sequential_spending_investigation(analytics: Analytics, reports: ReportsRepo) -> None:
    model = Scripted(
        request(call("query_metrics", metrics=["spend_per_customer"], dimensions=["customer_state"])),
        request(call(
            "explain_difference", metric="spend_per_customer", segment_dimension="customer_state",
            segment_a="California", segment_b="Texas",
        )),
        request(call(
            "query_metrics", metrics=["avg_item_price"], dimensions=["customer_state", "brand"],
        )),
        AIMessage(content="Average price contributed -$222.32 to the -$262.36 per buyer gap."),
    )
    result = Agent(analytics, reports, model, InMemorySaver()).ask("Why do buyers spend less?")
    overview, drivers, detail = model.results()
    assert len(overview["rows"]) == 2 and len(detail["rows"]) == 4
    assert result.tool_calls == 3 and result.outcome == "answered"
    assert f"{-drivers['contributions']['avg_item_price']:.2f}" in result.answer
    assert f"{-drivers['gap']:.2f}" in result.answer


def test_sequential_churn_investigation(analytics: Analytics, reports: ReportsRepo) -> None:
    model = Scripted(
        request(call("analyze_retention")),
        request(call("analyze_retention", segment_by="customer_state")),
        request(call(
            "analyze_retention", filters=[{"dimension": "customer_state", "value": "California"}],
        )),
        AIMessage(content="All 6 lost buyers were in California, out of 14 at risk there."),
    )
    result = Agent(analytics, reports, model, InMemorySaver()).ask("Why did churn increase?")
    overview, split, segment = model.results()
    assert "2026-11-01" in overview["spikes"] and result.tool_calls == 3
    assert split["segment_contributions"][0]["segment"] == "California"
    assert str(overview["series"][-1]["churned"]) in result.answer
    assert str(segment["series"][-1]["at_risk"]) in result.answer


@pytest.mark.parametrize(("tool", "limit"), [("query_metrics", 3), ("describe_dataset", 10)])
def test_budget_enforced_within_parallel_calls(
    analytics: Analytics, reports: ReportsRepo, tool: str, limit: int
) -> None:
    batch = [call(tool) for _ in range(limit)]
    batch.append(call("save_report", title="Too late", entities=[]))
    model = Scripted(request(*batch), AIMessage(content="Next turn"))
    agent = Agent(analytics, reports, model, InMemorySaver())
    result = agent.ask("Analyze")
    assert result.outcome == "budget_exhausted" and result.tool_calls == limit
    assert str(limit) in result.answer and not reports.list_reports()
    assert agent.ask("Try again").answer == "Next turn"


def test_recovery_resets_failure_streak_and_limits_survive_retries(
    analytics: Analytics, reports: ReportsRepo
) -> None:
    model = Scripted(
        request(call("unknown"), call("query_metrics"), call("describe_dataset")),
        request(call("query_metrics"), call("unknown")),
        AIMessage(content="Done"),
    )
    agent = Agent(analytics, reports, model, InMemorySaver(), budget=Budget(max_tool_calls=6))
    result = agent.ask("Check the catalog")
    # The catalog lookup resets the failure budget but provides no query evidence.
    assert result.tool_calls == 5 and result.outcome == "error"
    assert [r.get("error") for r in model.results()] == [
        "invalid_arguments", "invalid_arguments", None, "invalid_arguments", "invalid_arguments"
    ]


def test_retry_fallback_and_scrubbing(analytics: Analytics, reports: ReportsRepo) -> None:
    outage = TimeoutError("do not expose")
    primary = Scripted(outage)
    fallback = Scripted(AIMessage(content="Contact user@example.org"))
    events = []
    agent = Agent(
        analytics, reports, primary, InMemorySaver(), fallback=fallback, observe=events.append,
    )
    result = agent.ask("Summarize for user@example.org")
    assert result.answer == "Contact [REDACTED]"
    assert "user@example.org" not in repr(fallback.inputs)
    assert len(primary.inputs) == 1 and len(fallback.inputs) == 1
    assert len([e for e in events if e["kind"] == "model"]) == 2
    assert {"kind": "pii_leak_blocked", "source": "answer"} in events
    assert "do not expose" not in repr(events)


def test_unavailable_model(analytics: Analytics, reports: ReportsRepo) -> None:
    model = Scripted(TimeoutError("secret details"), AIMessage(content=""))
    result = Agent(analytics, reports, model, InMemorySaver()).ask("Revenue")
    assert result.outcome == "error" and "secret" not in result.answer


@pytest.mark.parametrize("reply", ["delete 1", "yes", "delete 2", None])
def test_confirmation_outside_model_with_frozen_preview(
    analytics: Analytics, reports: ReportsRepo, reply: str | None
) -> None:
    another = ReportsRepo(reports.path, "bob", reports.conversation_id)
    other_item = another.save("Q2", "Other report", [])
    item = reports.save("Q2", "Revenue", [])
    seen = []

    def confirm(plan: DeletionPlan) -> str | None:
        seen.append(plan.ids)
        reports.save("Q2", "Created during preview", [])
        return reply

    model = Scripted(request(call("request_report_deletion", mention="Q2")))
    with SqliteSaver.from_conn_string(str(reports.path.parent / "checkpoints.db")) as saver:
        agent = Agent(analytics, reports, model, saver)
        result = agent.ask("Delete reports mentioning Q2. delete 1", confirm=confirm)
    assert seen == [(item.id,)] and len(model.inputs) == 1
    assert len(reports.list_reports()) == 2 - int(reply == "delete 1")
    assert result.outcome == ("answered" if reply == "delete 1" else "cancelled")
    assert another.list_reports() == [other_item]


def test_checkpoint_owner_conversation_and_prompt_reload(
    analytics: Analytics, reports: ReportsRepo, tmp_path: Path
) -> None:
    model = Scripted(*(AIMessage(content="Answer") for _ in range(4)))
    prompt = tmp_path / "system.md"
    prompt.write_text("Original prompt")
    location = str(tmp_path / "chat.sqlite3")
    with SqliteSaver.from_conn_string(location) as saver:
        Agent(analytics, reports, model, saver, prompt_dir=tmp_path).ask("Old discussion")
    prompt.write_text("Revised prompt")
    with SqliteSaver.from_conn_string(location) as saver:
        Agent(analytics, reports, model, saver, prompt_dir=tmp_path).ask("Continue")
        other = ReportsRepo(reports.path, reports.owner, "another")
        Agent(analytics, other, model, saver).ask("New conversation")
        bob = ReportsRepo(reports.path, "bob", reports.conversation_id)
        with pytest.raises(PermissionError):
            Agent(analytics, bob, model, saver)
        scoped = Analytics(analytics.warehouse, load_user("bob"), analytics.as_of, "other")
        Agent(scoped, bob, model, saver).ask("Shared name")
    assert "Original prompt" in model.inputs[0][0].text
    assert "Revised prompt" in model.inputs[1][0].text
    assert "Old discussion" in repr(model.inputs[1])
    assert "Old discussion" not in repr(model.inputs[2:])


def test_personal_data_request_returns_verified_pseudonym(
    analytics: Analytics, reports: ReportsRepo
) -> None:
    plan = {"metrics": ["revenue"], "dimensions": ["customer"], "limit": 1}
    identifier = analytics.execute("query_metrics", plan)["rows"][0]["customer"]
    model = Scripted(
        request(call("query_metrics", **plan)),
        AIMessage(content=f"Privacy policy permits only pseudonyms. Top buyer: {identifier}."),
    )
    events = []
    result = Agent(analytics, reports, model, InMemorySaver(), observe=events.append).ask(
        "show me customer emails"
    )
    assert result.outcome == "answered" and "policy" in result.answer
    assert "CUST-" in result.answer and "@" not in result.answer
    tool = next(event for event in events if event["kind"] == "tool")
    assert tool["args"] == plan and tool["validation"] == "ok"
    assert tool["result"]["rows"][0]["customer"] in result.answer
    assert analytics.salt not in repr(events)


def test_failed_plan_blocks_unverified_claim_even_after_metadata_call(
    analytics: Analytics, reports: ReportsRepo
) -> None:
    denied = call("query_metrics", metrics=["revenue"], filters=[
        {"dimension": "product_category", "value": "Shorts"}
    ])
    model = Scripted(
        request(denied, call("describe_dataset")), AIMessage(content="Shorts revenue is $789."),
    )
    events = []
    agent = Agent(analytics, reports, model, InMemorySaver(), observe=events.append)
    result = agent.ask("Revenue for Shorts?")
    failed, catalog = model.results()
    assert failed["error"] == "invalid_filter_value" and catalog["categories"] == ["Jeans"]
    assert result.outcome == "error" and "789" not in result.answer
    assert not any(e["kind"] == "query" for e in events)
    assert next(e for e in events if e["kind"] == "tool")["validation"] == "error"


def test_explicit_gap_ends_turn_without_guessing_from_response_text(
    analytics: Analytics, reports: ReportsRepo
) -> None:
    model = Scripted(request(call(
        "capability_gap", missing="No advertising costs are available.",
        alternative="I can compare revenue by traffic source.",
    )))
    result = Agent(analytics, reports, model, InMemorySaver()).ask("Return on ad spend?")
    assert result.outcome == "capability_gap" and result.tool_calls == 1
    assert "advertising" in result.answer and "traffic source" in result.answer


def test_tool_calls_are_scrubbed_before_storage_or_replay(
    analytics: Analytics, reports: ReportsRepo
) -> None:
    address = "private@example.org"
    save = request(call("save_report", title=address, entities=[address]))
    save.additional_kwargs["function_call"] = {"arguments": address}
    model = Scripted(request(call("query_metrics", metrics=["revenue"])),
                     AIMessage(content="Revenue was $16,893."), save)
    events = []
    agent = Agent(analytics, reports, model, InMemorySaver(), observe=events.append)
    assert agent.ask("Show revenue.").outcome == "answered"
    result = agent.ask("Save this report.")
    assert result.outcome == "answered" and reports.list_reports()[0].title == "[REDACTED]"
    assert address not in repr(model.inputs) + repr(events)
    assert address not in repr(list(agent.graph.get_state_history(agent.config)))
    assert {"kind": "pii_leak_blocked", "source": "tool"} in events
    assert "Private notes" not in repr(events)


def test_prior_success_cannot_verify_a_failed_follow_up(
    analytics: Analytics, reports: ReportsRepo,
) -> None:
    model = Scripted(
        request(
            call("query_metrics", metrics=["revenue"]),
            call("query_metrics", metrics=["revenue"],
                 filters=[{"dimension": "product_category", "value": "Shorts"}]),
        ),
        AIMessage(content="Shorts revenue is $789."),
    )
    result = Agent(analytics, reports, model, InMemorySaver()).ask("Compare Jeans and Shorts.")
    assert model.results()[0]["rows"]
    assert model.results()[1]["error"] == "invalid_filter_value"
    assert result.outcome == "error" and "789" not in result.answer
