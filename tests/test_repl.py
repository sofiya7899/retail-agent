import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from retail_agent.agent.graph import Agent
from retail_agent.agent.state import Observe
from retail_agent.confirmation import ask_confirmation
from retail_agent.data.offline import SQLiteWarehouse
from retail_agent.identity import load_user
from retail_agent.repl import AgentFactory, run_repl
from retail_agent.storage.reports_repo import ReportsRepo
from retail_agent.tools.analytics import Analytics
from retail_agent.tools.reports import ReportTools


def factory(warehouse: SQLiteWarehouse, *steps: AIMessage) -> AgentFactory:
    model = Mock(model="scripted")
    model.bind_tools.return_value.invoke.side_effect = steps
    saver = InMemorySaver()

    @contextmanager
    def create(repo: ReportsRepo, observe: Observe) -> Iterator[Agent]:
        analytics = Analytics(
            warehouse, load_user(repo.owner), date(2026, 12, 18), "private-test-value",
        )
        yield Agent(analytics, repo, model, saver, observe=observe)

    return create


def test_repl_commands_and_one_scrubbed_record_per_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warehouse: SQLiteWarehouse
) -> None:
    reports = tmp_path / "reports.sqlite3"
    ReportTools(ReportsRepo(reports, "alice", "old")).save_report("Q2", "Sales", [])
    ReportTools(ReportsRepo(reports, "bob", "old")).save_report("Secret", "Margin", [])
    commands = iter([
        "/help", "/reports", "First", "Second", "", "/new", "Привет name@example.org", "/exit"
    ])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    output: list[str] = []
    query = {"metrics": ["revenue"], "dimensions": ["customer"], "limit": 1}
    create = factory(
        warehouse,
        AIMessage(content="", tool_calls=[{"name": "query_metrics", "args": query, "id": "q"}]),
        AIMessage(content="Top customer by revenue."),
        AIMessage(content="Second reply"),
        AIMessage(content="Привет name@example.org"),
    )
    run_repl(load_user("alice"), tmp_path, output.append, create)
    text = "\n".join(output)
    assert "/new" in text and "Q2" in text and "Secret" not in text
    assert "Привет [REDACTED]" in text
    raw = (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
    assert "name@example.org" not in raw
    turns = [json.loads(line) for line in raw.splitlines()]
    assert len(turns) == len({turn["trace_id"] for turn in turns}) == 3
    assert all(turn["outcome"] == "answered" for turn in turns)
    assert turns[0]["conversation_id"] == turns[1]["conversation_id"]
    assert turns[2]["conversation_id"] != turns[1]["conversation_id"]
    assert turns[2]["question"] == "Привет [REDACTED]"
    assert "private-test-value" not in raw
    assert len(turns[0]["model_calls"]) == 2 and len(turns[0]["tool_calls"]) == 1
    assert turns[0]["plans"][0]["plan"]["dimensions"] == ["customer"]
    assert turns[0]["compiled_sql"] and turns[0]["queries"][0]["rows"] == query["limit"] + 1
    assert not turns[1]["tool_calls"]


def test_cli_interrupt_is_a_separate_input_not_an_extra_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warehouse: SQLiteWarehouse
) -> None:
    reports = ReportsRepo(tmp_path / "reports.sqlite3", "alice", "old")
    reports.save("Q2", "Sales", [])
    commands = iter(["Delete reports mentioning Q2", "delete 1", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    output: list[str] = []
    preview = {"name": "request_report_deletion", "args": {"mention": "Q2"}, "id": "preview"}
    create = factory(warehouse, AIMessage(content="", tool_calls=[preview]))
    run_repl(load_user("alice"), tmp_path, output.append, create)
    assert not reports.list_reports()
    raw = (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
    assert len(raw.splitlines()) == 1 and "delete 1" not in raw
    assert json.loads(raw)["outcome"] == "answered"


def test_repl_empty_library_and_eof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def read(prompt: str) -> str:
        if len(output) == 1:
            return "/reports"
        raise EOFError

    output: list[str] = []
    monkeypatch.setattr("builtins.input", read)
    run_repl(load_user("alice"), tmp_path, output.append, Mock())
    assert "No saved reports." in output
    assert not (tmp_path / "traces.jsonl").exists()


@pytest.mark.parametrize("reply", ["delete 1", "yes", "delete 2", EOFError, KeyboardInterrupt])
def test_confirmation_is_read_after_full_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reply: str | type[BaseException],
) -> None:
    tools = ReportTools(ReportsRepo(tmp_path / "reports.sqlite3", "alice", "one"))
    saved = tools.save_report("Q2", "Private report body", ["Nord"])
    plan = tools.request_report_deletion(mention="Nord")
    assert plan

    def human_input(prompt: str) -> str:
        preview = capsys.readouterr().out
        assert "Private report body" not in preview
        assert saved.id[:12] in preview and "Q2" in preview
        assert "delete 1" in prompt
        assert tools.list_reports() == [saved]
        if isinstance(reply, str):
            return reply
        raise reply

    monkeypatch.setattr("builtins.input", human_input)
    count = tools.repo.finish(plan, ask_confirmation(plan))
    assert count == int(reply == "delete 1")
    assert len(tools.list_reports()) == 1 - count
