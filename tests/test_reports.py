import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from scripted import Scripted, call, request

from retail_agent.agent.graph import Agent
from retail_agent.agent.reports import report_tools
from retail_agent.storage import reports_repo
from retail_agent.storage.db import transaction
from retail_agent.storage.reports_repo import DeletionPlan, ReportsRepo, StaleSelection
from retail_agent.tools.analytics import Analytics
from retail_agent.tools.reports import ReportTools


@dataclass
class Library:
    current: ReportTools
    other: ReportTools
    foreign: ReportTools
    both: str
    chat_only: str
    mention_only: str
    outsider: str


@pytest.fixture
def library(tmp_path: Path) -> Library:
    path = tmp_path / "reports.sqlite3"
    current = ReportTools(ReportsRepo(path, "alice", "one"))
    other = ReportTools(ReportsRepo(path, "alice", "two"))
    foreign = ReportTools(ReportsRepo(path, "bob", "one"))
    return Library(
        current,
        other,
        foreign,
        current.save_report("Q1", "Margins", ["Fjord"]).id,
        current.save_report("Q2", "Margins %", []).id,
        other.save_report("FJORD", "Margins for Été", []).id,
        foreign.save_report("Fjord", "Secret", []).id,
    )


def ids(tools: ReportTools) -> set[str]:
    return {item.id for item in tools.list_reports()}


def preview(tools: ReportTools) -> DeletionPlan:
    plan = tools.request_report_deletion(this_conversation=True)
    assert plan is not None
    return plan


def test_preview_is_owner_scoped_and_frozen_across_sessions(library: Library) -> None:
    tools = library.current
    plan = tools.request_report_deletion(mention="fjord")
    assert plan is not None
    assert set(plan.ids) == {library.both, library.mention_only}
    assert ids(tools) == {library.both, library.chat_only, library.mention_only}
    assert "Margins" not in plan.model_dump_json()
    assert "Secret" not in plan.model_dump_json()
    later = library.other.save_report("Fjord", "New matching report", [])
    restored = DeletionPlan.model_validate(plan.model_dump(mode="json"))
    resumed = ReportsRepo(tools.repo.path, "alice", "one")
    assert resumed.finish(restored, "delete 2") == 2
    assert ids(tools) == {library.chat_only, later.id}
    assert ids(library.foreign) == {library.outsider}


def test_conversation_never_overrides_ownership(library: Library) -> None:
    tools = library.current
    plan = preview(tools)
    assert set(plan.ids) == {library.both, library.chat_only}
    assert tools.repo.finish(plan, "delete 2") == 2
    assert ids(tools) == {library.mention_only}
    assert ids(library.foreign) == {library.outsider}


@pytest.mark.parametrize(
    "reply", ["yes", "delete 1", "delete 02", "Delete 2", "delete 2 ", "delete 2\n", "", None]
)
def test_wrong_or_interrupted_reply_consumes_prompt(library: Library, reply: str | None) -> None:
    tools = library.current
    plan = preview(tools)
    assert tools.repo.finish(plan, reply) == 0
    with pytest.raises(StaleSelection):
        tools.repo.finish(plan, "delete 2")
    assert len(tools.list_reports()) == 3


@pytest.mark.parametrize("mention", [None, "", " ", "Secret", "_", "' OR 1=1 --"])
def test_empty_selection_supersedes_prompt(library: Library, mention: str | None) -> None:
    tools = library.current
    old = preview(tools)
    assert tools.request_report_deletion(mention=mention) is None
    with pytest.raises(StaleSelection):
        tools.repo.finish(old, "delete 2")
    assert len(tools.list_reports()) == 3


def test_unicode_body_and_literal_wildcard(library: Library) -> None:
    tools = library.current
    by_body = tools.request_report_deletion(mention="ÉTÉ")
    assert by_body and by_body.ids == (library.mention_only,)
    percent = tools.request_report_deletion(mention="%")
    assert percent and percent.ids == (library.chat_only,)
    assert tools.request_report_deletion(mention="Fjord", this_conversation=True) is None


def test_stale_tampered_and_foreign_prompts_cannot_be_confirmed(library: Library) -> None:
    tools = library.current
    old, plan = preview(tools), preview(tools)
    forged = plan.model_copy(update={"items": plan.items[:1]})
    for invalid in [old, forged]:
        with pytest.raises(StaleSelection):
            tools.repo.finish(invalid, invalid.confirmation)
    for wrong in [library.foreign, library.other]:
        with pytest.raises(PermissionError):
            wrong.repo.finish(plan, plan.confirmation)
    assert len(tools.list_reports()) == 3
    assert tools.repo.finish(plan, "delete 2") == 2


@pytest.mark.parametrize(
    "mutation",
    [
        "UPDATE reports SET owner='bob' WHERE id=?",
        "UPDATE reports SET conversation_id='moved' WHERE id=?",
        "UPDATE reports SET title=title WHERE id=?",
        "UPDATE reports SET body_md='changed' WHERE id=?",
        "DELETE FROM reports WHERE id=?",
    ],
)
def test_changed_last_row_rolls_back_first_delete(library: Library, mutation: str) -> None:
    tools = library.current
    plan = preview(tools)
    with transaction(tools.repo.path, write=True) as db:
        db.execute(mutation, (plan.ids[-1],))
    before = ids(tools)
    with pytest.raises(StaleSelection):
        tools.repo.finish(plan, "delete 2")
    assert ids(tools) == before


@pytest.mark.parametrize("during_delete", [True, False])
def test_expiration_rolls_back_and_consumes_prompt(
    library: Library, during_delete: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = library.current
    start = reports_repo._now()
    monkeypatch.setattr(reports_repo, "_now", lambda: start)
    plan = preview(tools)
    assert plan.expires_at == start + timedelta(minutes=5)
    times = iter([start] if during_delete else [])
    monkeypatch.setattr(reports_repo, "_now", lambda: next(times, plan.expires_at))
    with pytest.raises(StaleSelection, match="expired"):
        tools.repo.finish(plan, "delete 2")
    with pytest.raises(StaleSelection):
        tools.repo.finish(plan, "delete 2")
    assert len(tools.list_reports()) == 3


def test_concurrent_confirmation_and_retries_return_one_receipt(library: Library) -> None:
    tools = library.current
    plan = preview(tools)
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(tools.repo.finish, plan, "delete 2") for _ in range(2)]
        assert [call.result() for call in calls] == [2, 2]
    later = tools.save_report("Q3", "Forecast", [])
    assert tools.repo.finish(plan, "delete 2") == 2
    assert ids(tools) == {later.id, library.mention_only}
    with transaction(tools.repo.path) as db:
        assert db.execute("SELECT COUNT(*) FROM deletion_receipts").fetchone()[0] == 1


def test_failed_receipt_rolls_back_delete(library: Library) -> None:
    tools = library.current
    plan = preview(tools)
    with transaction(tools.repo.path, write=True) as db:
        db.execute("""CREATE TRIGGER reject_receipt BEFORE INSERT ON deletion_receipts
                      BEGIN SELECT RAISE(ABORT, 'fixture failure'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        tools.repo.finish(plan, "delete 2")
    assert len(tools.list_reports()) == 3
    with pytest.raises(StaleSelection):
        tools.repo.finish(plan, "delete 2")


def test_saved_report_masks_every_free_text_field(reports: ReportsRepo) -> None:
    saved = reports.save("For user@example.org", "Visit 123 Main Street", ["+1 415-555-0199"])
    assert saved.title == "For [REDACTED]"
    with transaction(reports.path) as db:
        row = db.execute("SELECT title, body_md, entities FROM reports").fetchone()
    assert tuple(row) == (saved.title, "Visit [REDACTED]", '["[REDACTED]"]')


def test_save_retries_share_one_row_until_deleted(library: Library) -> None:
    current, other = library.current, library.other
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(t.save_report, "Q3", "Revenue", []) for t in (current, other)]
        first, retry = [job.result() for job in jobs]
    assert first == retry
    assert library.foreign.save_report("Q3", "Revenue", []).id != first.id
    plan = current.request_report_deletion("Q3")
    assert plan and plan.ids == (first.id,)
    assert current.repo.finish(plan, plan.confirmation) == 1
    assert current.save_report("Q3", "Revenue", []).id != first.id


def test_redacted_mention_is_ambiguous(library: Library) -> None:
    for email in ("a@example.test", "b@example.test"):
        library.current.save_report(email[0], f"Client {email}", [])
    assert library.current.request_report_deletion("Client [REDACTED]") is None


def test_only_shown_answer_can_be_saved(analytics: Analytics, reports: ReportsRepo) -> None:
    save = next(t for t in report_tools(reports) if t.name == "save_report")
    assert set(save.args) == {"title", "entities"}
    forged = request(call("save_report", title="November", entities=[], body_md="$999,999"))
    query = request(call("query_metrics", metrics=["revenue"], time_range={"preset": "last_month"}))
    model = Scripted(query, AIMessage(content="November revenue was $635."), forged)
    agent = Agent(analytics, reports, model, InMemorySaver())
    shown = agent.ask("How much revenue did we make last month?")
    assert shown.outcome == "answered"
    agent.ask("Save it.")
    with transaction(reports.path) as db:
        assert [r[0] for r in db.execute("SELECT body_md FROM reports")] == [shown.answer]


def test_withheld_draft_cannot_be_saved(analytics: Analytics, reports: ReportsRepo) -> None:
    wrong = AIMessage(content="Revenue was $999,999.")
    model = Scripted(
        request(call("query_metrics", metrics=["revenue"])), wrong, wrong,
        request(call("save_report", title="Draft", entities=[], body_md=wrong.text)),
    )
    agent = Agent(analytics, reports, model, InMemorySaver())
    shown = agent.ask("How much revenue did we make?")
    assert "999,999" not in shown.answer and "could not be verified" in shown.answer
    agent.ask("Save it.")
    db = sqlite3.connect(reports.path)
    assert all("999,999" not in body for (body,) in db.execute("SELECT body_md FROM reports"))
