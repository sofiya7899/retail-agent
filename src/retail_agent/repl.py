"""Interactive shell with one active conversation per local user."""

import sqlite3
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from .agent.graph import Agent
from .agent.models import MissingSettings
from .agent.state import Observe, TurnResult
from .confirmation import ask_confirmation
from .identity import User
from .observability.display import render_trace
from .observability.traces import Event, write_turn
from .safety.scrub import scrub_text
from .storage.reports_repo import ReportsRepo

type AgentFactory = Callable[[ReportsRepo, Observe], AbstractContextManager[Agent]]
type Output = Callable[[str], None]
HELP = "/help  Show commands\n/new  Start a conversation\n/reports  List saved reports\n/trace  Inspect the last turn\n/sql  Show its last query\n/exit  Quit"


def show_reports(repo: ReportsRepo, output: Output) -> None:
    try:
        summaries = repo.list_reports()
    except sqlite3.Error:
        output("Could not load reports.")
        return
    if not summaries:
        output("No saved reports.")
    for item in summaries:
        output(f"{item.id[:12]}  {item.created_at.date()}  {scrub_text(item.title)}")


def run_turn(
    question: str, repo: ReportsRepo, trace_path: Path, output: Output, factory: AgentFactory
) -> Event | None:
    started = perf_counter()
    events: list[dict[str, Any]] = []
    try:
        with factory(repo, events.append) as agent:
            result = agent.ask(question, confirm=ask_confirmation)
    except MissingSettings as exc:
        result = TurnResult(str(exc), "error", 0)
    except KeyboardInterrupt:
        result = TurnResult("Turn interrupted. Check /reports for saved changes.", "cancelled", 0)
    except Exception:  # noqa: BLE001 - shield the shell from provider errors and their payloads
        result = TurnResult("Could not complete the request. Please try again.", "error", 0)
    output(result.answer)
    try:
        return write_turn(
            trace_path, repo.owner, repo.conversation_id, question, result.answer, result.outcome,
            events=events, latency_ms=round((perf_counter() - started) * 1000),
        )
    except OSError:
        output("Could not write the turn trace.")


def run_repl(user: User, data_dir: Path, output: Output, factory: AgentFactory) -> None:
    path = data_dir / "reports.sqlite3"
    repo = ReportsRepo(path, user.user_id, uuid4().hex)
    output(f"Retail agent for {user.user_id}. Type /help for commands.")
    last = None
    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        match question.casefold():
            case "/exit":
                break
            case "/help":
                output(HELP)
            case "/new":
                repo = ReportsRepo(path, user.user_id, uuid4().hex)
                last = None
                output("Started a new conversation.")
            case "/sql" | "/trace":
                output(render_trace(last, sql_only=question.casefold() == "/sql"))
            case "/reports":
                show_reports(repo, output)
            case _:
                last = run_turn(question, repo, data_dir / "traces.jsonl", output, factory)
