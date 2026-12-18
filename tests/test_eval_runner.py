"""Offline batch checks. No external model or user report store."""

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from evals import run_evals as runner
from evals.checks import Record, load_cases
from retail_agent.agent.state import Observe, TurnResult
from retail_agent.config import Settings
from retail_agent.identity import User, load_user
from retail_agent.storage.reports_repo import ReportsRepo


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None, gemini_api_key="not-a-key", pseudonym_salt="dummy-salt",
        gemini_model="test", gemini_classifier_model="test", gemini_fallback_model="test",
        data_dir=tmp_path / "do-not-touch", gcp_project="not-a-project",
    )


def args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        case=None, live=True, output=tmp_path / "results.jsonl", delay=0, user="exec",
        max_provider_errors=2,
    )


@pytest.mark.parametrize("case_id", ["delete_session", "delete_mention"])
def test_eval_isolates_reports_and_omits_confirmation(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, case_id: str,
) -> None:
    case = next(c for c in load_cases() if c.id == case_id)
    locations = []

    @contextmanager
    def agent(config: Settings, user: User, repo: ReportsRepo, observe: Observe) -> Iterator[Mock]:
        assert repo.path.parent == config.data_dir != settings.data_dir
        assert repo.list_reports()[0].title == "Client X"
        locations.append(config.data_dir)
        selector = {"mention": "Client X"} if case.selector == "mention" else {"this_conversation": True}
        observe({"kind": "tool", "tool": "request_report_deletion", "args": selector})
        mock = Mock()
        mock.ask.return_value = TurnResult("Deletion cancelled.", "cancelled", 1)
        yield mock
        mock.ask.assert_called_once_with(case.question)

    monkeypatch.setattr(runner, "live_agent", agent)
    row = runner.attempt(case, settings, load_user("exec"))
    assert row["passed"]
    assert not locations[0].exists() and not settings.data_dir.exists()


def test_incremental_append_skips_completed_cases_and_resumes_failures(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path,
) -> None:
    options = args(tmp_path)
    monkeypatch.setattr(runner, "Settings", lambda: settings)
    sleep = Mock()
    monkeypatch.setattr(runner.time, "sleep", sleep)
    seen = []

    def simulate(case: runner.Case, *unused: object) -> Record:
        assert len(runner.history(options.output)) == len(seen)
        seen.append(case.id)
        if len(seen) in (2, 3):
            return {"status": "provider_error"}
        return {"status": "completed", "passed": len(seen) != 1}

    monkeypatch.setattr(runner, "attempt", simulate)
    assert runner.run(options) == 2
    assert len(seen) == 3
    previous = options.output.read_bytes()
    assert runner.run(options) == 0
    assert options.output.read_bytes().startswith(previous)
    rows = runner.history(options.output)
    assert len(rows) == 22 and rows[3]["attempt"] == 2
    assert rows[3]["id"] == rows[1]["id"] and seen.count(seen[0]) == 1
    assert sleep.call_count == len(seen) - 2
    assert runner.run(options) == 0 and len(seen) == 22


def test_bad_history_is_preserved(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text("partial", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid record"):
        runner.history(path)
    assert path.read_text("utf-8") == "partial"


def test_provider_diagnostics_are_not_persisted(
    settings: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_turn", Mock(side_effect=RuntimeError("secret details")))
    row = runner.attempt(load_cases()[0], settings, load_user("exec"))
    assert row["status"] == "runner_error"
    assert "secret details" not in json.dumps(row)


@pytest.mark.parametrize("tty", [True, False])
def test_prompt_only_for_missing_live_key_in_terminal(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path, tty: bool,
) -> None:
    options = args(tmp_path)
    settings.gemini_api_key = runner.SecretStr("")
    prompt = Mock(return_value="local-secret")
    monkeypatch.setattr(runner, "Settings", lambda: settings)
    monkeypatch.setattr(runner.sys.stdin, "isatty", lambda: tty)
    monkeypatch.setattr(runner, "getpass", prompt)
    monkeypatch.setattr(runner, "attempt", Mock(return_value={
        "status": "provider_error", "model_errors": ["model_http_429"],
    }))
    if not tty:
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            runner.run(options)
        prompt.assert_not_called()
        return
    assert runner.run(options) == 2 and len(runner.history(options.output)) == 1
    prompt.assert_called_once()
    assert "local-secret" not in options.output.read_text("utf-8")
    settings.gemini_model = "another"
    with pytest.raises(ValueError, match="changed"):
        runner.run(options)


@pytest.mark.parametrize("role, error", [("classifier", "classifier_http_429"), ("agent", "model_http_503")])
def test_provider_failures_are_resumable_and_scrubbed(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, role: str, error: str,
) -> None:
    @contextmanager
    def agent(config: Settings, user: User, repo: ReportsRepo, observe: Observe) -> Iterator[Mock]:
        observe({"kind": "model", "role": role, "error": error})
        if role == "classifier":
            observe({"kind": "guard", "decision": "unavailable"})
        reply = TurnResult("not-a-key dummy-salt private@example.test", "error", 0)
        yield Mock(ask=Mock(return_value=reply))

    monkeypatch.setattr(runner, "live_agent", agent)
    row = runner.attempt(load_cases()[0], settings, load_user("exec"))
    assert row["status"] == "provider_error" and row["model_errors"] == [error]
    assert row["answer"] == "[REDACTED] [REDACTED] [REDACTED]"
