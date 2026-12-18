import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


def test_installed_module_starts_and_exits(tmp_path: Path) -> None:
    run = subprocess.run(
        [sys.executable, "-m", "retail_agent", "--user", "alice"],
        input="/help\n/reports\n/new\n/exit\n",
        env={**os.environ, "DATA_DIR": str(tmp_path), "PYTHONPATH": str(Path("src").resolve())},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "/reports" in run.stdout
    assert "No saved reports." in run.stdout
    assert "Started a new conversation." in run.stdout


def test_gemini_binds_real_schemas_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langchain_core.messages import AIMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    from retail_agent.agent.models import live_agent
    from retail_agent.config import Settings
    from retail_agent.identity import load_user
    from retail_agent.storage.reports_repo import ReportsRepo

    settings = Settings(
        _env_file=None, data_dir=tmp_path, gemini_api_key="test-key",
        gcp_project="test-project", pseudonym_salt="sample",
    )
    reports = ReportsRepo(tmp_path / "reports.db", "alice", "one")
    invoke = Mock(side_effect=[
        AIMessage(content="", tool_calls=[{
            "name": "Classification", "args": {"decision": "smalltalk"}, "id": "guard"
        }]),
        AIMessage(content="Ready"),
    ])
    monkeypatch.setattr(ChatGoogleGenerativeAI, "invoke", invoke)
    with live_agent(settings, load_user("alice"), reports, Mock()) as agent:
        assert agent.ask("Hello").answer == "Ready"
    tools = {item["function"]["name"]: item["function"] for item in invoke.call_args.kwargs["tools"]}
    assert "metrics" in tools["query_metrics"]["parameters"]["properties"]
    assert "inactivity_days" in tools["analyze_retention"]["parameters"]["properties"]
    assert "segment_a" in tools["explain_difference"]["parameters"]["properties"]
    assert set(tools["save_report"]["parameters"]["properties"]) == {"title", "entities"}
    assert "request_report_deletion" in tools and "finish" not in tools
    assert (tmp_path / "checkpoints.sqlite3").exists()
