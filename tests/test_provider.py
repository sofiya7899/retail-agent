from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from google.genai.errors import ClientError, ServerError
from langchain_core.messages import AIMessage

from retail_agent.agent.models import Models, invoke, retry_delay
from retail_agent.safety.classifier import classify


def limited(seconds: int, window: str = "Minute") -> ClientError:
    return ClientError(429, {"error": {"details": [
        {"retryDelay": f"{seconds}s"}, {"violations": [{"quotaId": f"RequestsPer{window}"}]},
    ]}})


@pytest.mark.parametrize("error", [
    ClientError(400, {}), ClientError(403, {}), ClientError(429, {}),
    limited(2, "Day"), limited(50),
])
def test_bad_request_or_quota_does_not_trigger_a_burst(error: Exception) -> None:
    call = Mock(side_effect=error)
    fallback = Mock()
    with pytest.raises(ClientError):
        invoke(call, fallback)
    call.assert_called_once()
    fallback.assert_not_called()


def test_retry_delay_from_wrapped_sdk_error() -> None:
    error = RuntimeError()
    error.__cause__ = limited(4)
    assert 4 <= retry_delay(error) <= 5


@patch("retail_agent.agent.models.time.sleep")
def test_503_retries_once_and_traces_both_attempts(sleep: Mock) -> None:
    model = Mock(model="test")
    model.bind_tools.return_value = model
    model.invoke.side_effect = [ServerError(503, {"error": {"message": "secret"}}),
                                AIMessage(content="Ready")]
    events = []
    assert Models(model, None, [], events.append).generate([]).text == "Ready"
    assert [e["error"] for e in events] == ["model_http_503", None]
    assert "secret" not in repr(events)
    sleep.assert_called_once()
    assert 4 <= sleep.call_args.args[0] <= 5


@patch("retail_agent.agent.models.time.sleep")
def test_guard_recovers_or_returns_unavailable_after_two_503s(sleep: Mock) -> None:
    model = Mock(model="test")
    error = ServerError(503, {})
    model.with_structured_output.return_value.invoke.side_effect = [
        error, {"parsed": {"decision": "injection"}}, error, error,
    ]
    events = []
    assert classify(model, Path("prompts"), "Test", events.append)[0] == "injection"
    assert classify(model, Path("prompts"), "Test", events.append)[0] == "unavailable"
    assert [e["error"] for e in events] == [
        "classifier_http_503", None, "classifier_http_503", "classifier_http_503",
    ]
    assert sleep.call_count == 2


def test_live_guard_sends_supported_deadline_to_gemini(tmp_path: Path) -> None:
    """Intercept the fully serialized HTTP request, without network or a real key."""
    from retail_agent.agent.models import live_agent
    from retail_agent.config import Settings
    from retail_agent.identity import load_user
    from retail_agent.storage.reports_repo import ReportsRepo

    settings = Settings(_env_file=None, data_dir=tmp_path, gemini_api_key="test-key",
                        gcp_project="test-project", gemini_model="gemini-3.5-flash-lite")
    repo = ReportsRepo(tmp_path / "test.db", "alice", "deadline")
    with live_agent(settings, load_user("alice"), repo, lambda _: None) as app:
        transport = app.classifier.client._api_client._httpx_client
        with patch.object(transport, "send", side_effect=ValueError("offline")) as send:
            classify(app.classifier, Path("prompts"), "Test", lambda _: None)
    send.assert_called_once()
    request = send.call_args.args[0]
    assert request.url.path.endswith(":generateContent")
    assert 10 <= int(request.headers["x-server-timeout"]) <= 30


@patch("retail_agent.agent.models.time.sleep")
def test_screening_uses_backup_once_and_still_fails_closed(sleep: Mock) -> None:
    primary, backup = Mock(model="primary"), Mock(model="backup")
    primary.with_structured_output.return_value.invoke.side_effect = ServerError(503, {})
    backup.with_structured_output.return_value.invoke.side_effect = [
        {"parsed": {"decision": "injection"}}, ServerError(503, {}),
    ]
    events = []
    for expected in ("injection", "unavailable"):
        assert classify(primary, Path("prompts"), "Test", events.append, backup)[0] == expected
    assert [event["model"] for event in events] == ["primary", "backup"] * 2
    assert sleep.call_count == 2
