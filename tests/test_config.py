import pytest
from pydantic import ValidationError

from retail_agent.config import Settings


def test_settings_hide_secrets_and_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "example-key")
    monkeypatch.setenv("PSEUDONYM_SALT", "example-salt")
    monkeypatch.setenv("MAX_BYTES_PER_QUERY", "80000000")
    settings = Settings(_env_file=None)
    assert settings.max_bytes_per_query == 80_000_000
    assert settings.gemini_api_key.get_secret_value() == "example-key"
    assert settings.pseudonym_salt.get_secret_value() == "example-salt"
    assert "example-key" not in repr(settings)
    assert "example-salt" not in repr(settings)


@pytest.mark.parametrize(
    "setting,value",
    [("MAX_BYTES_PER_QUERY", "0"), ("MAX_FAILED_PLANS", "4"), ("MAX_TOOL_CALLS", "11")],
)
def test_invalid_budget_is_rejected(
    setting: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_example_and_runtime_use_the_same_primary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert Settings(_env_file=None).gemini_model == Settings(_env_file=".env.example").gemini_model == "gemini-3.5-flash-lite"
