"""Load runtime settings once at the application boundary."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_classifier_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = ""
    gcp_project: str = ""
    max_bytes_per_query: int = Field(1_000_000_000, gt=0)
    max_failed_plans: int = Field(3, ge=1, le=3)
    max_tool_calls: int = Field(10, ge=1, le=10)
    pseudonym_salt: SecretStr = SecretStr("")
    data_dir: Path = Path(".data")
