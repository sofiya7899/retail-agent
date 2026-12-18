"""Small synchronous model boundary shared by Gemini and injected chat models."""

import random
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

from langchain_core.exceptions import ModelTimeoutError
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import BaseTool

from retail_agent.config import Settings
from retail_agent.identity import User
from retail_agent.storage.reports_repo import ReportsRepo

from .budget import Budget
from .state import Observe

if TYPE_CHECKING:
    from .graph import Agent


def status(exc: Exception) -> int | None:
    for source in (exc, exc.__cause__, exc.__context__):
        code = getattr(source, "code", None)
        if isinstance(code, int) and 400 <= code <= 599:
            return int(code)
    return 408 if isinstance(exc, (TimeoutError, ModelTimeoutError)) else None


def retry_delay(exc: Exception) -> float | None:
    """Never replay bad requests or blindly consume quota. Defer long waits to the caller."""
    code = status(exc)
    if code not in {408, 429, 500, 502, 503, 504} and not isinstance(exc, ConnectionError):
        return None
    delay = 0.0
    for source in (exc, exc.__cause__, exc.__context__):
        headers = getattr(getattr(source, "response", None), "headers", {})
        try:
            delay = max(delay, float(headers.get("retry-after", 0)))
            details = getattr(source, "details", None) or []
            if isinstance(details, dict):
                details = details.get("error", details).get("details", [])
            for detail in details:
                if isinstance(detail, dict) and any(
                    "perday" in str(v.get("quotaId", "")).lower()
                    for v in detail.get("violations", []) if isinstance(v, dict)
                ):
                    return None
                if isinstance(detail, dict) and "retryDelay" in detail:
                    delay = max(delay, float(str(detail["retryDelay"]).removesuffix("s")))
        except (ValueError, TypeError):
            return None
    if delay > 10 or (code == 429 and not delay):
        return None
    # Give an overloaded endpoint more time without increasing the retry budget.
    return max(4.0 if code == 503 else 1.0, delay) + random.uniform(0, 1)


def invoke[T](call: Callable[[], T], fallback: Callable[[], T] | None = None) -> T:
    try:
        return call()
    except Exception as exc:
        delay = retry_delay(exc)
        if delay is None:
            if fallback is None or status(exc) not in (404, None):
                raise
        else:
            time.sleep(delay)
    return (fallback or call)()


class BoundModel(Protocol):
    def invoke(self, messages: list[AnyMessage]) -> AIMessage: ...


class ChatModel(Protocol):
    def bind_tools(self, tools: list[BaseTool]) -> BoundModel: ...


class Models:
    def __init__(
        self, primary: ChatModel, fallback: ChatModel | None, tools: list[BaseTool],
        observe: Observe,
    ) -> None:
        self.observe = observe
        self.public_fields = {
            t.name: set(t.args) - {"body_md", "state", "entities"} for t in tools
        }
        self.names = set(self.public_fields)
        self.bound = [
            (getattr(model, "model", type(model).__name__), model.bind_tools(tools))
            for model in (primary, fallback) if model is not None
        ]

    def _invoke(self, name: str, model: BoundModel, messages: list[AnyMessage]) -> AIMessage:
        started = perf_counter()
        response = None
        error = None
        try:
            result = model.invoke(messages)
            if not (result.text.strip() or result.tool_calls or result.invalid_tool_calls):
                raise ValueError("Empty model response")
            response = result
            return result
        except Exception as exc:
            code = status(exc)
            error = f"model_http_{code}" if code else "model_error"
            raise
        finally:
            calls = response.tool_calls if response else []
            self.observe({
                "kind": "model", "role": "agent", "model": name,
                "latency_ms": round((perf_counter() - started) * 1000),
                "tokens": response.usage_metadata if response else None,
                "tools": [c["name"] if c["name"] in self.names else "unknown" for c in calls],
                "error": error,
            })

    def generate(self, messages: list[AnyMessage]) -> AIMessage | None:
        def primary() -> AIMessage:
            return self._invoke(*self.bound[0], messages)

        def fallback() -> AIMessage:
            result = self._invoke(*self.bound[1], messages)
            self.bound.reverse()
            return result

        try:
            return invoke(primary, fallback if len(self.bound) > 1 else None)
        except Exception:  # noqa: BLE001 - never disclose provider diagnostics
            return None


class MissingSettings(ValueError):
    """Safe configuration error for display in the CLI."""


@contextmanager
def live_agent(
    settings: Settings, user: User, reports: ReportsRepo, observe: Observe
) -> Iterator["Agent"]:
    if not settings.gemini_api_key.get_secret_value().strip() or not settings.gcp_project.strip():
        raise MissingSettings("Set GEMINI_API_KEY and GCP_PROJECT in .env to run analytics.")

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langgraph.checkpoint.sqlite import SqliteSaver

    from retail_agent.data.bigquery import BigQueryWarehouse
    from retail_agent.tools.analytics import Analytics

    from .graph import Agent

    def gemini(name: str, timeout: int = 30) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=name, api_key=settings.gemini_api_key, vertexai=False,
            use_interactions_api=False, retries=1, request_timeout=timeout,
        )

    analytics = Analytics(
        BigQueryWarehouse(settings.gcp_project, settings.max_bytes_per_query),
        user, datetime.now(UTC).date(), settings.pseudonym_salt.get_secret_value(),
    )
    primary = gemini(settings.gemini_model)
    backup = settings.gemini_fallback_model
    fallback = gemini(backup) if backup and backup != settings.gemini_model else None
    guard = settings.gemini_classifier_model
    guard_fallback = gemini(backup, timeout=12) if backup and backup != guard else None
    path = settings.data_dir / "checkpoints.sqlite3"
    with SqliteSaver.from_conn_string(str(path)) as checkpoints:
        yield Agent(
            analytics, reports, primary, checkpoints, fallback=fallback,
            classifier=gemini(guard, timeout=12), classifier_fallback=guard_fallback,
            budget=Budget(settings.max_tool_calls, settings.max_failed_plans), observe=observe,
        )
