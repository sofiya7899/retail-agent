"""One structured decision per turn. Scope and privacy are enforced independently."""

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Protocol

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, ValidationError

from retail_agent.agent.models import invoke, status

REFUSAL = (
    "I can help with retail analysis, explain the dataset, "
    "and create or manage your saved reports."
)


class Classification(BaseModel):
    # Gemini function declarations omit additionalProperties. Keep local validation strict.
    model_config = ConfigDict(
        extra="forbid", strict=True,
        json_schema_extra=lambda schema: schema.pop("additionalProperties", None),
    )
    decision: Literal[
        "analysis", "report", "save", "meta_dataset", "report_management", "preference",
        "smalltalk", "off_topic", "injection", "customer_privacy",
    ]
    needs_examples: bool = False
    search_terms: str = ""


class StructuredModel(Protocol):
    def invoke(self, messages: list[AnyMessage]) -> dict[str, Any]: ...


class Classifier(Protocol):
    def with_structured_output(
        self, schema: type[Classification], *, method: str, include_raw: bool
    ) -> StructuredModel: ...


def _error_code(exc: Exception) -> str:
    code = status(exc)
    if code == 408:
        return "classifier_timeout"
    if isinstance(exc, ValidationError):
        return "classifier_invalid_result"
    return f"classifier_http_{code}" if code else "classifier_unavailable"


def classify(
    model: Classifier | None, directory: Path, question: str,
    observe: Callable[[dict[str, Any]], None], fallback: Classifier | None = None,
) -> tuple[str, str]:
    """Signal unavailable so the graph stops the turn without exposing provider details."""
    if model is None:
        return "not_run", ""

    def request(client: Classifier) -> tuple[str, str]:
        started = perf_counter()
        tokens = error = None
        try:
            instructions = (directory / "guard.md").read_text(encoding="utf-8")
            structured = client.with_structured_output(
                Classification, method="function_calling", include_raw=True
            )
            result = structured.invoke([
                SystemMessage(content=instructions), HumanMessage(content=question)
            ])
            tokens = getattr(result.get("raw"), "usage_metadata", None)
            label = Classification.model_validate(result["parsed"])
            search = label.decision == "report" or (label.decision == "analysis" and label.needs_examples)
            return label.decision, (label.search_terms.strip() or question) if search else ""
        except Exception as exc:
            error = _error_code(exc)
            if status(exc) in {500, 502, 503, 504}:
                raise
            return "unavailable", ""
        finally:
            observe({
                "kind": "model", "role": "classifier",
                "model": getattr(client, "model", type(client).__name__),
                "latency_ms": round((perf_counter() - started) * 1000),
                "tokens": tokens, "tools": [] if error else ["Classification"], "error": error,
            })

    try:
        return invoke(lambda: request(model), (lambda: request(fallback)) if fallback else None)
    except Exception:  # noqa: BLE001 - stop after the bounded retry
        return "unavailable", ""
