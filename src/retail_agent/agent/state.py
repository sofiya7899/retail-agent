"""Only serializable messages and turn counters cross graph checkpoints."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, ToolCall

from retail_agent.storage.reports_repo import DeletionPlan

type Observe = Callable[[dict[str, Any]], None]
type Confirm = Callable[[DeletionPlan], str | None]


@dataclass(frozen=True)
class TurnResult:
    answer: str
    outcome: str
    tool_calls: int


class State(TypedDict, total=False):
    history: list[AnyMessage]
    verified_answer: str
    messages: list[AnyMessage]
    pending: list[ToolCall]
    dispatch: list[AnyMessage]
    deletion: dict[str, Any] | None
    tool_calls: int
    search_query: str
    examples: str
    decision: str
    as_of: str
    revised: bool
    repair: dict[str, Any] | None
    corrections: list[list[str]]
    final_only: bool
    seeded: list[dict[str, Any]]
    evidence: Literal["none", "failed", "verified"]
    failures: int
    answer: str
    outcome: str
