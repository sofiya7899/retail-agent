"""Hard per-turn caps, also enforced between calls in one model response."""

from dataclasses import dataclass

from .state import State


@dataclass(frozen=True)
class Budget:
    max_tool_calls: int = 10
    max_failed_plans: int = 3

    def __post_init__(self) -> None:
        if not (1 <= self.max_tool_calls <= 10 and 1 <= self.max_failed_plans <= 3):
            raise ValueError("Invalid tool or failure limit")

    def exhausted(self, state: State) -> bool:
        return (
            state["tool_calls"] >= self.max_tool_calls
            or state["failures"] >= self.max_failed_plans
        )

    def stop(self, state: State) -> State:
        if state["failures"] >= self.max_failed_plans:
            reason = f"{state['failures']} consecutive unsuccessful attempts"
        else:
            reason = f"{self.max_tool_calls} tool calls"
        return State(
            answer=f"I stopped after {reason}. Try a narrower period or fewer breakdowns.",
            outcome="budget_exhausted",
        )
