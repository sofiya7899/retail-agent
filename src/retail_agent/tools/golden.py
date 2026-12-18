"""Search curated synthetic examples. Never run their plans or index saved reports."""

import re
from datetime import date
from math import log1p
from pathlib import Path
from typing import Any

import yaml
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Plus

from retail_agent.identity import User
from retail_agent.safety.scrub import scrub_payload
from retail_agent.semantic.plans import DriverQuery, MetricQuery, PlanError, RetentionQuery
from retail_agent.semantic.validate import validate_plan

GOLDEN_DIR = Path("knowledge/golden_trios")
_TOOLS = {
    MetricQuery: "query_metrics",
    DriverQuery: "explain_difference",
    RetentionQuery: "analyze_retention",
}


class GoldenTrio(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    question: str = Field(min_length=1)
    alternatives: list[str] = Field(default_factory=list)
    plans: list[MetricQuery | DriverQuery | RetentionQuery] = Field(min_length=1)
    analyst_report: str = Field(min_length=1)

    def tokens(self) -> list[str]:
        terms = [self.question, *self.alternatives, *(p.purpose for p in self.plans)]
        return _tokens(" ".join(terms))

    def example(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "plans": [
                {"tool": _TOOLS[type(p)], "args": p.model_dump(mode="json", exclude_unset=True)}
                for p in self.plans
            ],
            "analyst_report": self.analyst_report,
        }


def load_trio(path: Path) -> GoldenTrio:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return GoldenTrio.model_validate(scrub_payload(raw))


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]{3,}|q[1-4]\b", text.casefold())


def _authorized(directory: Path, user: User, as_of: date) -> list[GoldenTrio]:
    examples = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            trio = load_trio(path)
            for plan in trio.plans:
                validate_plan(plan, user, as_of)
        except (OSError, ValueError, PlanError, yaml.YAMLError):
            # Reject the entire example, including its prose, if any step is out of scope.
            continue
        examples.append(trio)
    return examples


def golden_tool(user: User, as_of: date, directory: Path = GOLDEN_DIR) -> BaseTool:
    @tool
    def search_golden_trios(query: str) -> dict[str, Any]:
        """Find a synthetic analyst example for a question. Reuse its method only."""
        examples = _authorized(directory, user, as_of)
        documents = [trio.tokens() for trio in examples]
        if not any(documents):
            return {"examples": []}
        # Positive IDF even in a small authorized corpus. Zero score for no overlap.
        scores = BM25Plus(documents, delta=0).get_scores(set(_tokens(query)))
        best = int(scores.argmax())
        # Require at least the score of one unique term in an average-length example.
        if scores[best] < log1p(len(examples)):
            return {"examples": []}
        return {"examples": [examples[best].example()]}

    return search_golden_trios
