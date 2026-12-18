"""One private JSONL record per turn. Tool result rows never go to the log."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from retail_agent.safety.scrub import scrub_text

type Event = dict[str, Any]
_PRIVATE = {
    "salt", "pseudonym_salt", "api_key", "gemini_api_key", "authorization", "password",
    "secret", "token", "body_md", "result", "content", "entities",
}


def _safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            scrub_text(str(key)): _safe(item) for key, item in value.items()
            if str(key).casefold() not in _PRIVATE
        }
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    return scrub_text(value) if isinstance(value, str) else value


def _index(log: list[Event]) -> tuple[list[Event], list[Event], list[Event]]:
    """ToolNode dispatches serially. A driver call can own several warehouse jobs."""
    plans, queries, tools = [], [], []
    for event in log:
        kind = event["kind"]
        if kind in {"validation", "failure", "query"}:
            event["attempt"] = len(tools) + 1
            (queries if kind == "query" else plans).append(event)
        elif kind == "tool":
            attempt = len(tools) + 1
            event["attempt"] = attempt
            event["query_indices"] = [i for i, q in enumerate(queries) if q["attempt"] == attempt]
            event.setdefault("validation", "error" if event.get("error") else "ok")
            tools.append(event)
    return plans, queries, tools


def build_turn(
    user: str, conversation_id: str, question: str, answer: str, outcome: str,
    events: list[Event], latency_ms: int,
) -> Event:
    log = _safe(events)
    guard = next((e for e in log if e["kind"] == "guard"), {})
    plans, queries, tools = _index(log)
    blocked = [e.get("source") for e in log if e["kind"] == "pii_leak_blocked"]
    if scrub_text(answer) != answer and "answer" not in blocked:
        blocked.append("answer")
    return {
        "trace_id": uuid4().hex,
        "timestamp": datetime.now(UTC).isoformat(),
        "user": scrub_text(user),
        "conversation_id": conversation_id,
        "prompt_version": guard.get("prompt_version", "unavailable"),
        "guard_decision": guard.get("decision", "not_run"),
        "question": scrub_text(question),
        "model_calls": [e for e in log if e["kind"] == "model"],
        "tool_calls": tools,
        "plans": plans,
        "validation_errors": [e["error"] for e in tools if e.get("error")],
        "compiled_sql": [query["sql"] for query in queries],
        "queries": queries,
        "pii_leak_blocked": blocked,
        "verification": [e["action"] for e in log if e["kind"] == "verification"],
        "final_answer": scrub_text(answer),
        "latency_ms": latency_ms,
        "outcome": outcome,
    }


def write_turn(
    path: Path, user: str, conversation_id: str, question: str, answer: str, outcome: str,
    *, events: list[Event] | None = None, latency_ms: int = 0,
) -> Event:
    record = build_turn(user, conversation_id, question, answer, outcome, events or [], latency_ms)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record
