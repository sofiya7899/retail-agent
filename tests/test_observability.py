import json
from pathlib import Path

import pytest

from retail_agent.data.offline import SQLiteWarehouse
from retail_agent.observability.display import render_trace
from retail_agent.observability.metrics import summarize
from retail_agent.observability.traces import Event, build_turn, write_turn


def test_trace_links_queries_to_tool_attempt_and_protects_results(tmp_path: Path) -> None:
    events = [
        {"kind": "guard", "decision": "analysis", "prompt_version": "abc"},
        {"kind": "model", "model": "gemini-3.5-flash-lite", "latency_ms": 132,
         "tokens": {"input_tokens": 400, "output_tokens": 20}, "tools": ["explain_difference"]},
        {"kind": "validation", "plan": {"metric": "aov"}},
        *[{"kind": "query", "sql": f"SELECT @region /* {i} */", "params": {
            "region": region, "salt": "SECRET", "extra": "redact@example.org",
        }, "rows": 1, "bytes": 23} for i, region in enumerate(["California", "Texas"])],
        {"kind": "tool", "tool": "explain_difference", "args": {"body_md": "PRIVATE"},
         "result": {"number": "UNLOGGED"}, "error": None},
    ]
    path = tmp_path / "trace.jsonl"
    trace = write_turn(path, "exec", "test", "Compare two states", "abc@example.org",
                       "answered", events=events, latency_ms=1274)
    text = path.read_text(encoding="utf-8")
    assert len(text.splitlines()) == 1 and json.loads(text) == trace
    assert all(v not in text for v in ("SECRET", "PRIVATE", "UNLOGGED", "@example.org"))
    assert trace["tool_calls"][0]["query_indices"] == [0, 1]
    assert trace["pii_leak_blocked"] == ["answer"]
    display = render_trace(trace)
    for term in ("Compare two states", "Plan", "aov", "SQL", "Texas", "SELECT", "REDACTED"):
        assert term in display
    assert render_trace(trace, sql_only=True) == "SELECT @region /* 1 */"
    metrics = summarize([trace])
    assert metrics["estimated_uncached_model_usd"] == pytest.approx(.00017)
    assert metrics["warehouse_bytes_processed"] == 46


def test_metrics_distinguish_retries_and_no_data() -> None:
    def turn(outcome: str, ms: int, *errors: str | None) -> Event:
        events = [{"kind": "tool", "tool": "query_metrics", "error": e} for e in errors]
        return build_turn("alice", "one", "question", "answer", outcome, events, ms)

    stats = summarize([
        turn("answered", 300, "invalid_filter_value", None), turn("error", 800, "warehouse_error"),
        turn("refused", 10), turn("answered", 100, None),
    ])
    assert stats["success_rate"] == .5 and stats["refusal_rate"] == .25
    assert stats["self_correction_success"] == stats["plan_error_rate"] == .5
    assert stats["p50_ms"] == 100 and stats["p95_ms"] == 800
    assert summarize([])["p50_ms"] is None
    assert summarize([turn("refused", 10)])["self_correction_success"] is None
    assert "No turn" in render_trace(None)


def test_repl_trace_and_sql_are_scoped_to_the_current_chat(
    warehouse: "SQLiteWarehouse", tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import AIMessage
    from test_repl import factory

    from retail_agent.identity import load_user
    from retail_agent.repl import run_repl

    model_reply = AIMessage(content="", tool_calls=[{
        "name": "query_metrics", "args": {"metrics": ["revenue"], "dimensions": ["brand"]},
        "id": "q",
    }])
    create = factory(warehouse, model_reply, AIMessage(content="Blue and Amber."))
    outputs = []
    inputs = iter([
        "What are the names of our top brands?", "/trace", "/sql", "/new", "/trace", "/exit",
    ])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    run_repl(load_user("alice"), tmp_path, outputs.append, create)
    trace, sql = outputs[2:4]
    assert all(term in trace for term in ["top brands", "query_metrics", "revenue", "SELECT"])
    assert "order_items" in sql and "@allowed_categories" in sql
    assert "No turn" in outputs[-1]
    record = json.loads((tmp_path / "traces.jsonl").read_text())
    assert record["prompt_version"] != "unavailable"
    assert record["queries"][0]["params"]["allowed_categories"] == ["Jeans"]
