"""Render only the in-memory trace from the active user and conversation."""

import json
from io import StringIO

from rich.console import Console
from rich.text import Text
from rich.tree import Tree

from .traces import Event


def _dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def render_trace(turn: Event | None, *, sql_only: bool = False) -> str:
    if not turn:
        return "No turn in this conversation yet."
    if sql_only:
        return turn["compiled_sql"][-1] if turn["compiled_sql"] else "No SQL in this turn."
    tree = Tree(Text(f"Turn {turn['trace_id']} · {turn['outcome']} · {turn['latency_ms']} ms"))
    tree.add(Text(f"Question: {turn['question']}"))
    tree.add(Text(f"Guard: {turn['guard_decision']} · prompt {turn['prompt_version'][:12]}"))
    for call in turn["model_calls"]:
        name = call["model"]
        label = call.get("error") or ", ".join(call.get("tools", [])) or "response"
        tree.add(Text(f"{name} · {call['latency_ms']} ms · {label} · {_dump(call.get('tokens'))}"))
    for tool in turn["tool_calls"]:
        step = tool["attempt"]
        status = tool.get("error") or tool["validation"]
        branch = tree.add(Text(f"{step}. {tool['tool']} · {status}"))
        plan = next((p["plan"] for p in turn["plans"] if p["attempt"] == step and p.get("plan")), None)
        branch.add(Text(f"Plan: {_dump(plan or tool.get('args', {}))}"))
        for event in turn["plans"]:
            if event["attempt"] == step and event.get("issues"):
                branch.add(Text(", ".join(event["issues"])))
        for index in tool["query_indices"]:
            job = turn["queries"][index]
            sql = branch.add(Text(f"SQL · {job['rows']} rows · {job['bytes']} bytes"))
            sql.add(Text(job["sql"]))
            sql.add(Text(f"Parameters: {_dump(job['params'])}"))
    if turn["pii_leak_blocked"]:
        tree.add(Text("Personal data redacted from " + ", ".join(turn["pii_leak_blocked"])))
    tree.add(Text(f"Answer: {turn['final_answer']}"))
    buffer = StringIO()
    Console(file=buffer, width=100, color_system=None).print(tree)
    return buffer.getvalue().rstrip()
