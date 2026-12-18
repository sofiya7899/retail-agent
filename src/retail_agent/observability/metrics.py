"""Aggregate local traces, estimating standard uncached model spend before allowances."""

import argparse
import json
from itertools import chain
from math import ceil
from pathlib import Path

from .traces import Event


# USD per million text tokens, standard tier https://aistudio.google.com/docs/pricing
def _price(call: Event, stamp: str) -> float | None:
    rates = {
        "gemini-3.8-flash": (0.75, 3.75) if stamp[:10] < "2027-01-01" else (1.50, 7.50),
        "gemini-3.5-flash-lite": (0.30, 2.50),
    }
    model = call["model"].removeprefix("models/")
    usage = call.get("tokens")
    if not usage or model not in rates:
        return None
    incoming, outgoing = rates[model]
    return (usage["input_tokens"] * incoming + usage["output_tokens"] * outgoing) / 1e6


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _corrections(turn: Event) -> tuple[int, int]:
    """Count turns with a failed analytical plan and a subsequent valid one."""
    failed, recovered = 0, 0
    for step in turn["tool_calls"]:
        if step["tool"] not in {"query_metrics", "analyze_retention", "explain_difference"}:
            continue
        if step.get("error"):
            failed = 1
        elif failed:
            recovered = 1
    return failed, int(recovered and turn["outcome"] == "answered")


def summarize(turns: list[Event]) -> Event:
    steps = list(chain.from_iterable(t["tool_calls"] for t in turns))
    attempts = [s for s in steps if s["tool"] in {
        "query_metrics", "analyze_retention", "explain_difference"
    }]
    changes = [_corrections(t) for t in turns]
    latencies = sorted(t["latency_ms"] for t in turns if "latency_ms" in t)
    costs = [_price(c, t["timestamp"]) for t in turns for c in t["model_calls"]]
    return {
        "turns": len(turns),
        "success_rate": _rate(sum(t["outcome"] == "answered" for t in turns), len(turns)),
        "refusal_rate": _rate(sum(t["outcome"] == "refused" for t in turns), len(turns)),
        "plan_error_rate": _rate(sum(bool(t.get("error")) for t in attempts), len(attempts)),
        "self_correction_success": _rate(sum(r for _, r in changes), sum(f for f, _ in changes)),
        "avg_tool_calls": _rate(len(steps), len(turns)),
        "p50_ms": latencies[ceil(len(latencies) * .5) - 1] if latencies else None,
        "p95_ms": latencies[ceil(len(latencies) * .95) - 1] if latencies else None,
        "estimated_uncached_model_usd": round(sum(c for c in costs if c is not None), 6),
        "unpriced_model_calls": costs.count(None),
        "warehouse_bytes_processed": sum(q["bytes"] for t in turns for q in t["queries"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path(".data/traces.jsonl"))
    args = parser.parse_args()
    try:
        lines = args.path.read_text(encoding="utf-8").splitlines()
        print(json.dumps(summarize([json.loads(s) for s in lines if s.strip()]), indent=2))
    except (OSError, KeyError, TypeError, ValueError):
        parser.error("Provide a readable JSONL turn log.")


if __name__ == "__main__":
    main()
