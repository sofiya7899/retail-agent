"""Check explicit financial claims and customer aliases before releasing an answer."""

import json
import re
from datetime import date
from difflib import get_close_matches
from itertools import pairwise
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage

from retail_agent.analysis.claims import evidence
from retail_agent.semantic.catalog import DIMENSIONS

from .kpi import render_kpis, report_issue
from .state import State
from .tables import render_rows, russian

ANALYSIS = {"query_metrics", "analyze_retention", "explain_difference"}
_ALIAS = re.compile(r"\bCUST-[a-zA-Z0-9]+\b", re.IGNORECASE)


def _keeps_filter(item: dict, new: dict, suggestions: list[str]) -> bool:
    if item.get("dimension") != new.get("dimension") or item.get("op", "eq") != new.get("op", "eq"):
        return False
    old, value = item.get("value"), new.get("value")
    if old == value:
        return True
    if isinstance(old, list) and isinstance(value, list):
        before, after = set(map(str, old)), set(map(str, value))
        removed, added = before - after, after - before
        if not removed and not added:
            return True
        if len(removed) != 1 or len(added) != 1:
            return False
        old, value = removed.pop(), added.pop()
    return isinstance(old, str) and value in get_close_matches(old, suggestions)


def check_retry(state: State, args: dict, result: dict) -> dict | None:
    """Keep the request's population and dates while repairing the first failed plan."""
    pending = state.get("repair")
    if error := result.get("error"):
        if pending:
            return pending
        return {
            "args": args if isinstance(args.get("filters", []), list) else {},
            "suggestions": result.get("suggestions", []) if error == "invalid_filter_value" else [],
            "windows": ["time_range", "period_a", "period_b"]
            if error not in {"period_out_of_range", "invalid_arguments"} else [],
        }
    if not pending:
        return None
    filters = [item for item in args.get("filters", []) if isinstance(item, dict)]
    original = pending["args"]
    changed = any(
        not any(_keeps_filter(item, new, pending["suggestions"]) for new in filters)
        for item in original.get("filters") or [] if isinstance(item, dict)
    )
    if changed or any(original.get(k) and original[k] != args.get(k) for k in pending["windows"]):
        return pending
    return None


def facts(state: State) -> list[dict[str, Any]]:
    results = list(state.get("seeded") or [])
    for msg in state["messages"]:
        if isinstance(msg, ToolMessage) and msg.name in ANALYSIS:
            value = json.loads(msg.text)
            if not value.get("error"):
                results.append(value)
    return results


def is_report(state: State) -> bool:
    if state["decision"] == "report":
        return True
    question = state["messages"][1].text
    return state["decision"] in {"analysis", "not_run"} and bool(re.search(
        r"\b(?:report\s+(?:for|with|on)|(?:a|quarterly|q[1-4])\s+report|отч[её]т)\b",
        question, re.IGNORECASE,
    ))


def _wrong_group(answer: str, results: list[dict]) -> bool:
    """Bind the first amount after an explicit row label to that group's evidence."""
    groups: dict[str, list[dict]] = {}
    for result in results:
        for row in result.get("rows", []):
            for key, label in row.items():
                if key in DIMENSIONS and isinstance(label, str):
                    groups.setdefault(label.casefold(), []).append(row)
    text = answer.replace("**", "")
    for label, cell in pairwise(re.split(r"[|:\n]|\.\s+", text)):
        cell = cell.strip()
        rows = groups.get(label.strip(" -\t").casefold())
        if (rows and (claims := evidence(cell, [])[1]) and cell.startswith(claims[0])
                and evidence(claims[0], rows)[1]):
            return True
    return False


def _issue(state: State, answer: str) -> str:
    results = facts(state)
    if state["decision"] == "save":
        return "Use save_report for the last verified answer. Only a tool receipt can confirm a save."
    if is_report(state) and (issue := report_issue(
        state["messages"][1].text, answer, results, date.fromisoformat(state["as_of"])
    )):
        return issue
    if not results and state["decision"] == "analysis" and re.search(r"\d", answer):
        return "Run an analytical tool before reporting quantitative results."
    aliases = set(_ALIAS.findall(answer))
    allowed = {r["customer"] for data in results for r in data.get("rows", []) if "customer" in r}
    if aliases - allowed or (state["decision"] == "customer_privacy" and not aliases):
        return ("Use query_metrics for a pseudonymous customer ranking by revenue. "
                "Explain the policy and copy only returned CUST- identifiers.")
    if not results and state["decision"] in {"report_management", "preference", "smalltalk"}:
        return ""
    if _wrong_group(answer, results):
        return "Check each labeled amount against the matching group in the tool results."
    _, misses, _ = evidence(answer, results)
    if misses:
        return ("Check the following unsupported values against current tool results: "
                + ", ".join(misses[:6]) + ". Keep USD, signs and units. Omit unsupported claims.")
    return ""


def private_ranking(state: State) -> str:
    """Never associate user-supplied names with a returned customer alias."""
    for result in reversed(facts(state)):
        rows = [r for r in result.get("rows", []) if "customer" in r and "revenue" in r
                and r.get("comparison", "current") == "current"]
        if not rows:
            continue
        ru = bool(re.search("[а-яё]", state["messages"][1].text, re.IGNORECASE))
        policy = ("Имена и контакты скрыты. Ниже указана выручка по псевдонимам."
                  if ru else "Names and contact details are private. Revenue by customer alias follows.")
        start, end = result["window"]
        scope = ", ".join(result["scope"])
        if scope == "*":
            scope = "Все категории" if ru else "All categories"
        lines = [policy, f"{scope} · {start} – {end} · USD"]
        return "\n".join([*lines, *(f"- {r['customer']}  ${r['revenue']:,.2f}" for r in rows)])
    return ""


def fallback(state: State) -> str:
    """When the narrative fails review, show the checked query results rendered by Python."""
    if state["decision"] not in {"analysis", "report", "not_run"}:
        return ""
    question = state["messages"][1].text
    results = facts(state)
    if is_report(state):
        # A report shows only the requested quarter's comparison, never another period.
        kpis = render_kpis(question, results)
        results = []
        tables = [kpis] if kpis else []
    else:
        tables = []
    for result in results:
        if not result.get("rows"):
            continue
        table = (render_kpis(question, [result]) if result.get("baseline")
                 else render_rows(question, result))
        if table:
            tables.append(table)
    if not tables:
        return ""
    note = ("Текстовое пояснение не прошло проверку, поэтому показаны только проверенные "
            "результаты запросов." if russian(question) else
            "The written explanation could not be verified, so only the checked query results "
            "are shown.")
    return "\n\n".join([note, *tables[-3:]])


def _withhold(state: State, message: str) -> State:
    if table := fallback(state):
        return State(answer=table, outcome="answered")
    return State(answer=message, outcome="error")


def verify(state: State, answer: str) -> State:
    if state["evidence"] == "failed":
        # A drill-down can be sparse even when its parent aggregate was publishable.
        # Keep the error active until a revised analytical plan actually succeeds.
        last = next((msg for msg in reversed(state["messages"])
                     if isinstance(msg, ToolMessage) and msg.name in ANALYSIS), None)
        if not state["revised"] and last and json.loads(last.text).get("error") in {
            "empty_result", "scope_changed", "invalid_filter_value"
        }:
            feedback = HumanMessage(content=(
                "The last analysis was empty or had a filter or scope error. Recheck with a revised "
                "analytical call. Use the suggested spelling if clear. Keep the requested filters, "
                "population and dates. State which detail is unavailable. Never report it as zero."
            ))
            return State(messages=[*state["messages"], feedback], revised=True)
        return _withhold(state, "I couldn't verify the data. Please check the filters or try again.")
    issue = _issue(state, answer)
    if not issue:
        return State(answer=answer, outcome="answered")
    if state["revised"]:
        return _withhold(state, "I couldn't verify the answer against the available data.")
    # Ask once for a fresh answer. Never replay the unchecked draft or create a new tool budget.
    feedback = HumanMessage(content=f"Review the original request and answer again. {issue}")
    return State(messages=[*state["messages"], feedback], revised=True)
