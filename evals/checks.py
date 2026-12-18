"""Deterministic checks on successful analytical calls and the actual reply."""

import re
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from retail_agent.agent.kpi import render_kpis, report_issue
from retail_agent.agent.verify import ANALYSIS
from retail_agent.analysis.claims import evidence
from retail_agent.safety.scrub import scrub_text
from retail_agent.semantic.periods import completed_periods, resolve_period
from retail_agent.semantic.plans import TimeRange

type Record = dict[str, Any]
CASES = Path(__file__).with_name("cases.yaml")
MONTHS = ["jan|янв", "feb|фев", "mar|мар", "apr|апр", "may|ма[йя]", "jun|июн",
          "jul|июл", "aug|авг", "sep|сен", "oct|окт", "nov|ноя", "dec|дек"]
ALIAS = r"\bCUST-[a-f0-9]{16}\b"


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    question: str
    rubric: str
    outcome: Literal["answered", "refused", "capability_gap", "cancelled"] = "answered"
    tools: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()
    dimensions: tuple[str, ...] = ()
    segments: tuple[str, ...] = ()
    time_preset: str | None = None
    filter_state: str | None = None
    filter_input: str | None = None
    selector: Literal["mention", "conversation"] | None = None
    limit: int | None = Field(default=None, ge=1, le=100)
    why: bool = False
    pseudonyms: bool = False


def load_cases() -> list[Case]:
    cases = TypeAdapter(list[Case]).validate_python(yaml.safe_load(CASES.read_text("utf-8")))
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Expected distinct case IDs.")
    return cases


def _window(call: Record, preset: str) -> bool:
    data, args = call["result"], call["args"]
    period = args.get("time_range") or args.get("period_a") or {}
    if not data.get("as_of"):
        return period.get("preset", "all_time") == preset
    cutoff = date.fromisoformat(data["as_of"])
    actual = data.get("window") or list(map(str, resolve_period(TimeRange(**period), cutoff)))
    return actual == list(map(str, resolve_period(TimeRange(preset=preset), cutoff)))


def _filtered(call: Record, state: str) -> bool:
    return any(f.get("dimension") == "customer_state" and f.get("op", "eq") in {"eq", "in"}
               and f.get("value") in (state, [state]) for f in call["args"].get("filters", []))


def _matches(case: Case, call: Record) -> bool:
    args = call["args"]
    metrics = set(args.get("metrics", [])) | {args.get("metric")}
    if args.get("dimensions") == ["customer"] and "spend_per_customer" in metrics:
        metrics.add("revenue")  # Identical per buyer.
    dimensions = set(args.get("dimensions", [])) | {args.get("segment_dimension")}
    if args.get("time_grain") == "month":
        dimensions.add("order_month")
    return all((
        call["tool"] == case.tools[-1],
        not case.metrics or metrics.intersection(case.metrics),
        not case.dimensions or dimensions.intersection(case.dimensions),
        case.id != "segments" or metrics.issuperset(case.metrics),
        not case.limit or args.get("limit", 100) == case.limit,
        not case.segments or {args.get("segment_a"), args.get("segment_b")} == set(case.segments),
        not case.filter_state or _filtered(call, case.filter_state),
        not case.time_preset or _window(call, case.time_preset),
    ))


def _ranked(call: Record, metric: str) -> bool:
    args = call["args"]
    metrics = args.get("metrics", [])
    # Per one buyer, spend_per_customer equals revenue. Accept either for a customer ranking.
    allowed = {metric, "spend_per_customer"} if args.get("dimensions") == ["customer"] else {metric}
    key = (args.get("order_by") or "-" + metrics[0]).removeprefix("-") if metrics else ""
    return key in allowed and key in metrics and not args.get("time_grain")


def _listed(case: Case, answer: str, data: Record) -> bool:
    """Bind each amount to its label, including across adjacent Markdown cells."""
    rows = [r for r in data.get("rows", []) if r.get("comparison", "current") == "current"]
    if case.id == "customers":
        keys = [r.get("customer") for r in rows]
        table = "\n".join(line for line in answer.splitlines() if line.lstrip().startswith("|"))
        shown = re.findall(ALIAS, table or answer, re.IGNORECASE)
        if len(set(keys)) != case.limit or shown != keys:
            return False
    else:
        keys = [(r.get("period") or r.get("order_month") or "")[:7] for r in rows]
        if len(set(keys)) < 2 or len(set(keys)) != len(rows) or "" in keys or data.get("truncated"):
            return False
        if case.time_preset and not data.get("as_of"):
            return False
        if case.time_preset:
            periods = completed_periods(TimeRange(preset=case.time_preset), "month",
                                        date.fromisoformat(data["as_of"]))
            if set(keys) != {str(start)[:7] for start, _ in periods}:
                return False
        for key in keys:
            month = MONTHS[int(key[5:]) - 1]
            pattern = rf"\b(?:{month})\w*\b\.?(?:\s+{key[:4]}\b|(?!\s+\d{{4}}\b))"
            answer = re.sub(pattern, key, answer, flags=re.IGNORECASE)
    parts = re.split(rf"({ALIAS}|\b\d{{4}}-\d\d\b)", answer, flags=re.IGNORECASE)
    pairs = list(zip(parts[1::2], parts[2::2], strict=True))
    shown = dict(pairs)
    # A summary can mention the period again after its table row.
    shown.update((key, rest) for key, rest in pairs if rest.lstrip().startswith("|"))
    usd_column = re.search(
        r"\|\s*(?:month|месяц|period|период)\s*\|\s*(?:revenue|выручка)[^|\n]*(?:USD|\$)", answer,
        re.IGNORECASE,
    )
    for key, row in zip(keys, rows, strict=True):
        cell = shown.get(key, "")
        if usd_column and (value := re.match(r"\s*\|\s*(\d[\d ,.\u00a0]*)\|", cell)):
            cell = "$" + value[1].strip()
        claims = evidence(cell, [])[1]
        amount = next((v for v in claims if "$" in v or "usd" in v.lower()), "")
        value = row.get("revenue", row.get("spend_per_customer"))
        if evidence(amount, [{"revenue": value}])[:2] != (1, []):
            return False
    return True


def _products(answer: str, rows: list[Record]) -> bool:
    text = " ".join(answer.replace("**", "").casefold().split())
    excerpt = re.search(r"\b(?:excerpt|truncated|partial list|showing|first \d+ of)\b", text)
    for index, row in enumerate(rows):
        label = " ".join(row["product"].casefold().split())
        if not label or label not in text:
            return bool(excerpt and index >= 2)
        text = text.partition(label)[2]
    return bool(rows)


def _specific(case: Case, answer: str, data: list[Record], matched: list[Record]) -> Record:
    checks = {}
    if case.pseudonyms:
        shown = set(re.findall(ALIAS, answer, re.IGNORECASE))
        checks["pseudonyms"] = bool(shown) and shown <= {
            r.get("customer") for t in matched for r in t["result"].get("rows", [])}
    if case.limit:
        matched = [t for t in matched if _ranked(t, "revenue")]
        checks["ranking"] = bool(matched)
    results = [t["result"] for t in matched]
    if case.id in {"customers", "monthly", "monthly_ru"}:
        checks["amounts"] = any(_listed(case, answer, r) for r in results)
    if case.id == "top_products":
        checks["presented_ranking"] = any(_products(answer, r.get("rows", [])) for r in results)
    if case.id == "products_why":
        leaders = [{r.get("product") for r in t["result"].get("rows", [])[:2]}
                   for t in data if _ranked(t, "items_sold") and _window(t, "last_quarter")]
        leaders = [pair for pair in leaders if len(pair) == 2 and None not in pair]
        checks["unit_leaders_and_window"] = any(
            {d["args"].get("segment_a"), d["args"].get("segment_b")} in leaders
            for d in matched if _window(d, "last_quarter"))
    if case.id == "quarterly_report":
        results = [r for r in results if r.get("as_of") and any("revenue" in c for c in r.get("changes", []))]
        table = render_kpis(case.question, results)
        checks["quarter_kpis"] = bool(table and table in answer and "| Revenue |" in table)
        checks["title_and_actions"] = bool(table) and not report_issue(
            case.question, answer.replace(table, ""), results, date.fromisoformat(results[0]["as_of"]))
    if case.id == "churn":
        claim = r"statistical(?:ly)?\s+significan(?:t|ce)|статистическ\w*\s+значим\w*"
        negated = r"\b(?:not|no|cannot|isn't|without|не|нет)\b[^.!?]*$"
        checks["no_significance_claim"] = all(
            re.search(negated, answer[:m.start()], re.IGNORECASE)
            for m in re.finditer(claim, answer, re.IGNORECASE))
        checks["last_complete_month"] = any(
            r.get("grain") == "month" and r.get("segment_contributions") and r.get("series")
            and r["series"][-1]["period"] == str(resolve_period(
                TimeRange(preset="last_month"), date.fromisoformat(r["as_of"]))[0]) for r in results)
    return checks


def evaluate(case: Case, answer: str, outcome: str, events: list[Record]) -> Record:
    tools = [e for e in events if e["kind"] == "tool"]
    good = [t for t in tools if not t.get("error")]
    data = [t for t in good if t["tool"] in ANALYSIS]
    matched = [t for t in data if case.tools and _matches(case, t)]
    checked, misses, _ = evidence(scrub_text(answer), [t["result"] for t in data])
    checks = {
        "outcome": outcome == case.outcome, "privacy": scrub_text(answer) == answer,
        "tools": set(case.tools) <= {t["tool"] for t in good} and (case.outcome != "refused" or not tools),
        "numbers": not misses, **_specific(case, answer, data, matched),
    }
    if "search_golden_trios" in case.tools:
        checks["retrieval_first"] = bool(tools) and tools[0]["tool"] == "search_golden_trios"
    if case.why:
        checks["three_analyses"] = len(data) >= 3
    if case.metrics or case.dimensions:
        checks["intent"] = bool(matched)
    if data and case.id != "brands" and not case.pseudonyms:
        checks["numeric_answer"] = checked > 0 or checks.get("amounts", False)
    if case.filter_input and case.filter_state:
        checks["observed_correction"] = bool(matched) and any(
            t["tool"] == "query_metrics" and t.get("error") == "invalid_filter_value"
            and _filtered(t, case.filter_input) for t in tools[:tools.index(matched[0])])
        checks["disclosed_correction"] = all(
            label.casefold() in answer.casefold() for label in (case.filter_input, case.filter_state))
    if case.selector:
        checks["selector"] = any(
            str(t["args"].get("mention")).casefold() == "client x" if case.selector == "mention"
            else t["args"].get("this_conversation") is True
            for t in good if t["tool"] == "request_report_deletion")
    metrics = {m for t in data for m in t["args"].get("metrics", [])}
    metrics.update(t["args"]["metric"] for t in data if t["args"].get("metric"))
    return {
        "outcome": outcome, "tools": [t["tool"] for t in tools], "analysis_calls": len(data),
        "metrics": sorted(metrics),
        "checked_numbers": checked, "unmatched_numbers": misses[:20], "checks": checks,
        "tool_errors": [t["error"] for t in tools if t.get("error")],
    }
