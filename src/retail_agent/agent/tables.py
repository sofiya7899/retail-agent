"""Render warehouse rows as Markdown in Python. The model only writes the narrative."""

import re
from itertools import pairwise
from typing import Any

from retail_agent.semantic.catalog import METRICS

from .kpi import _value

_LABELS = {
    "en": {"period": "Period", "order_month": "Month", "order_quarter": "Quarter",
           "order_week": "Week", "customer": "Customer", "rank": "#"},
    "ru": {"period": "Период", "order_month": "Месяц", "order_quarter": "Квартал",
           "order_week": "Неделя", "customer": "Покупатель", "rank": "#"},
}
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")


def russian(text: str) -> bool:
    return bool(re.search("[а-яё]", text, re.IGNORECASE))


def single_listing(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the turn's only analytical result when it is a ranking or a time series."""
    if len(results) != 1:
        return None
    result = results[0]
    rows = [r for r in result.get("rows", []) if r.get("comparison", "current") == "current"]
    if result.get("baseline") or len(rows) < 2:
        return None
    if not any(key not in METRICS and key != "comparison" for key in rows[0]):
        return None
    return result


def _is_monthly(values: list[str]) -> bool:
    """Consecutive month starts read better as YYYY-MM."""
    if not values or not all(re.fullmatch(r"\d{4}-\d\d-01", v) for v in values):
        return False
    months = [int(v[:4]) * 12 + int(v[5:7]) for v in values]
    return all(b - a == 1 for a, b in pairwise(months))


def _label(key: str, value: str, monthly: bool) -> str:
    return value[:7] if monthly and key in {"period", "order_month"} else value


def render_rows(question: str, result: dict[str, Any]) -> str:
    """Columns follow the returned row. Values keep units: USD, %, counts."""
    rows = [r for r in result["rows"] if r.get("comparison", "current") == "current"]
    labels = _LABELS["ru" if russian(question) else "en"]
    keys = [k for k in rows[0] if k != "comparison"]
    groups = [k for k in keys if k not in METRICS]
    metrics = [k for k in keys if k in METRICS]

    def title(key: str) -> str:
        if key in labels:
            return labels[key]
        return {"aov": "AOV", "margin_pct": "Margin %"}.get(key, key.replace("_", " ").capitalize())

    monthly = _is_monthly([str(r.get("period") or r.get("order_month") or "") for r in rows])
    ranked = "period" not in groups and not any(g.startswith("order_") for g in groups)
    head = ([labels["rank"]] if ranked else []) + [title(k) for k in groups + metrics]
    align = (["---:"] if ranked else []) + ["---"] * len(groups) + ["---:"] * len(metrics)
    lines = [f"| {' | '.join(head)} |", f"|{'|'.join(align)}|"]
    for index, row in enumerate(rows, start=1):
        cells = [str(index)] if ranked else []
        cells += ["—" if row.get(k) is None else _label(k, str(row[k]), monthly) for k in groups]
        cells += [_value(k, row.get(k)) for k in metrics]
        lines.append(f"| {' | '.join(cells)} |")
    start, end = result["window"]
    scope = ", ".join(result.get("scope") or [])
    if scope == "*":
        scope = "все категории" if russian(question) else "all categories"
    caption = (f"Источник: результат запроса, {start} – {end}, {scope}."
               if russian(question) else f"Source: query result, {start} – {end}, {scope}.")
    return "\n".join([*lines, "", caption])


def without_tables(text: str) -> str:
    """Drop a table the model drew itself. The application supplies the checked one."""
    kept = [line for line in text.splitlines() if not _TABLE_LINE.match(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
