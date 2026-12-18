"""Render comparisons from warehouse rows and validate the model's report narrative."""

import re
from calendar import monthrange
from datetime import date, timedelta

from retail_agent.semantic.catalog import METRICS

_MONEY = {"revenue", "aov", "spend_per_customer", "avg_item_price", "gross_margin"}
_FRACTIONS = {"return_rate", "cancel_rate", "repeat_customer_share"}
_COUNTS = {"customers", "orders", "items_sold", "new_customers"}
_ACTIONS = re.compile(
    r"^(?:#+\s*)?(?:Q[1-4]\s+|Next[ -]quarter\s+)?"
    r"(?:Action items|Actions|План действий|Действия|Рекомендации)\b[^:\n]*(?:\n|:)",
    re.IGNORECASE | re.MULTILINE,
)


def _totals(results: list[dict], windows: tuple[list[str], list[str]] | None) -> dict:
    """A two-row grouped query can look like totals. Check the columns as well."""
    for result in results:
        if windows and (result.get("window"), result.get("baseline")) != windows:
            continue
        rows = result.get("rows", [])
        if result.get("baseline") and rows and set(rows[0]) - {"comparison"} <= METRICS.keys():
            return result
    return {}


def _value(metric: str, amount: float | None, *, delta: bool = False) -> str:
    if amount is None:
        return "—"
    if metric in _FRACTIONS:
        amount *= 100
    sign = "-" if amount < 0 else "+" if delta and amount else ""
    if metric in _MONEY:
        return sign + "$" + f"{abs(amount):,.2f}"
    if metric in _COUNTS:
        return f"{sign}{abs(amount):,.0f}"
    unit = ""
    if metric in _FRACTIONS or metric == "margin_pct":
        unit = " pp" if delta else "%"
    return f"{sign}{abs(amount):,.2f}{unit}"


def render_kpis(question: str, results: list[dict]) -> str:
    """Use the first overall comparison. Never infer zero for a suppressed window."""
    cutoff = next((r["as_of"] for r in results if r.get("as_of")), None)
    data = _totals(results, quarter_window(question, date.fromisoformat(cutoff)) if cutoff else None)
    if not data:
        return ""
    rows = {r["comparison"]: r for r in data["rows"]}
    current, baseline = rows.get("current", {}), rows.get("baseline", {})
    changes = next(iter(data["changes"]), {})
    labels = ("Metric", "Current", "Baseline", "Change")
    if re.search("[а-яё]", question, re.IGNORECASE):
        labels = ("Показатель", "Период", "База", "Изменение")
    metric, now, prior, change = labels
    start, end = data["window"]
    prev_start, prev_end = data["baseline"]
    lines = [
        f"| {metric} | {now} ({start} – {end}) | {prior} ({prev_start} – {prev_end}) | {change} | Δ % |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in current or baseline:
        if key not in METRICS:
            continue
        name = {"aov": "AOV", "margin_pct": "Margin %"}.get(key, key.replace("_", " ").capitalize())
        a, b = _value(key, current.get(key)), _value(key, baseline.get(key))
        diff = changes.get(key, {})
        delta = _value(key, diff.get("delta"), delta=True)
        pct = diff.get("pct")
        relative = f"{pct:+.2f}%" if pct is not None else "—"
        lines.append(f"| {name} | {a} | {b} | {delta} | {relative} |")
    return "\n".join(lines)


def quarter_window(question: str, as_of: date) -> tuple[list[str], list[str]] | None:
    period = re.split(r"\b(?:action items|actions|план действий)\b", question, flags=re.IGNORECASE)[0]
    quarter = re.search(r"\b(?:Q([1-4])|([1-4])(?:-й)?\s+квартал\w*)\b", period, re.IGNORECASE)
    if not quarter:
        return None
    month = 3 * int(quarter[1] or quarter[2])
    year = re.search(r"\b20\d{2}\b", period)
    y = int(year[0]) if year else as_of.year - int(as_of.month <= month)
    start = date(y, month - 2, 1)
    end = date(y, month, monthrange(y, month)[1])
    prior = start - timedelta(days=1)
    return [str(start), str(end)], [str(prior.replace(month=prior.month - 2, day=1)), str(prior)]


def _swapped_revenue(answer: str, data: dict) -> bool:
    """Catch direct claims such as 'Q1 revenue was $4,788' using the other quarter."""
    values = {row["comparison"]: row.get("revenue") for row in data["rows"]}
    periods = (("current", "window", "baseline"), ("baseline", "baseline", "current"))
    for side, period, other in periods:
        wrong = values.get(other)
        if wrong is None or wrong == values.get(side):
            continue
        start = date.fromisoformat(data[period][0])
        q = (start.month - 1) // 3 + 1
        label = rf"(?:Q{q}|{q}(?:-й)? квартал\w*)(?:\s+{start.year})?"
        claim = rf"(?:{label}\s+(?:revenue|выручка)|(?:revenue|выручка)\s+(?:(?:in|for|за|в)\s+)?{label})"
        pattern = rf"\b{claim}\s*(?:was|totaled|составила|[:—-])?\s*(?:USD\s*|\$)?(\d[\d,]*(?:\.\d+)?)"
        for value in re.findall(pattern, answer, re.IGNORECASE):
            if round(wrong, 2) == float(value.replace(",", "")):
                return True
    return False


def report_issue(question: str, answer: str, results: list[dict], as_of: date) -> str:
    """Return one actionable correction for an explicitly requested analytical report."""
    quarter = quarter_window(question, as_of)
    data = _totals(results, quarter)
    if quarter and not data:
        return f"Run ungrouped query_metrics for {quarter[0]} with compare_to=previous_period."
    window = data.get("window") or next((r["window"] for r in results if r.get("window")), None)
    if not window:
        return "Run an analysis for the requested period before writing the report."
    text = answer.replace("**", "").strip()
    title = text.partition("\n")[0]
    if not re.search(rf"\b{window[1][:4]}\b", title):
        return f"Include the measured year {window[1][:4]} in the report title."
    if quarter:
        number = date.fromisoformat(window[1]).month // 3
        if not re.search(rf"\b(?:Q{number}|{number}(?:-й)? квартал\w*)\b", title, re.IGNORECASE):
            return f"Include Q{number} and the measured year in the report title."
        if re.search(r"(?m)^\s*\|?\s*:?-{3,}:?\s*\|", text):
            return "Omit Markdown tables. The application adds the checked KPI comparison."
    section = _ACTIONS.search(text)
    actions = text[section.end():].lstrip(" \t:\n") if section else ""
    if not actions or actions.startswith("#"):
        return "Include an Action items section with concrete actions and how to measure them."
    if quarter and _swapped_revenue(text, data):
        return "Revenue belongs to the opposite quarter. Leave the KPI table to the application."
    return ""
