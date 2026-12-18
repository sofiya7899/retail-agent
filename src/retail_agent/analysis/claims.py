"""Match rounded financial figures to analytical results by unit."""

import re
from collections.abc import Iterator
from math import isfinite

_USD = {"revenue", "aov", "spend_per_customer", "avg_item_price", "gross_margin", "gap",
        "rate_a", "rate_b", "mix_effect", "rate_effect", "volume_effect", "contributions"}
_FRACTIONS = {"churn_rate", "previous_churn_rate", "return_rate", "cancel_rate",
              "repeat_customer_share", "share_a", "share_b", "baseline_mean", "baseline_std"}
_PERCENT = _FRACTIONS | {"pct", "margin_pct", "gap_pct_of_b", "share_of_gap_pct"}
_CURRENCY = r"(?:\b[a-z]{2}\$|[$¢£¥\u20a0-\u20c0]|USD|GBP|EUR|RUB|CAD|AUD|JPY|CNY|INR)"
_NUMBER = re.compile(
    rf"(?:(?P<sign>[+−-])[ \t]*)?(?:(?P<prefix>{_CURRENCY})\s*(?P<inner>[+−-]?))?"
    r"(?P<amount>(?:\d{1,3}(?:[,\u00a0\u202f ]\d{3})+(?!\d)|\d+)(?:[.,]\d+)?|\.\d+)"
    rf"(?P<scale>[kmb]\b)?(?:[ \t]*(?P<suffix>{_CURRENCY})(?!\s*[+−-]?\d))?"
    r"(?:\s*(?P<rate>%|pp\b|p\.p\.|percentage points?|п\.?\s*п\.?|basis points?|bps?\b))?",
    re.IGNORECASE,
)


def _facts(data: object, key: str = "", parent: str = "") -> Iterator[tuple[str, float]]:
    if isinstance(data, dict):
        for name, value in data.items():
            yield from _facts(value, name, key)
    elif isinstance(data, list):
        for item in data:
            yield from _facts(item, key)
    elif type(data) in (float, int) and isfinite(data):
        field = parent if key == "delta" or parent in {"contributions", "share_of_gap_pct"} else key
        if field in _USD:
            yield "$", data
        elif field.endswith("_pp"):
            yield "pp", data
        elif field in _PERCENT:
            yield "pp" if key == "delta" else "%", data * (100 if field in _FRACTIONS else 1)


def _matches(match: re.Match[str], facts: list[tuple[str, float]]) -> bool:
    sign, prefix, inner, raw, scale, suffix, rate = match.groups("")
    if any(c.upper() not in {"", "$", "US$", "USD"} for c in (prefix, suffix)):
        return False
    if (sign and inner) or (rate and (prefix or suffix)):
        return False
    unit = "$" if prefix or suffix else "pp" if rate and rate != "%" else rate
    raw = "".join(raw.split())
    grouped = "." in raw or re.fullmatch(r"\d{1,3}(,\d{3})+", raw)
    raw = raw.replace(",", "" if grouped else ".")
    factor = {"k": 1e3, "m": 1e6, "b": 1e9}.get(scale.lower(), 1)
    if rate.lower().startswith("b"):
        factor /= 100
    amount = float(raw) * factor * (-1 if (sign or inner) in ("−", "-") else 1)
    tolerance = factor * 0.5 * 10 ** -len(raw.partition(".")[2]) + 1e-9
    words = match.string[max(0, match.start() - 30):match.start()].casefold().split()
    if words and words[-1] in {"by", "of", "на"}:
        words.pop()
    direction = words[-1] if words else ""
    if direction in {"fell", "down", "dropped", "declined", "decreased", "снизилась", "упала"}:
        if (sign or inner) == "+":
            return False
        amount = -abs(amount)
    elif direction in {"rose", "up", "grew", "increased", "growth", "выросла", "рост"}:
        if amount < 0:
            return False
    elif not (sign or inner):
        return any(u == unit and abs(amount - abs(n)) <= tolerance for u, n in facts)
    return any(u == unit and abs(amount - n) <= tolerance for u, n in facts)


def evidence(answer: str, results: list[dict]) -> tuple[int, list[str], list[tuple[str, float]]]:
    """Recognize explicit units and reject direct contradictions about the direction of change."""
    facts = [fact for result in results if not result.get("error") for fact in _facts(result)]
    text = re.sub(r"(?m)^[ \t]*-[ \t]+", "", answer.replace("**", ""))
    # Returned labels such as "100% Wool Suit" or "Jacket 2013" are names, not claims.
    labels = {value for result in results for row in result.get("rows", []) if isinstance(row, dict)
              for value in row.values() if isinstance(value, str) and re.search(r"\d", value)}
    for label in sorted(labels, key=len, reverse=True):
        text = text.replace(label.replace("**", ""), " ")
    claims = [m for m in _NUMBER.finditer(text)
              if m["prefix"] or m["suffix"] or m["rate"]]
    return len(claims), [m.group() for m in claims if not _matches(m, facts)], facts
