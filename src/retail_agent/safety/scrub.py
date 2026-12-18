"""Redact common contact and location formats without gating user intent."""

import re
from typing import Any

_PATTERNS = (
    re.compile(r"\b(?:AIza[\w-]{25,}|sk-[\w-]{20,})\b"),
    re.compile(r"[\w.+%-]+@[\w.-]+\.[\w-]+"),
    re.compile(
        r"(?<![\d.])[+-]?\d{1,2}\.\d{3,}°?\s*[NS]?\s*[,;]\s*"
        r"[+-]?\d{1,3}\.\d{3,}°?(?:\s*[EW]\b)?", re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)(?<!CUST-)(?:\+\d(?:[ ().-]*\d){7,14}|"
        r"(?:[18][ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{2}[ .-]?\d{2})(?!\w)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![\w$€£])(?<!\d[.,])(?<![$€£] )(?<!CUST-)(?<!USD )(?<!EUR )[6-9]\d{2}"
        r"(?:(?:[ .-]?\d{3}){2}|(?:[ .-]\d{2}){3})"
        r"(?!\w|[.,]\d|[ \t]*(?:USD|EUR|€|\$|%))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:calle[ \t]+|c/[ \t]*)(?:[^\W\d_][\w'-]*[ \t]+){0,5}"
        r"[\w'-]+,?[ \t]+(?:n[º°.]?[ \t]*)?\d{1,5}[a-z]?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,6}[a-z]?[ \t]+(?:[\w'-]+\.?[ \t]+){1,6}"
        r"(?:street|st|avenue|ave|road|rd|drive|dr|lane|ln|boulevard|blvd|way|"
        r"court|ct|circle|cir|parkway|pkwy|place|pl|terrace|ter|highway|hwy)\b\.?"
        r"(?:,?[ \t]+(?:apt\.?|suite|unit|#)[ \t]*[\w-]+)?",
        re.IGNORECASE,
    ),
)


def scrub_text(text: str) -> str:
    text = text.translate(str.maketrans({"＠": "@", "．": ".", "＋": "+", "‑": "-", " ": " ", " ": " "}))
    text = "".join(char for char in text if char.isprintable() or char in "\n\t")
    for pattern in _PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def scrub_payload(value: Any) -> Any:
    """Scrub nested JSON strings before tool dispatch or replay to the model."""
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, list):
        return [scrub_payload(item) for item in value]
    if isinstance(value, dict):
        return {scrub_text(key): scrub_payload(item) for key, item in value.items()}
    return value
