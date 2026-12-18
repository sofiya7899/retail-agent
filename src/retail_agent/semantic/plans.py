"""Public tool schemas. Member names stay open for spelling suggestions."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PlanError(Exception):
    """Use only public vocabulary in messages, never submitted values or provider errors."""

    def __init__(self, code: str, message: str, suggestions: list[str] | None = None) -> None:
        self.code = code
        self.message = message
        self.suggestions = suggestions or []
        super().__init__(message)


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class TimeRange(_Schema):
    """Inclusive UTC dates. Use start and end only with custom. Last periods are complete."""

    preset: Literal[
        "all_time", "last_week", "last_month", "last_3_months", "last_6_months",
        "last_12_months", "last_quarter", "last_year", "this_month", "this_quarter",
        "this_year", "custom",
    ] = "all_time"
    start: date | None = None
    end: date | None = None


class Filter(_Schema):
    """Use one exact value for eq or ne, a nonempty list for in or not_in."""

    dimension: str
    op: Literal["eq", "ne", "in", "not_in"] = "eq"
    value: str | list[str] = Field(description=(
        "Copy the user's filter spelling exactly on first use, including possible typos. "
        "Use a corrected catalog value only after validation feedback."
    ))


class _Plan(_Schema):
    filters: list[Filter] = Field(default_factory=list)
    purpose: str = ""


class MetricQuery(_Plan):
    """Combine catalog metrics and dimensions. Set time_grain for a time series."""

    metrics: list[str] = Field(min_length=1)
    dimensions: list[str] = Field(default_factory=list)
    time_range: TimeRange = Field(default_factory=TimeRange)
    time_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    compare_to: Literal["previous_period", "same_period_last_year"] | None = None
    order_by: str | None = Field(default=None, description="Output field, e.g. -revenue for descending")
    limit: int = Field(default=100, ge=1, le=100)


class RetentionQuery(_Plan):
    """Compare active buyers at the start and end of each complete period."""

    inactivity_days: int = Field(default=90, ge=1, le=365)
    grain: Literal["week", "month", "quarter"] = "month"
    time_range: TimeRange = Field(default_factory=lambda: TimeRange(preset="last_12_months"))
    segment_by: str | None = Field(default=None, description="A single buyer attribute")


class DriverQuery(_Plan):
    """Explain A minus B. For segments, period_a sets a shared window. For periods supply both."""

    metric: Literal["revenue", "spend_per_customer", "aov"]
    compare: Literal["segments", "periods"] = "segments"
    segment_dimension: str | None = None
    segment_a: str | None = None
    segment_b: str | None = None
    period_a: TimeRange | None = None
    period_b: TimeRange | None = None
    mix_dimensions: list[str] = Field(default_factory=list)
