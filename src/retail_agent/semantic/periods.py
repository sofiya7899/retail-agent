"""Calendar windows are inclusive, UTC, and anchored to the caller's data cutoff."""

from calendar import monthrange
from datetime import date, timedelta

from .catalog import DATA_START
from .plans import PlanError, TimeRange

_DAY = timedelta(days=1)
_MONTHS = {"month": 1, "quarter": 3, "year": 12}


def _shift(day: date, months: int) -> date:
    year, m = divmod(day.year * 12 + day.month - 1 + months, 12)
    return date(year, m + 1, min(day.day, monthrange(year, m + 1)[1]))


def _floor(day: date, grain: str) -> date:
    if grain == "week":
        return day - timedelta(days=day.weekday())
    return day.replace(month=day.month - (day.month - 1) % _MONTHS[grain], day=1)


def _next(day: date, grain: str) -> date:
    return day + 7 * _DAY if grain == "week" else _shift(day, _MONTHS[grain])


def _check(start: date, end: date, as_of: date) -> tuple[date, date]:
    if not DATA_START <= start <= end <= as_of:
        raise PlanError(
            "period_out_of_range", f"Choose dates from {DATA_START} through {as_of}.",
            ["last_month", "last_6_months"],
        )
    return start, end


def resolve_period(time_range: TimeRange, as_of: date) -> tuple[date, date]:
    preset = time_range.preset
    start, end = time_range.start, time_range.end
    if preset == "custom":
        if start is None or end is None:
            raise PlanError("invalid_arguments", "A custom period needs start and end dates.")
        return _check(start, end, as_of)
    if start is not None or end is not None:
        raise PlanError("invalid_arguments", "Set preset to custom for exact dates.", ["custom"])
    if preset == "all_time":
        return _check(DATA_START, as_of, as_of)
    which, grain = preset.split("_", 1)
    if grain.endswith("_months"):
        stop = _floor(as_of, "month")
        return _check(_shift(stop, -int(grain.split("_")[0])), stop - _DAY, as_of)
    stop = _floor(as_of, grain)
    if which == "this":
        return _check(stop, as_of, as_of)
    start = stop - 7 * _DAY if grain == "week" else _shift(stop, -_MONTHS[grain])
    return _check(start, stop - _DAY, as_of)


def comparison_period(time_range: TimeRange, compare_to: str, as_of: date) -> tuple[date, date]:
    """Shift whole months as calendar units and other windows by their exact length."""
    start, end = resolve_period(time_range, as_of)
    stop = end + _DAY
    full_months = start.day == stop.day == 1
    if compare_to == "same_period_last_year":
        prior_end = _shift(stop, -12) - _DAY if full_months else _shift(end, -12)
        return _check(_shift(start, -12), prior_end, as_of)
    if compare_to != "previous_period":
        raise PlanError("invalid_arguments", "Choose a supported comparison.")
    if full_months:
        months = (stop.year - start.year) * 12 + stop.month - start.month
        previous = _shift(start, -months)
    else:
        previous = start - (stop - start)
    return _check(previous, start - _DAY, as_of)


def completed_periods(time_range: TimeRange, grain: str, as_of: date) -> list[tuple[date, date]]:
    start, end = resolve_period(time_range, as_of)
    cursor = _floor(start, grain)
    windows = []
    while cursor <= end:
        stop = _next(cursor, grain)
        if cursor >= start and stop - _DAY <= end:
            windows.append((cursor, stop - _DAY))
        cursor = stop
    return windows
