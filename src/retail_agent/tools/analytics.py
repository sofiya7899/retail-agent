"""One plan boundary for tool calling, evaluations and analytical subqueries."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from itertools import groupby, islice
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, ValidationError

from retail_agent.analysis.drivers import explain
from retail_agent.analysis.retention import analyze
from retail_agent.data.warehouse import CompiledQuery, Warehouse, WarehouseError
from retail_agent.identity import User
from retail_agent.safety.scrub import scrub_text
from retail_agent.semantic.catalog import CATEGORIES, DATA_START, DIMENSIONS, METRICS, STATUSES
from retail_agent.semantic.compiler import compile_metric, compile_retention
from retail_agent.semantic.plans import DriverQuery, MetricQuery, PlanError, RetentionQuery
from retail_agent.semantic.validate import comparison_period, resolve_period, validate_plan


class DatasetRequest(BaseModel):
    """List the available metrics, dimensions, product grants and date coverage."""

    model_config = ConfigDict(extra="forbid")


type Plan = MetricQuery | RetentionQuery | DriverQuery
type Payload = dict[str, Any]
_SCHEMAS = {
    "describe_dataset": DatasetRequest,
    "query_metrics": MetricQuery,
    "analyze_retention": RetentionQuery,
    "explain_difference": DriverQuery,
}
_HINTS = {
    "invalid_arguments": "Check the tool schema, field names and allowed values.",
    "warehouse_error": "Retry a simpler plan. If unavailable, explain the interruption.",
    "too_expensive": "Reduce the number of fields and joins or choose a smaller window.",
    "empty_result": (
        "No publishable group. Keep requested filters and dates. Remove optional breakdowns "
        "and recheck the requested aggregate. Groups may be suppressed below five buyers."
    ),
}


def _public(value: Any) -> Any:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, (tuple, list)):
        return [_public(item) for item in value]
    if isinstance(value, dict):
        return {key: _public(item) for key, item in value.items()}
    return value


def _error(code: str) -> Payload:
    return {"error": code, "message": "No verified result.", "suggestions": [_HINTS[code]]}


@dataclass
class Analytics:
    warehouse: Warehouse
    user: User
    as_of: date
    salt: str = field(repr=False)
    observe: Callable[[Payload], None] | None = None

    def _emit(self, **event: Any) -> None:
        if self.observe:
            self.observe(_public(event))

    def _bind(self, name: str, schema: type[BaseModel]) -> BaseTool:
        def invoke(**kwargs: Any) -> Payload:
            return self.execute(name, kwargs)

        def invalid(exc: Exception) -> str:
            # Expose schema fields and validation codes only. Extra keys can contain user input.
            issues = []
            if isinstance(exc, ValidationError):
                for problem in exc.errors(include_input=False, include_context=False)[:5]:
                    field = next(iter(problem["loc"]), None)
                    label = field if field in schema.model_fields else "arguments"
                    issues.append(f"{label}: {problem['type']}")
            self._emit(kind="validation", tool=name, validation="error", error="invalid_arguments",
                       issues=issues)
            response = _error("invalid_arguments")
            response["suggestions"].extend(issues)
            return json.dumps(response)

        return StructuredTool.from_function(
            invoke, name=name, description=schema.__doc__, args_schema=schema,
            handle_validation_error=invalid,
        )

    def tools(self) -> list[BaseTool]:
        return [self._bind(name, schema) for name, schema in _SCHEMAS.items()]

    def _describe(self) -> Payload:
        return {
            "tables": ["orders", "order_items", "products", "users"],
            "metrics": METRICS, "dimensions": DIMENSIONS, "statuses": list(STATUSES),
            "categories": list(CATEGORIES if self.user.unrestricted else self.user.categories),
            "date_range": [DATA_START, self.as_of],
            "privacy": ("Minimum five buyers. Rank pseudonymous customers alone over at least "
                        "seven days, with optional category filters."),
        }

    def execute(self, name: str, arguments: Payload) -> Payload:
        plan_data: Payload = {}
        try:
            if name not in _SCHEMAS:
                raise PlanError("invalid_arguments", "Unknown tool.", list(_SCHEMAS))
            plan = _SCHEMAS[name].model_validate(arguments)
            plan_data = plan.model_dump(mode="json")
            if isinstance(plan, DatasetRequest):
                return _public(self._describe())
            validate_plan(plan, self.user, self.as_of)
            self._emit(kind="validation", tool=name, plan=plan_data, validation="ok", error=None)
            data = self._dispatch(name, plan)
            return _public({"as_of": self.as_of, "scope": self.user.categories, **data})
        except PlanError as exc:
            error = {"error": exc.code, "message": exc.message, "suggestions": exc.suggestions}
        except ValidationError:
            error = _error("invalid_arguments")
        except WarehouseError as exc:
            error = _error(exc.code if exc.code in _HINTS else "warehouse_error")
        except Exception:  # noqa: BLE001 - tool boundary must return sanitized errors
            error = _error("warehouse_error")
        self._emit(kind="failure", tool=name, plan=plan_data, validation="error", error=error["error"])
        return _public(error)

    def _dispatch(self, name: str, plan: Plan) -> Payload:
        if isinstance(plan, DriverQuery):
            def metric_rows(part: MetricQuery) -> list[Payload]:
                query = compile_metric(part, self.user, self.as_of, self.salt)
                try:
                    return self._run(name, part, query)
                except WarehouseError as exc:
                    if part.dimensions and exc.code == "empty_result":
                        return []  # Only an optional mix breakdown can be omitted.
                    raise

            return explain(plan, metric_rows)
        window = resolve_period(plan.time_range, self.as_of)
        if isinstance(plan, RetentionQuery):
            query = compile_retention(plan, self.user, self.as_of, self.salt)
            rows = self._run(name, plan, query)
            if len(rows) > 5000:
                raise PlanError("too_many_members", "Too many retention groups.",
                                ["Shorten the period or remove the breakdown."])
            return {"window": window, **analyze(rows, plan, self.as_of)}
        query = compile_metric(plan, self.user, self.as_of, self.salt)
        fetched = self._run(name, plan, query)
        # Compiled comparisons order each side together. Drop the lookahead before pairing.
        windows = groupby(fetched, key=lambda row: row.get("comparison"))
        rows = [row for _, group in windows for row in islice(group, plan.limit)]
        data = {"window": window, "rows": rows, "truncated": len(rows) < len(fetched)}
        if plan.compare_to:
            data["baseline"] = comparison_period(plan.time_range, plan.compare_to, self.as_of)
            data["changes"] = _changes(plan, rows)
        return data

    def _run(self, name: str, plan: Plan, query: CompiledQuery) -> list[Payload]:
        event = {
            "kind": "query", "tool": name, "plan": plan.model_dump(mode="json"), "sql": query.sql,
            "params": {k: v for k, v in query.params.items() if k != "salt"},
            "bytes": 0, "rows": 0, "error": None,
        }
        try:
            result = self.warehouse.run(query)
            event.update(bytes=result.bytes_processed, rows=len(result.rows))
            if not result.rows:
                raise WarehouseError("empty_result")
            return _public(result.rows)
        except WarehouseError as exc:
            event["error"] = exc.code
            raise
        except Exception:  # noqa: BLE001 - tool boundary must return sanitized errors
            event["error"] = "warehouse_error"
            raise WarehouseError() from None
        finally:
            self._emit(**event)


def _changes(plan: MetricQuery, rows: list[Payload]) -> list[Payload]:
    """Pair like groups only. A missing ranking entry is not zero."""
    if plan.time_grain or any(d.startswith("order_") and d != "order_status" for d in plan.dimensions):
        return []
    def key(row: Payload) -> tuple[Any, ...]:
        return tuple(row[d] for d in plan.dimensions)

    baseline = {key(r): r for r in rows if r["comparison"] == "baseline"}
    changes = []
    for row in rows:
        other = baseline.get(key(row))
        if row["comparison"] != "current" or other is None:
            continue
        change = {d: row[d] for d in plan.dimensions}
        for metric in plan.metrics:
            a, b = row[metric], other[metric]
            if a is not None and b is not None:
                delta = a - b
                change[metric] = {"delta": delta, "pct": 100 * delta / abs(b) if b else None}
                if metric in {"return_rate", "cancel_rate", "repeat_customer_share"}:
                    change[metric]["change_pp"] = delta * 100
                elif metric == "margin_pct":
                    change[metric]["change_pp"] = delta
        changes.append(change)
    return changes
