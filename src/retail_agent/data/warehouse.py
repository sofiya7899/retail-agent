"""Small shared contract for the compiler and its two execution targets."""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

type Scalar = str | int | float | bool | date
type Params = dict[str, Scalar | list[Scalar] | tuple[Scalar, ...]]


@dataclass(frozen=True)
class CompiledQuery:
    sql: str
    params: Params = field(repr=False)


@dataclass(frozen=True)
class QueryResult:
    rows: list[dict[str, Any]]
    bytes_processed: int = 0


class WarehouseError(Exception):
    """Stable codes only, never provider messages or bound values."""

    def __init__(self, code: str = "warehouse_error") -> None:
        self.code = code
        super().__init__(code)


class Warehouse(Protocol):
    def run(self, query: CompiledQuery) -> QueryResult: ...
