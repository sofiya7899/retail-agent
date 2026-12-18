"""Bound parameters, preflight estimates and server-side billing caps."""

from datetime import date
from typing import Any

from google.cloud import bigquery as bq

from .warehouse import CompiledQuery, Params, QueryResult, WarehouseError

_TYPES = {bool: "BOOL", int: "INT64", float: "FLOAT64", str: "STRING", date: "DATE"}


def _parameters(params: Params) -> list[Any]:
    bound: list[Any] = []
    for name, value in params.items():
        if isinstance(value, (tuple, list)):
            if not value or len({type(v) for v in value}) != 1:
                raise WarehouseError("invalid_arguments")
            bound.append(bq.ArrayQueryParameter(name, _TYPES[type(value[0])], list(value)))
        else:
            bound.append(bq.ScalarQueryParameter(name, _TYPES[type(value)], value))
    return bound


class BigQueryWarehouse:
    def __init__(
        self, project: str, max_bytes: int, *, client: bq.Client | None = None, timeout: int = 30
    ) -> None:
        if max_bytes <= 0 or timeout <= 0:
            raise ValueError("Positive billing and time limits required")
        self.project = project
        self.max_bytes = max_bytes
        self.client = client
        self.timeout = timeout

    def _submit(self, query: CompiledQuery, *, dry: bool) -> bq.QueryJob:
        if self.client is None:
            self.client = bq.Client(project=self.project, location="US")
        config = bq.QueryJobConfig(
            use_legacy_sql=False, dry_run=dry, use_query_cache=not dry,
            query_parameters=_parameters(query.params),
        )
        if not dry:
            config.maximum_bytes_billed = self.max_bytes
            config.job_timeout_ms = self.timeout * 1000
        return self.client.query(
            query.sql, job_config=config, location="US", timeout=self.timeout,
            retry=None, job_retry=None,
        )

    def run(self, query: CompiledQuery) -> QueryResult:
        try:
            estimate = self._submit(query, dry=True).total_bytes_processed
            if estimate is None or estimate > self.max_bytes:
                raise WarehouseError("too_expensive")
            job = self._submit(query, dry=False)
            try:
                result = job.result(timeout=self.timeout, retry=None, job_retry=None)
                return QueryResult([dict(row) for row in result], job.total_bytes_processed or 0)
            except TimeoutError:
                job.cancel(timeout=5, retry=None)
                raise
        except WarehouseError:
            raise
        except Exception:  # noqa: BLE001 - prevent SDK errors from leaking credentials or parameters
            raise WarehouseError() from None
