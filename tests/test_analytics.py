import json
from unittest.mock import Mock

import pytest

from retail_agent.data.warehouse import CompiledQuery, QueryResult, WarehouseError
from retail_agent.tools.analytics import Analytics

NOVEMBER = {"preset": "last_month"}


def test_tool_schemas_and_bound_scope(analytics: Analytics) -> None:
    tools = {t.name: t for t in analytics.tools()}
    assert len(tools) == 4
    assert tools["describe_dataset"].invoke({})["categories"] == ["Jeans"]
    data = tools["query_metrics"].invoke({
        "metrics": ["revenue", "orders", "customers", "aov"],
        "dimensions": ["product_category"], "time_range": NOVEMBER,
    })
    assert data["window"] == ["2026-11-01", "2026-11-30"]
    assert len(data["rows"]) == 1
    row = data["rows"][0]
    assert row["product_category"] == "Jeans"
    assert row["customers"] == row["orders"] == 22
    assert row["revenue"] == 8 * 22.5 + 14 * 32.5
    assert row["aov"] == pytest.approx(row["revenue"] / 22, abs=0.01)


def test_customer_salt_is_bound_but_not_observed(analytics: Analytics) -> None:
    events = []
    analytics.observe = events.append
    result = analytics.execute("query_metrics", {
        "metrics": ["revenue"], "dimensions": ["customer"], "order_by": "-revenue", "limit": 10,
    })
    assert len(result["rows"]) == 10
    assert all(r["customer"].startswith("CUST-") for r in result["rows"])
    assert analytics.salt not in json.dumps([events, result])
    assert "@salt" in events[-1]["sql"]
    assert "salt" not in events[-1]["params"]
    assert result["truncated"] and events[-1]["rows"] == 11


def test_grouped_series_discloses_truncation(exec_analytics: Analytics) -> None:
    data = exec_analytics.execute("query_metrics", {
        "metrics": ["revenue"], "dimensions": ["customer_state", "brand", "product_category"],
        "time_grain": "month",
        "time_range": {"preset": "custom", "start": "2025-01-01", "end": "2026-03-31"},
    })
    assert data["truncated"] and len(data["rows"]) == 100
    assert data["rows"][-1]["period"] == "2026-01-01"


@pytest.mark.parametrize("limit, truncated", [(1, True), (2, False)])
def test_lookahead_is_per_window_and_excluded_from_changes(
    analytics: Analytics, limit: int, truncated: bool,
) -> None:
    data = analytics.execute("query_metrics", {
        "metrics": ["revenue"], "dimensions": ["brand"], "order_by": "brand",
        "time_range": NOVEMBER, "compare_to": "previous_period", "limit": limit,
    })
    assert data["truncated"] is truncated
    assert [r["comparison"] for r in data["rows"]] == ["current"] * limit + ["baseline"] * limit
    assert len(data["changes"]) == limit


def test_comparison_has_matching_numeric_evidence(analytics: Analytics) -> None:
    data = analytics.execute("query_metrics", {
        "metrics": ["revenue"], "time_range": NOVEMBER, "compare_to": "previous_period",
    })
    assert data["baseline"] == ["2026-10-01", "2026-10-31"]
    assert data["changes"][0]["revenue"]["delta"] == pytest.approx(22)


def test_churn_and_segment_contributions(analytics: Analytics) -> None:
    result = analytics.execute("analyze_retention", {"segment_by": "customer_state"})
    last = result["series"][-1]
    assert last["period"] == "2026-11-01"
    assert last["at_risk"] == 28 and last["churned"] == 6
    assert last["spike"]
    assert result["segment_contributions"][0]["segment"] == "California"
    assert result["segment_contributions"][0]["contribution_pp"] == pytest.approx(600 / 28)


@pytest.mark.parametrize("mix", [[], ["traffic_source"]])
def test_state_gap_uses_real_subqueries(analytics: Analytics, mix: list[str]) -> None:
    events = []
    analytics.observe = events.append
    result = analytics.execute("explain_difference", {
        "metric": "spend_per_customer", "segment_dimension": "customer_state",
        "segment_a": "California", "segment_b": "Texas", "period_a": NOVEMBER,
        "mix_dimensions": mix,
    })
    assert result["gap"] == pytest.approx(-10)
    assert sum(result["contributions"].values()) == pytest.approx(-10)
    assert len([e for e in events if e["kind"] == "query"]) == 2 + len(mix)
    if mix:
        assert "unavailable" in result["mix"]["traffic_source"]


def test_validation_precedes_execution(analytics: Analytics) -> None:
    analytics.warehouse = Mock()
    bad = analytics.execute("query_metrics", {
        "metrics": ["orders"], "filters": [{"dimension": "customer_state", "value": "Califonia"}],
    })
    assert bad["error"] == "invalid_filter_value"
    assert "California" in bad["suggestions"]
    assert analytics.execute("query_metrics", {"sql": "user text"})["error"] == "invalid_arguments"
    analytics.warehouse.run.assert_not_called()


def test_optional_mix_propagates_warehouse_failures(analytics: Analytics) -> None:
    execute = analytics.warehouse.run

    def run(query: CompiledQuery) -> QueryResult:
        if "traffic_source" in query.sql:
            raise WarehouseError("too_expensive")
        return execute(query)

    analytics.warehouse = Mock(run=run)
    result = analytics.execute("explain_difference", {
        "metric": "aov", "segment_dimension": "customer_state", "segment_a": "Texas",
        "segment_b": "California", "mix_dimensions": ["traffic_source"],
    })
    assert result["error"] == "too_expensive"


@pytest.mark.parametrize("reason", ["too_expensive", "warehouse_error"])
def test_failed_transport_never_returns_raw_messages(analytics: Analytics, reason: str) -> None:
    analytics.warehouse = Mock()
    analytics.warehouse.run.side_effect = WarehouseError(reason)
    result = analytics.execute("query_metrics", {"metrics": ["orders"]})
    assert result["error"] == reason
    assert result["suggestions"]


def test_empty_is_not_zero(analytics: Analytics) -> None:
    result = analytics.execute("query_metrics", {
        "metrics": ["revenue"], "filters": [{"dimension": "brand", "value": "Nonexistent"}],
    })
    assert result["error"] == "empty_result"


def test_point_changes_use_the_metric_scale(analytics: Analytics) -> None:
    metrics = ["return_rate", "margin_pct", "repeat_customer_share", "revenue"]
    data = analytics.execute("query_metrics", {
        "metrics": metrics, "time_range": NOVEMBER, "compare_to": "previous_period",
    })
    change = data["changes"][0]
    for metric in ("return_rate", "repeat_customer_share"):
        assert change[metric]["change_pp"] == pytest.approx(change[metric]["delta"] * 100)
    assert change["margin_pct"]["change_pp"] == change["margin_pct"]["delta"]
    assert "change_pp" not in change["revenue"]


def test_schema_diagnostics_do_not_repeat_untrusted_keys_or_values(analytics: Analytics) -> None:
    from dataclasses import replace

    events = []
    tools = replace(analytics, observe=events.append).tools()
    query = next(tool for tool in tools if tool.name == "query_metrics")
    result = query.invoke({"metrics": "sensitive_value", "private_key": "do_not_echo"})
    assert "metrics: list_type" in result and "arguments: extra_forbidden" in result
    assert events[0]["issues"] and "private_key" not in repr(events)
    assert "sensitive_value" not in result and "do_not_echo" not in result
