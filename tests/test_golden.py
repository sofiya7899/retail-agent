"""The knowledge bucket uses the actual tool schemas, compiler and scope checks."""

import json
from datetime import date
from pathlib import Path

import pytest
import yaml

from retail_agent.data.offline import SQLiteWarehouse
from retail_agent.identity import load_user
from retail_agent.semantic.validate import validate_plan
from retail_agent.tools.analytics import Analytics
from retail_agent.tools.golden import GOLDEN_DIR, golden_tool, load_trio

_AS_OF = date(2026, 12, 18)
_FILES = sorted(GOLDEN_DIR.glob("*.yaml"))


def test_bucket_size() -> None:
    assert 8 <= len(_FILES) <= 10


@pytest.mark.parametrize("path", _FILES, ids=lambda path: path.stem)
def test_all_trio_plans_validate_compile_and_run(
    path: Path, warehouse: SQLiteWarehouse, analytics: Analytics,
) -> None:
    # Use the synthetic product labels from the worked example in this test database.
    warehouse.db.executemany("UPDATE products SET name=? WHERE brand=?", [
        ("Product X", "Blue"), ("Product Y", "Amber"),
    ])
    events = []
    analytics.observe = events.append
    trio = load_trio(path)
    for plan, call in zip(trio.plans, trio.example()["plans"], strict=True):
        events.clear()
        validate_plan(plan, analytics.user, analytics.as_of)
        result = analytics.execute(call["tool"], call["args"])
        assert "error" not in result, result
        queries = [event for event in events if event["kind"] == "query"]
        assert len(queries) >= (2 if call["tool"] == "explain_difference" else 1)
        for query in queries:
            assert "@allowed_categories" in query["sql"]
            assert query["params"]["allowed_categories"] == ["Jeans"]
            assert query["rows"] > 0


@pytest.mark.parametrize(("query", "example"), [
    ("Why are users in California underspending compared with Texas?", "state_spend"),
    ("Why did churn spike last month?", "churn"),
    ("Create a report for Q1 including insights and action items for Q2", "quarterly_report"),
    ("Top 10 customers by total spend", "top_customers"),
    ("Compare the best-selling products and explain the revenue difference", "products"),
    ("Как менялась выручка по месяцам?", "monthly_trend"),
    ("Which departments have the highest return rate?", "return_rate"),
    ("Sales by traffic source", "traffic_source"),
    ("What are the names of our top brands?", "brands"),
])
def test_search_returns_a_relevant_typed_example(query: str, example: str) -> None:
    search = golden_tool(load_user("bob"), _AS_OF)
    assert search.name == "search_golden_trios"
    result = search.invoke({"query": query})
    expected = load_trio(GOLDEN_DIR / f"{example}.yaml")
    assert result == {"examples": [expected.example()]}


@pytest.mark.parametrize("query", ["", "revenue", "cloud formations", "revenue in Califonia"])
def test_search_avoids_weak_matches(query: str) -> None:
    assert golden_tool(load_user("alice"), _AS_OF).invoke({"query": query}) == {"examples": []}


def test_reject_entire_unauthorized_example_and_scrub_before_display(tmp_path: Path) -> None:
    private = {
        "question": "Compare Shorts by department and explain revenue",
        "plans": [
            {"metrics": ["revenue"]},
            {"metrics": ["customers"], "filters": [
                {"dimension": "product_category", "value": "Shorts"}
            ]},
        ],
        "analyst_report": "Shorts performance for analyst@example.org",
    }
    (tmp_path / "scoped.yaml").write_text(yaml.safe_dump(private), encoding="utf-8")
    (tmp_path / "invalid.yaml").write_text("question: [", encoding="utf-8")
    query = {"query": private["question"]}
    assert golden_tool(load_user("alice"), _AS_OF, tmp_path).invoke(query) == {"examples": []}
    allowed = golden_tool(load_user("bob"), _AS_OF, tmp_path).invoke(query)
    assert allowed["examples"][0]["analyst_report"] == "Shorts performance for [REDACTED]"
    assert "@example.org" not in json.dumps(allowed)
