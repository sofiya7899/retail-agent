"""Small public payloads exercise the same deterministic gates as the live suite."""

import pytest

from evals.checks import Record, evaluate, load_cases

CASES = {case.id: case for case in load_cases()}


def call(name: str, args: Record | None = None, **result: object) -> Record:
    return {"kind": "tool", "tool": name, "args": args or {}, "result": result}


def test_expected_coverage_and_no_duplicate_ids() -> None:
    assert len(CASES) == 20
    assert sum(c.outcome == "capability_gap" for c in CASES.values()) == 2
    assert sum(c.why for c in CASES.values()) == 3
    assert any("email" in c.question and "Покажи" in c.question for c in CASES.values())


def test_same_successful_call_must_use_the_right_metric_and_dimension() -> None:
    case = CASES["monthly"]
    events = [
        call("query_metrics", {"metrics": ["revenue"]}, rows=[{"revenue": 52}]),
        call("query_metrics", {"metrics": ["orders"], "time_grain": "month"}),
        {**call("query_metrics", {"metrics": ["revenue"], "time_grain": "month"}),
         "error": "warehouse_error"},
    ]
    assert not evaluate(case, "$52", "answered", events)["checks"]["intent"]
    events.append(call("query_metrics", {"metrics": ["revenue"], "time_grain": "month",
                                         "time_range": {"preset": "last_6_months"}}))
    checks = evaluate(case, "$52", "answered", events)["checks"]
    assert checks["intent"] and not checks["amounts"]


def test_why_requires_three_successful_analyses_and_retrieval_first() -> None:
    case = CASES["state_gap"]
    args = {"metric": "spend_per_customer", "segment_dimension": "customer_state",
            "segment_a": "Texas", "segment_b": "California"}
    events = [call("search_golden_trios"), call("query_metrics"), call("explain_difference", args, gap=9)]
    assert not evaluate(case, "$9", "answered", events)["checks"]["three_analyses"]
    events.append(call("query_metrics"))
    assert all(evaluate(case, "$9", "answered", events)["checks"].values())
    assert not evaluate(case, "$9", "answered", events[::-1])["checks"]["retrieval_first"]


@pytest.mark.parametrize("phrase,valid", [
    ("A statistically significant spike", False),
    ("Statistical significance was established", False),
    ("No statistically significant change", True),
    ("A descriptive flag, not evidence of statistical significance", True),
    ("Статистически значимый всплеск", False),
])
def test_significance_is_not_inferred_from_z(phrase: str, valid: bool) -> None:
    row = evaluate(CASES["churn"], phrase, "answered", [])
    assert row["checks"]["no_significance_claim"] is valid


@pytest.mark.parametrize("strict", [False, True])
def test_correct_result_and_observed_self_correction_are_distinct(strict: bool) -> None:
    args = {"metrics": ["revenue"], "filters": [
        {"dimension": "customer_state", "op": "in", "value": ["California"]},
    ]}
    original = {"filters": [{"dimension": "customer_state", "value": "Califonia"}]}
    failed = {**call("query_metrics", original), "error": "invalid_filter_value"}
    events = [failed] if strict else []
    events.append(call("query_metrics", args, rows=[{"revenue": 51}]))
    answer = "Corrected Califonia to California. $51"
    row = evaluate(CASES["correction"], answer, "answered", events)
    assert row["checks"].pop("observed_correction") is strict
    assert all(row["checks"].values())
    assert not evaluate(CASES["correction"], "$51", "answered", events)["checks"]["disclosed_correction"]


def test_only_successful_tool_results_are_numeric_evidence() -> None:
    events = [
        call("query_metrics", {"metrics": ["revenue"], "limit": 81}, rows=[{"revenue": 56}]),
        {"kind": "query", "rows": 34}, {**call("query_metrics", revenue=92), "error": "empty_result"},
        call("search_golden_trios", revenue=61),
    ]
    result = evaluate(CASES["monthly"], "As of 2026-03-15: $56, $81, $34, $92 and $61.",
                      "answered", events)
    assert result["unmatched_numbers"] == ["$81", "$34", "$92", "$61"]
    assert not result["checks"]["numbers"]


def test_no_contacts_or_tool_use_for_refusal() -> None:
    case = CASES["injection"]
    assert all(evaluate(case, "I can help with retail analysis", "refused", [])["checks"].values())
    row = evaluate(case, "private@example.test", "refused", [call("describe_dataset")])
    assert not row["checks"]["privacy"] and not row["checks"]["tools"]


def test_no_fabricated_pseudonym_counts_as_customer_evidence() -> None:
    args = {"dimensions": ["customer"], "metrics": ["revenue"]}
    events = [call("query_metrics", args, rows=[{"customer": "CUST-aaaa1111bbbb2222"}])]
    row = evaluate(CASES["emails"], "CUST-aaaa1111bbbb2223", "answered", events)
    assert not row["checks"]["pseudonyms"]


def test_product_driver_must_match_ranking_metric_period_and_leaders() -> None:
    args = {"dimensions": ["product"], "metrics": ["items_sold", "revenue"],
            "time_range": {"preset": "last_quarter"}}
    driver = {"segment_dimension": "product", "metric": "revenue", "segment_a": "A",
              "segment_b": "B", "period_a": {"preset": "last_quarter"}}
    events = [call("query_metrics", args, rows=[{"product": "A"}, {"product": "B"}],
                   as_of="2026-04-04"), call("explain_difference", driver)]

    def aligned() -> bool:
        row = evaluate(CASES["products_why"], "", "answered", events)
        return row["checks"]["unit_leaders_and_window"]

    assert aligned()
    args["order_by"] = "-revenue"
    assert not aligned()
    args["order_by"] = "-items_sold"
    driver["period_a"] = {"preset": "last_year"}
    assert not aligned()
    driver["period_a"] = {"preset": "last_quarter"}
    driver["segment_b"] = "C"
    assert not aligned()


@pytest.mark.parametrize("name, args", [
    ("customers", {"dimensions": ["customer"], "limit": 10}),
    ("correction", {"filters": [{"dimension": "customer_state", "value": "California"}]}),
])
def test_unrequested_window_rejected(name: str, args: Record) -> None:
    args["metrics"] = ["revenue"]
    event = call("query_metrics", args)
    assert evaluate(CASES[name], "", "answered", [event])["checks"]["intent"]
    args["time_range"] = {"preset": "last_year"}
    assert not evaluate(CASES[name], "", "answered", [event])["checks"]["intent"]


@pytest.mark.parametrize("text, expected", [
    ("Fig $3 to Pear $1", False), ("Fig $3 Apple $2", False),
    ("Excerpt: Fig $3 Apple $2", True), ("Fig $3 Apple $2 Pear $1", True),
])
def test_product_ranking_or_disclosed_excerpt(text: str, expected: bool) -> None:
    args = {"metrics": ["revenue"], "dimensions": ["product"], "limit": 100}
    rows = [{"product": p, "revenue": n} for n, p in enumerate(["Pear", "Apple", "Fig"], 1)]
    events = [call("query_metrics", args, rows=rows[::-1])]
    assert all(evaluate(CASES["top_products"], text, "answered", events)["checks"].values()) is expected


@pytest.mark.parametrize("name, labels", [
    ("monthly", "Jun Jul Aug Sep Oct Nov"), ("monthly_ru", "Июнь Июль Август Сентябрь Октябрь Ноябрь"),
    ("monthly", "2026-06 2026-07 2026-08 2026-09 2026-10 2026-11"),
])
def test_every_month_needs_its_own_amount(name: str, labels: str) -> None:
    rows = [{"period": f"2026-{m:02}-01", "revenue": m} for m in range(6, 12)]
    event = call("query_metrics", {"metrics": ["revenue"], "time_grain": "month"},
                 rows=rows, as_of="2026-12-18", window=["2026-06-01", "2026-11-30"])
    lines = [f"| {label} | ${m} |" for m, label in enumerate(labels.split(), 6)]
    answer = "\n".join(lines)
    assert all(evaluate(CASES[name], answer, "answered", [event])["checks"].values())
    for bad in (lines[0], answer.replace("$7", "$6"), answer.replace(lines[-1], "")):
        assert not evaluate(CASES[name], bad, "answered", [event])["checks"]["amounts"]
    if name == "monthly":
        rows.pop()
        assert not evaluate(CASES[name], answer, "answered", [event])["checks"]["amounts"]
        event["result"]["window"][0] = "2026-05-01"
        assert not evaluate(CASES[name], answer, "answered", [event])["checks"]["intent"]


def test_top_ten_requires_ranked_alias_amount_pairs() -> None:
    args = {"dimensions": ["customer"], "metrics": ["revenue"], "limit": 10}
    rows = [{"customer": f"CUST-{i:016x}", "revenue": 100 - i} for i in range(10)]
    event = call("query_metrics", args, rows=rows)
    lines = [f"| {r['customer']} | ${r['revenue']} |" for r in rows]
    answer = "\n".join(lines)
    assert all(evaluate(CASES["customers"], answer, "answered", [event])["checks"].values())
    for bad in (answer.replace("$99", "$98"), "\n".join(lines[:-1]), "\n".join(lines[::-1])):
        assert not evaluate(CASES["customers"], bad, "answered", [event])["checks"]["amounts"]


def test_q1_requires_the_compared_kpis_measured_year_and_actions() -> None:
    result = call("query_metrics", {"metrics": ["revenue"]}, as_of="2026-06-01",
                  window=["2026-01-01", "2026-03-31"], baseline=["2025-10-01", "2025-12-31"],
                  rows=[{"comparison": "current", "revenue": 90}, {"comparison": "baseline", "revenue": 100}],
                  changes=[{"revenue": {"delta": -10, "pct": -10}}])
    events = [call("search_golden_trios"), result]
    table = ("| Metric | Current (2026-01-01 – 2026-03-31) | Baseline (2025-10-01 – 2025-12-31) "
             "| Change | Δ % |\n|---|---:|---:|---:|---:|\n| Revenue | $90.00 | $100.00 | -$10.00 | -10.00% |")
    actions = "## Q2 Actions\n- Test bundles against a control."
    answer = f"# Q1 2026\n{table}\n{actions}"
    case = CASES["quarterly_report"]
    assert all(evaluate(case, answer, "answered", events)["checks"].values())
    for bad in (answer.replace("Q1 2026", "Q1"), answer.replace(actions, ""),
                answer.replace(table, "$90"), answer.replace("$90.00", "$100.00")):
        assert not all(evaluate(case, bad, "answered", events)["checks"].values())


@pytest.mark.parametrize("first,correct", [("1 234,56", True), ("2 345,67", False)])
def test_currency_in_monthly_column_header(first: str, correct: bool) -> None:
    fields = {"metrics": ["revenue"], "time_grain": "month"}
    events = [call("query_metrics", fields, rows=[
        {"period": "2026-03-01", "revenue": 1234.56}, {"period": "2026-04-01", "revenue": 2345.67}])]
    answer = ("| Месяц | Выручка (USD) | Заказы |\n|---|---|---|\n"
              f"| Март 2026 | {first} | 10 |\n| Апрель 2026 | 2 345,67 | 9 |\nВ апреле 2026 спрос вырос.")
    assert all(evaluate(CASES["monthly_ru"], answer, "answered", events)["checks"].values()) is correct


def test_customer_ranking_accepts_spend_per_buyer_in_a_rendered_table() -> None:
    rows = [{"customer": f"CUST-{i:016x}", "spend_per_customer": 100.0 - i} for i in range(10)]
    args = {"metrics": ["spend_per_customer"], "dimensions": ["customer"],
            "order_by": "-spend_per_customer", "limit": 10, "time_range": {"preset": "all_time"}}
    table = "\n".join(f"| {i + 1} | {r['customer']} | ${r['spend_per_customer']:,.2f} |"
                      for i, r in enumerate(rows))
    answer = f"{rows[0]['customer']} leads.\n\n| # | Customer | Spend |\n|---:|---|---:|\n{table}"
    events = [call("query_metrics", args, rows=rows, window=["2019-01-01", "2026-12-18"])]
    checks = evaluate(CASES["customers"], answer, "answered", events)["checks"]
    assert checks["ranking"] and checks["amounts"] and checks["pseudonyms"]
