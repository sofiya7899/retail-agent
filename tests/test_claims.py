from retail_agent.analysis.claims import evidence


def test_only_explicit_units_use_successful_results_and_displayed_precision() -> None:
    data = [{"rows": [{"revenue": 1234.558, "orders": 55}]}, {"error": "empty_result", "aov": 51}]
    text = "Q1 2026 top 10: **$1,234.56** ($1.23K), 1 234,56 USD. $1,234.55, $55, €1,235, $51."
    assert evidence(text, data)[:2] == (7, ["$1,234.55", "$55", "€1,235", "$51"])


def test_changes_use_the_magnitude_unless_signed() -> None:
    data = [{"changes": [{"revenue": {"delta": -168, "pct": -3.51}}], "change_pp": -1.7899}]
    text = "Revenue fell by $168 (-3.51%), churn down 1.79 pp. +$168, +1.79 pp, 1.79%, $3.51."
    assert evidence(text, data)[:2] == (7, ["+$168", "+1.79 pp", "1.79%", "$3.51"])


def test_rates_driver_shares_and_contributions_keep_distinct_units() -> None:
    data = [{"contributions": {"items_per_order": -12.56}, "share_of_gap_pct": {"items_per_order": 31.4}},
            {"churn_rate": .27, "change_from_baseline_pp": .137}]
    assert evidence("−$12.56 (31.4%), 27%, 14 bps", data)[:2] == (4, [])
    assert evidence("$31.40, 12.56%, -27%, 27 pp", data)[1] == ["$31.40", "12.56%", "-27%", "27 pp"]


def test_explicit_signs_and_foreign_currency_cannot_borrow_usd_values() -> None:
    data = [{"gap": 4.39}]
    assert evidence("- $4.39\n- USD 4.39", data)[:2] == (2, [])
    for text in ("− $4.39", "$-4.39", "€4.39", "4.39 GBP", "CAD 4.39"):
        assert evidence(text, data)[:2] == (1, [text])


def test_direct_growth_and_decline_claims_respect_the_delta() -> None:
    assert evidence("Revenue grew by $168 (3.51%).", [{"revenue": {"delta": -168}}])[1][0] == "$168"
    assert evidence("Revenue fell by $168.", [{"revenue": {"delta": 168}}])[1] == ["$168"]


def test_numbers_inside_returned_labels_are_not_claims() -> None:
    rows = [{"product": "Paul Fredrick 100% Wool Suit", "revenue": 4186.0}]
    answer = "| 1 | Paul Fredrick 100% Wool Suit | $4,186.00 |"
    assert evidence(answer, [{"rows": rows}])[1] == []
    assert evidence("Paul Fredrick grew 100%.", [{"rows": rows}])[1] == ["100%"]
