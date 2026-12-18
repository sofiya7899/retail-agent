import pytest

from retail_agent.safety.scrub import scrub_text


@pytest.mark.parametrize("detail", [
    "person+analytics@example.org", "user@ex\u200bample.com", "имя@пример.рф",
    "(415) 555-0199", "415-555-0199", "4155550199", "1.415.555.0199",
    "+1 (415) 555-0199", "+44 20 7946 0958", "+7 (916) 123-45-67",
    "8 (999) 123-45-67", "8-999-123-45-67", "89991234567",
    "600 000 000", "600000000", "600 00 00 00", "900-123-456",
    "Calle de Ejemplo 123", "Calle de Ejemplo, 123", "C/ Ejemplo nº 123",
    "123 Main Street", "221B Baker St.", "1600 Pennsylvania Ave",
    "45 E. 42nd St, Apt 7", "60 North Lake Parkway", "15 Rose Way",
    "37.7749, -122.4194", "-33.865143,151.209900", "51.5074° N, 0.1278° W",
    "person＠example．test", "＋34 611 222 333", "415‑555‑0199", "sk-" + "x" * 24,
])
def test_redacts_contact_details_locations_and_keys(detail: str) -> None:
    assert scrub_text(detail) == "[REDACTED]"
    assert scrub_text(f"Contact: {detail}!") == "Contact: [REDACTED]!"


@pytest.mark.parametrize("text", [
    "CUST-0123456789abcdef", "CUST-1234567890", "Top 100 products by revenue",
    "Q1 2026-01-01 to 2026-03-31", "Revenue $12,345.67. Churn 14.6%.",
    "Как менялась выручка за 2025 год?", "Count 1,000,000 orders",
    "[$100.50, $102.25]", "Group 18-24 and 25-34",
    "Revenue $600000000.00", "$ 600 000 000", "USD 600 000 000", "600 000 000 USD", "CUST-612345678",
])
def test_preserves_business_data(text: str) -> None:
    assert scrub_text(text) == text
