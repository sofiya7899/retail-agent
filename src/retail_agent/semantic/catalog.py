"""Public definitions and validation facts, independent of the SQL dialect."""

from datetime import date

# Lower bound for the public theLook order history. The caller supplies the UTC upper bound.
DATA_START = date(2019, 1, 1)
STATUSES = ("Cancelled", "Complete", "Processing", "Returned", "Shipped")
CATEGORIES = (
    "Accessories", "Active", "Blazers & Jackets", "Clothing Sets", "Dresses",
    "Fashion Hoodies & Sweatshirts", "Intimates", "Jeans", "Jumpsuits & Rompers",
    "Leggings", "Maternity", "Outerwear & Coats", "Pants", "Pants & Capris", "Plus",
    "Shorts", "Skirts", "Sleep & Lounge", "Socks", "Socks & Hosiery", "Suits",
    "Suits & Sport Coats", "Sweaters", "Swim", "Tops & Tees", "Underwear",
)
STATES = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "District of Columbia", "Florida", "Georgia", "Hawaii", "Idaho",
    "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland",
    "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana",
    "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York",
    "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah",
    "Vermont", "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming",
)

METRICS = {
    "revenue": "USD sales excluding Cancelled and Returned items",
    "orders": "Distinct orders with sold items",
    "items_sold": "Items excluding Cancelled and Returned",
    "customers": "Distinct buyers of sold items",
    "aov": "Revenue per order",
    "orders_per_customer": "Orders per buyer",
    "spend_per_customer": "Revenue per buyer",
    "items_per_order": "Sold items per order",
    "avg_item_price": "Revenue per sold item",
    "gross_margin": "Revenue less catalog cost of sold items, USD",
    "margin_pct": "Gross margin as a percentage of revenue (0–100 scale)",
    "return_rate": "Returned fraction of all matching items",
    "cancel_rate": "Cancelled fraction of all matching items",
    "new_customers": "Buyers making their first in-scope purchase in this group",
    "repeat_customer_share": "Fraction of buyers with two or more sold orders in this group",
}

BUYER_DIMENSIONS = {
    "customer_state": "State or region (filter using US state names)",
    "customer_country": "Country",
    "customer_city": "City",
    "customer_gender": "Gender code (F or M)",
    "customer_age_band": "Age group (<18, 18-24, 25-34, 35-44, 45-54, 55+)",
    "traffic_source": "Customer acquisition source",
}
DIMENSIONS = {
    "order_month": "First day of order month",
    "order_quarter": "First day of order quarter",
    "order_week": "Monday of order week",
    "product_category": "Product category",
    "product_department": "Product department",
    "brand": "Brand",
    "product": "Product name",
    **BUYER_DIMENSIONS,
    "order_status": "Order status",
    "customer": "Pseudonymous ranking only, no demographic linkage",
    "customer_tenure_band": "Days from registration to order (0-29, 30-89, 90-364, 365+)",
}
