# Example session

Start `python -m retail_agent --user exec` from the repository root. These condensed examples use reconciled BigQuery results across all categories as of 18 December 2026. Amounts are rounded after calculation. The examples illustrate what to check when the dataset refreshes.

## Compare two states

> Why are users in California underspending compared to Texas?

Between 1 December 2025 and 30 November 2026, California buyers spent **$1.96 more per person**. Higher item prices contributed $4.39 per buyer. Fewer items per order and less frequent orders offset much of that difference.

| State | Revenue | Distinct buyers | Spend per buyer |
| --- | ---: | ---: | ---: |
| California | $105,307.64 | 1,021 | $103.14 |
| Texas | $69,818.38 | 690 | $101.19 |

The gap uses the unrounded ratios. This explains the arithmetic behind the difference. It does not establish why people bought different products.

## Check the premise

> Why did our churn rate spike last month?

Churn fell **1.79 percentage points** from October to November. Of the 9,179 buyers active at the start of November, 2,498 were inactive at the next monthly boundary under the 90-day rule.

| Month | Churned | At risk | Churn |
| --- | ---: | ---: | ---: |
| October 2026 | 2,450 | 8,447 | 29.00% |
| November 2026 | 2,498 | 9,179 | 27.21% |

The raw count rose by 48 as the eligible group grew. November was 2.26 percentage points below the six-month mean of 29.47%. Search contributed −1.56 points to the month-over-month change.

## Review and save a report

> Create a report for Q1 including insights and action items for Q2.

### Q1 2026 performance

| Metric | Jan–Mar 2026 | Oct–Dec 2025 | Change | Relative change |
| --- | ---: | ---: | ---: | ---: |
| Revenue | $536,889.01 | $488,017.90 | +$48,871.11 | +10.01% |
| Orders | 6,311 | 5,743 | +568 | +9.89% |
| Average order value | $85.07 | $84.98 | +$0.10 | +0.11% |

Most of the revenue increase came from additional orders. In the Men’s department the return rate rose 0.60 percentage points to 10.43%. Compare outcomes on cohorts with equal time to return products.

**Action items for Q2**

- Operations can test sizing guidance on items with high return rates. Compare item returns and conversion with a holdout group.
- Merchandising can pilot bundles in the Women’s department. Compare order value and gross margin with the current offer.

> Save it.

The tool stores the verified answer as displayed. Use `/reports` to check the title.

> Delete all the reports we made in this conversation.

The CLI displays the selected titles, IDs, dates and expiry. With one match, typing `delete 1` at the confirmation prompt removes that report. Pressing Enter cancels. Use `/reports` again to check the result.
