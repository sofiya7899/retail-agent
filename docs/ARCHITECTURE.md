# Retail analytics architecture

The CLI answers questions about sales, customers and product performance. The prototype runs locally with Gemini, BigQuery and SQLite. The [production design](#production-design) adds authenticated access, shared state and managed operations.

## One conversation turn

```mermaid
flowchart TD
    CLI["CLI and local profile"] --> Guard{"Redact and classify"}
    Guard -->|"Unrelated, unsafe or unavailable"| Stop["Refusal or service message"]
    Guard -->|"Complex question"| Retrieve["Find an authorized example"]
    Guard -->|"Simple request"| Agent["Gemini with typed tools"]
    Retrieve --> Agent
    Agent -->|"Plan"| Tools["LangGraph ToolNode"]
    Tools --> Query["Validate and compile"]
    Query --> BQ[("BigQuery")]
    BQ --> Review["Review result and budget"]
    Query -->|"Plan error"| Review
    Tools --> Reports[("SQLite reports")]
    Reports -->|"Deletion preview"| Confirm{"Human confirmation"}
    Confirm -->|"Exact reply"| Commit["Recheck and delete"]
    Confirm -->|"Cancel"| Finish["Reply and trace"]
    Commit --> Finish
    Reports -->|"Save receipt"| Finish
    Reports -->|"List"| Review
    Review -->|"Result or repair"| Agent
    Review -->|"Budget spent"| Finish
    Agent -->|"Draft"| Verify{"Check evidence"}
    Verify -->|"One revision"| Agent
    Verify -->|"Release or withhold"| Finish
```

I have hands-on experience building and testing multi-step analytics workflows with [LangGraph](../src/retail_agent/agent/graph.py). I chose it for this assistant because conditional edges let the agent revise failed plans, and `interrupt()` pauses report deletion for human approval. SQLite checkpoints preserve the exact selection while the user decides.

Gemini Flash-Lite handles structured screening and tool selection. A small model keeps repeated calls affordable. Its output is a proposal. Pydantic checks the schema and the [compiler](../src/retail_agent/semantic/compiler.py) owns every BigQuery statement. The analyst sees up to six recent exchanges, the current catalog, the UTC cutoff and the profile’s scope.

For a “why” question the assistant should test the premise, quantify drivers and check a segment. For example, a comparison of spending by state starts with revenue per distinct buyer in a shared window. A driver call measures the effects of purchase frequency, basket size and item price. A further breakdown tests the leading explanation. These are associations. The evaluation checks the actual calls as well as the final answer.

## Data and calculations

The compiler starts with `order_items` joined to `products`. It adds `users` for permitted buyer attributes and `orders` for order status. The profile’s categories apply in the first common table expression, before history calculations, dates or filters. SQL identifiers come from the catalog. Bound parameters carry dates, values, category grants and the pseudonym salt.

| Measure | Definition |
| --- | --- |
| Revenue | Sum of item sale prices in USD, excluding items currently marked Cancelled or Returned. Use the UTC item creation date. Historical totals may change as statuses change. |
| Order value and buyer spend | Divide scoped revenue by distinct sold orders or buyers. A basket containing several categories contributes only eligible items. Recompute distinct counts at each grain. |
| Margin and returns | Gross margin deducts catalog cost from sold revenue. Missing sold-item cost makes margin unavailable. Return rate divides returned items by all matching items. |
| Period comparisons | Match the same groups across inclusive windows. Whole months use calendar boundaries. Relative change is 100 × (current − baseline) / abs(baseline). A zero baseline leaves it undefined. Changes in rates use percentage points. |
| Drivers | [Decomposition](../src/retail_agent/analysis/drivers.py) allocates the gap using logarithmic means, with a midpoint calculation for nonpositive values. Mix breakdowns must reconcile to total revenue and item counts. Overlapping groups use item weights. |

**Churn.** A buyer is at risk if they purchased within the 90 days before a period opens, by default. They churn if the most recent purchase is more than 90 days old at the next boundary. Only complete periods count. Segment contributions divide churned buyers in each segment by the entire opening cohort and difference those shares across periods.

[Retention analysis](../src/retail_agent/analysis/retention.py) reports the prior-period change separately from the gap to the trailing mean. A spike requires a descriptive z-score of at least two against three to six consecutive prior periods with nonzero variance. Gaps reset the history. This rule provides no significance test.

**Reports.** A named quarter without a year means its latest complete occurrence. The verifier requires the matching quarter and year, a comparison with the preceding quarter and an action section. [Python formats the KPI table](../src/retail_agent/agent/kpi.py) from ungrouped rows, including dates, deltas and relative changes. The model supplies interpretation, owners, proposed experiments and caveats. Missing comparisons appear as dashes. The same rule covers a single ranking or time series: [Python renders the ordered table](../src/retail_agent/agent/tables.py) and the model writes a short summary. A repaired filter value is disclosed by the application. Contact requests skip the model and return a fixed pseudonymous revenue ranking.

## Access, privacy and saved reports

- `--user` selects a trusted local profile. A workstation user can change it. Profile checks demonstrate category scoping and report ownership within the application.
- The catalog excludes raw customer identifiers, names, street addresses and contact details. SQL derives salted `CUST-` aliases. Customer rankings require at least five eligible buyers per window, a window of seven days or more, no time grain, no second dimension and only optional category filters.
- Sales groups require five buyers. Return-only and cancellation-only statistics use five participants so that returned or cancelled orders remain in the denominator. Retention pools small segments and withholds results if the pool is still too small. Pseudonyms remain linkable. Repeated overlapping queries can reveal information through differences.
- [Redaction](../src/retail_agent/safety/scrub.py) covers common contact, location and key formats in free text. It cannot recognize every name or encoding. For requests classified as seeking contact details, Python formats the alternative ranking from returned aliases and amounts.
- `save_report` takes a title and entities. The graph supplies the last verified analytical answer exactly as displayed. Repeating the same owner, title and body reuses the saved row. A failed draft clears the saveable answer.

**Deletion.** The [report repository](../src/retail_agent/storage/reports_repo.py) selects the owner’s reports by a literal phrase in the title, content or entities, or by the active conversation. The preview freezes IDs, versions, owner, conversation and a five-minute expiry. The model has no confirmation tool.

The [CLI](../src/retail_agent/confirmation.py) displays each title, ID prefix and date. Only the exact `delete N` at this separate prompt authorizes deletion. Any other input cancels. A transaction consumes the preview fingerprint, rechecks every row and rolls back the entire selection on a mismatch. A receipt makes a repeated completion safe.

**Local storage.** Under `.data/`, `reports.sqlite3` contains the library and receipts, `checkpoints.sqlite3` holds graph state, and `traces.jsonl` records turns. New sessions and `/new` start fresh conversations. Deletion removes the library entry. Related text may remain in checkpoints, logs and backups. Protect these files with workstation access controls.

## Recovery and observability

| Failure | Behaviour |
| --- | --- |
| Classifier timeout, invalid result or outage | Stop the free-text request safely. Transient server errors allow one retry with the configured fallback or the primary classifier. Both attempts use the same schema and screening policy. Local slash commands remain available. |
| Analyst model failure | Allow one extra attempt on eligible failures with jitter and an optional fallback. Respect short retry hints and stop on daily quota exhaustion. |
| Bad plan, empty result or warehouse error | Return a typed error with safe suggestions. A retry can fix a spelling error or remove a sparse breakdown. The graph checks that requested filters and applicable periods survive the repair. |
| Oversized scan or result | Dry-run each query in the US location, reject unknown or excessive estimates and apply a server-side billing cap. Cancel on result timeout. Fetch one extra row per window to flag partial rankings. Reject retention results above 5,000 rows. |
| Failed drill-downs | When the failure budget runs out after at least two successful analyses, the model gets one final turn without tools to answer from verified results. |
| Unsupported answer | Check explicit currency and rate claims against successful tool results for this turn and validate customer aliases. For explicitly labeled rows, check the first financial amount against the named group. Request one revision. If it still fails, show only the checked query results rendered by Python, with a note, or withhold when there are none. Counts, choice of denominator and qualitative conclusions still need independent review. |

A turn stops at ten tool calls or three consecutive failures. Retrieval counts toward the limit. A driver tool can run several queries, each with a 30-second job timeout and its own byte cap. Total cost and latency vary by turn.

Use `/trace` to follow classification, model attempts, validation failures and corrections. `/sql` shows the most recent statement. [JSONL traces](../src/retail_agent/observability/traces.py) link the scrubbed question and answer to a conversation, prompt digest, tool arguments, SQL, query bytes, row counts, model usage and outcome. They omit raw result rows and salts. A trace write failure produces a warning.

Track p50/p95 latency, refusals, plan errors, recovery after failures, tool calls, warehouse bytes and estimated model cost. Count unpriced calls separately. An answered turn still needs an accuracy check.

## Production design

```mermaid
flowchart TD
    Client["Executive chat"] -->|"HTTPS"| IAP["Identity-Aware Proxy"]
    IAP -->|"Signed identity"| API["FastAPI and LangGraph on Cloud Run"]
    API <-->|"State, grants and reports"| PG[("Cloud SQL for PostgreSQL")]
    API <-->|"Screened context and plans"| LLM["Gemini on Vertex AI"]
    API <-->|"Typed plan and aggregates"| Executor["Private Cloud Run executor"]
    Executor -->|"Recheck grants and budget"| PG
    Executor <-->|"Read-only jobs"| Views[("BigQuery authorized views")]
    Archive[("Cloud Storage analyst archive")] --> Publish["Review and index job"]
    Publish -->|"Approved revision"| PG
    PG --> Relay["Transactional outbox relay"]
    Relay -->|"Job IDs"| Queue["Pub/Sub"]
    Queue --> Worker["Report worker"]
    Worker --> Executor
    Worker -->|"Result and receipt"| PG
```

**Identity and compute.** Verify the signed subject and tenant at the API. Resolve current grants server-side. Only the private executor has read access to authorized warehouse views. Use distinct service identities, workload credentials, encrypted transport and Secret Manager for keys. Cloud Run scales the API and executor independently. Bound instance counts and database pools to protect downstream quotas.

**Consistency.** PostgreSQL transactions coordinate grants, conversation leases, checkpoint versions, reports, preferences and confirmations across instances. Deduplicate client message IDs. Pin each turn to a grant version and a validated warehouse snapshot. Recheck access before execution and release. A separate authenticated, CSRF-protected endpoint consumes a one-use confirmation bound to the session, exact selection and grant version.

**Data lifecycle.** Validate freshness, join cardinality, null costs and status codes before publishing a warehouse snapshot. Partition operational records by tenant, apply row policies, encrypt storage and limit diagnostic access. Expire temporary context automatically. Agree retention schedules for reports, logs, receipts and backups with data owners. Propagate erasure to derived stores and test regional failover and restores.

### Analyst knowledge and intent

The prototype searches [nine synthetic analyst examples](../knowledge/golden_trios/) with BM25Plus. Each combines a question, typed analytical plans and an interpretation. All plans must validate against the current profile before retrieval. The best relevant example supplies a method. Fresh tool results supply the figures. An empty index leaves the catalog available.

In production, keep historical question–SQL–report trios in a restricted, versioned Cloud Storage bucket. An analyst maps the SQL to catalog plans, reconciles the results against a reference snapshot, removes sensitive details and assigns permissions. Publish reviewed versions only. Filter by tenant and grants before combining lexical and vector search in PostgreSQL. Revalidate each plan, log the selected revision and withdraw examples when their metrics change.

Evaluate [Jev AI](https://github.com/jev-ai/jev-api) as an optional intent classifier after a data-handling review. Start with scrubbed, held-out multilingual questions and a fixed set of intent labels including an unknown option. Compare false approvals, missed intents, latency and cost with Gemini before any rollout. Keep authorization, SQL compilation and destructive actions independent of this decision.

### Learning, persona and quality

- **User preferences.** Conversation context carries format requests today. Store confirmed format, depth and chart preferences per user and report type in production. Prefer explicit instructions for this turn. Suggest a default after repeated choices and allow editing or resetting it.
- **System improvement.** Group sanitized failures by intent and component. Reproduce each issue with a reference result, add a regression case and test the change on held-out paraphrases. Require analyst review before adding an example or changing a metric.
- **Persona.** The CLI reloads [persona.md](../prompts/persona.md) each turn. Give editors a production interface with preview, approval, scheduled activation and rollback. Pin the style revision per report. Keep safety policy and metric definitions outside the editor.
- **Release tests.** Run the [offline suite](../tests/) and [live scenarios](../evals/cases.yaml) on pinned versions. Independently reconcile scope, grain, periods, totals and actions. Compare retrieval on and off. Block release on unauthorized output, unsafe writes or incorrect reference figures.
- **UX.** Ask executives to explain a variance, refine it, save a report and cancel deletion. Measure unaided completion, time, corrections, abandonment and whether users can identify every selected report. Pilot changes with a small group and roll back regressions.

### Operations and new capabilities

Reserve token, time and byte budgets per turn. Record external job IDs before retrying uncertain results. Apply backpressure and open a circuit during sustained outages. Correlate Cloud Trace and Cloud Logging with opaque request, attempt and job IDs. Disable automatic payload capture. Alert on privacy incidents, duplicate writes, rising error rates, queue age and cost per completed task.

Register new tools with a typed schema, permission, timeout and budget. A chart service can accept a scoped result reference and approved axes. Web search receives only a public topic and returns dated citations treated as untrusted text.

For long reports and email, write a job and outbox record together. Publish only its ID to Pub/Sub. A worker rechecks grants and deduplicates delivery. Require separate confirmation of recipients and version before sending a protected report link. Reconcile ambiguous provider receipts and move persistent failures to a dead-letter queue.
