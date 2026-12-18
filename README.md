# Retail analytics assistant

Ask a sales question in the terminal, inspect the evidence and save the report. Gemini selects analytical tools. Python builds parameterized queries for BigQuery’s public `thelook_ecommerce` dataset and computes the comparisons.

| Question | Finding |
| --- | --- |
| Why are California customers underspending compared with Texas? | California customers actually spent **$1.96 more per buyer** over the last 12 complete months. Higher item prices outweighed fewer items per order and less frequent orders. |
| Why did churn spike last month? | Churn **fell from 29.00% to 27.21%** in November, down 1.79 percentage points. |
| Create a Q1 report with action items for Q2. | Revenue reached **$536,889.01**, up 10.01% from Q4. Orders rose 9.89%. Test sizing guidance on items with high return rates and compare returns against a control group. |

These are reconciled summaries of BigQuery results for all categories as of 18 December 2026. The public dataset changes.

[Example session](docs/sample_session.md) · [Architecture and diagrams](docs/ARCHITECTURE.md) · [Evaluation results](docs/eval_results.md)

## Quickstart

Use Python 3.12+ and run commands from the repository root. Profiles, prompts and examples load relative to that directory.

| Step | macOS / Linux | Windows Command Prompt |
| --- | --- | --- |
| Create an environment | `python3 -m venv .venv` | `py -3 -m venv .venv` |
| Activate | `source .venv/bin/activate` | `.venv\Scripts\activate.bat` |
| Create local settings once | `cp .env.example .env` | `copy .env.example .env` |

```sh
python -m pip install -r requirements.txt
gcloud auth application-default login
```

Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) for the login step. Enable the BigQuery API in a project where your account can [run jobs](https://cloud.google.com/bigquery/docs/running-queries#required_permissions) and read the public dataset.

Set `GCP_PROJECT` and a [Gemini API key](https://aistudio.google.com/apikey) in `.env`. Generate `PSEUDONYM_SALT` with `python -c "import secrets; print(secrets.token_hex(32))"` and keep it stable for repeatable customer rankings.

```sh
python -m retail_agent --user exec
```

Try **Monthly revenue for the last six complete months** followed by **Break that down by department**. Ask for a report, then type **Save it**. To remove it, request **Delete the reports from this conversation**. Check the titles in the separate preview. Press Enter to cancel or type the displayed `delete N` within five minutes.

Use `/trace` to inspect the last turn, `/sql` for its latest query and `/reports` for saved titles. `/new` starts a fresh conversation, `/help` lists commands and `/exit` quits.

**Access and cost.** [Profiles](config/users.yaml) give `alice` Jeans, `bob` Shorts and `exec` all categories. The local user can select any profile. Use synthetic data, avoid personal information and keep `.env` and `.data/` private. Gemini and BigQuery may incur charges. The default 1 GB cap applies to each query. A single turn can run several queries.

**Configuration.** Both inference and screening default to `gemini-3.8-flash`, the configuration of the [recorded live run](docs/eval_results.md). The sample configuration sets `GEMINI_FALLBACK_MODEL=gemini-3.1-flash-lite` for one retry on eligible failures, including HTTP 503 during screening. Leave it empty to retry the primary model. BigQuery uses [Application Default Credentials](https://cloud.google.com/docs/authentication/set-up-adc-local-dev-environment) separately from the Gemini key. Edit [persona.md](prompts/persona.md) to change the tone on the next turn.

## Code map

Python lines by package, including comments and blank lines. The analytical core accounts for 2,289 of the 3,607 application lines.

| Layer | Package | Lines | Responsibility |
| --- | --- | ---: | --- |
| Core | [agent](src/retail_agent/agent/) | 1,269 | LangGraph routing, model calls, verification, KPI and ranking tables, confirmation |
| Core | [semantic](src/retail_agent/semantic/) | 607 | Catalog, typed plans, date windows, access scope and SQL compilation |
| Core | [analysis](src/retail_agent/analysis/) | 413 | Spend drivers, churn cohorts and numeric evidence |
| Integration | [tools](src/retail_agent/tools/) | 330 | Analytical tools, report operations and retrieval of analyst examples |
| Integration | [data](src/retail_agent/data/) | 185 | BigQuery execution and an offline SQLite adapter |
| Support | [safety](src/retail_agent/safety/) | 146 | Intent classification and redaction |
| Support | [storage](src/retail_agent/storage/) | 244 | Saved reports, deletion previews and receipts |
| Support | [observability](src/retail_agent/observability/) | 212 | Turn logs, trace display and aggregate metrics |
| Interface | [retail_agent](src/retail_agent/) | 201 | CLI, settings, profile loading and human input |
| Verification | [tests](tests/) | 3,010 | Offline scenarios, fixtures and regression tests |
| Verification | [evals](evals/) | 397 | Scenario runner and deterministic checks |

## Verification

Run the offline checks without credentials. Reinstall the package after editing `src/` to update the installed CLI.

```sh
python -m pip install pytest ruff sqlglot==30.41.0
python -m pip check
ruff check .
python -m pytest -m "not live"
python -m evals.run_evals
```

The last command validates the [20 case definitions](evals/cases.yaml). To exercise Gemini and BigQuery, run the following command. Repeating it resumes incomplete cases. Use a fresh output path after changing the implementation, models or cases. Failed cases retain the tool sequence and validation details from `/trace` in the private JSONL file.

```sh
python -m evals.run_evals --live --output .data/evals.jsonl --delay 25
```

After a chat session, `python -m retail_agent.observability.metrics .data/traces.jsonl` summarizes latency, errors, retries and usage.
