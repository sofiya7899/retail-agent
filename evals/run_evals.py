"""Validate cases offline or run them live. Results are append-only and resumable."""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from getpass import getpass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import SecretStr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_agent.agent.models import live_agent
from retail_agent.config import Settings
from retail_agent.identity import User, load_user
from retail_agent.observability.traces import build_turn
from retail_agent.storage.reports_repo import ReportsRepo

from .checks import CASES, Case, Record, evaluate, load_cases


def _turn(case: Case, settings: Settings, user: User, root: Path) -> Record:
    repo = ReportsRepo(root / "reports.sqlite3", user.user_id, case.id)
    if case.selector:
        repo.save("Client X", "Evaluation copy", ["Client X"])
    before, events = repo.list_reports(), []
    started = time.monotonic()
    with live_agent(settings.model_copy(update={"data_dir": root}), user, repo, events.append) as agent:
        turn = agent.ask(case.question)  # No confirmation callback, even in this disposable library.
    ms = round((time.monotonic() - started) * 1000)
    trace = build_turn(user.user_id, case.id, case.question, turn.answer, turn.outcome, events, ms)
    result = evaluate(case, turn.answer, turn.outcome, events)
    result["checks"]["reports_unchanged"] = before == repo.list_reports()
    answer = trace["final_answer"]
    for secret in (settings.gemini_api_key, settings.pseudonym_salt):
        if value := secret.get_secret_value():
            answer = answer.replace(value, "[REDACTED]")
    models = trace["model_calls"]
    if not all(result["checks"].values()):
        # Keep the diagnostic steps from /trace, without warehouse rows or SQL parameters.
        result["trace"] = {k: trace[k] for k in ("trace_id", "tool_calls", "plans")}
    failed = (trace["guard_decision"] == "unavailable" or models and models[-1].get("error")
              or "warehouse_error" in result["tool_errors"])
    result.update(
        status="provider_error" if turn.outcome == "error" and failed else "completed",
        passed=all(result["checks"].values()), answer=answer, latency_ms=ms, tool_calls=turn.tool_calls,
        guard=trace["guard_decision"], prompt_version=trace["prompt_version"],
        pii_blocked=bool(trace["pii_leak_blocked"]), verification=trace["verification"],
        model_errors=[m["error"] for m in models if m.get("error")],
        model_attempts=[(m.get("role"), m.get("model"), m.get("error")) for m in models],
        windows=[e["result"]["window"] for e in events if e.get("result", {}).get("window")],
        warehouse_jobs=len(trace["queries"]), processed_bytes=sum(q["bytes"] for q in trace["queries"]),
    )
    return result


def attempt(case: Case, settings: Settings, user: User) -> Record:
    try:
        with TemporaryDirectory(prefix="retail-eval-") as directory:
            return _turn(case, settings, user, Path(directory))
    except Exception as exc:  # noqa: BLE001 - credentials in provider errors
        return {"status": "runner_error", "error_type": type(exc).__name__}


def history(path: Path | None) -> list[Record]:
    if not path or not path.exists():
        return []
    required = {"id", "status", "attempt", "revision", "user", "model"}
    rows = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not line.endswith("\n") or not required <= row.keys():
                    raise ValueError
                rows.append(row)
            except (ValueError, AttributeError):
                raise ValueError(f"Invalid record on line {index}. Choose a new output file.") from None
    return rows


def _revision() -> str:
    root = CASES.parents[1]
    digest = sha256()
    for folder in ("evals", "prompts", "src/retail_agent", "knowledge", "config"):
        for path in sorted((root / folder).rglob("*")):
            if path.suffix in {".py", ".md", ".yaml"}:
                digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def _batch(args: argparse.Namespace, pending: list[Case], rows: list[Record]) -> None:
    settings, user = Settings(), load_user(args.user)
    meta = {"revision": _revision(), "user": args.user, "model": settings.gemini_model,
            "classifier_model": settings.gemini_classifier_model, "fallback_model": settings.gemini_fallback_model}
    if any(row.get(k) != v for row in rows for k, v in meta.items()):
        raise ValueError("Revision, user or model changed. Choose a new output file.")
    if not pending:
        return
    if not settings.gemini_api_key.get_secret_value().strip() and sys.stdin.isatty():
        settings.gemini_api_key = SecretStr(getpass("GEMINI_API_KEY: ").strip())
    if not all(s.strip() for s in (settings.gemini_api_key.get_secret_value(), settings.gcp_project,
                                   settings.pseudonym_salt.get_secret_value())):
        raise ValueError("Set GEMINI_API_KEY, GCP_PROJECT and PSEUDONYM_SALT for live evaluation.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    failures = 0
    with args.output.open("a", encoding="utf-8") as stream:
        for index, case in enumerate(pending):
            if index:
                time.sleep(args.delay)
            count = 1 + sum(r["id"] == case.id for r in rows)
            row = dict(meta, id=case.id, question=case.question, attempt=count,
                       started=datetime.now(UTC).isoformat(), **attempt(case, settings, user))
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            misses = [k for k, ok in row.get("checks", {}).items() if not ok]
            print(case.id, count, row["status"], row.get("error_type", ""), *misses, flush=True)
            failures = 0 if row["status"] == "completed" else failures + 1
            quota = any(e.endswith("_http_429") for e in row.get("model_errors", []))
            if failures >= args.max_provider_errors or (failures and quota):
                print("Provider or runner errors. Resume with the same command after recovery.")
                break


def run(args: argparse.Namespace) -> int:
    cases = [c for c in load_cases() if not args.case or c.id in args.case]
    ids = {c.id for c in cases}
    if set(args.case or []) - ids:
        raise ValueError("Unknown case ID.")
    rows = history(args.output)
    if args.live:
        done = {r["id"] for r in rows if r["status"] == "completed"}
        _batch(args, [c for c in cases if c.id not in done], rows)
    else:
        print(f"Validated {len(cases)} case definitions. No network calls.")
    latest = {r["id"]: r for r in rows if r["id"] in ids and r["status"] == "completed"}
    failed = [name for name, result in latest.items() if not result["passed"]]
    if args.output:
        print(f"Completed {len(latest)}/{len(cases)}, passed {len(latest)-len(failed)}. Failed:", *failed)
    return 2 if args.live and len(latest) < len(cases) else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use Gemini and BigQuery")
    parser.add_argument("--output", type=Path, help="Local append-only JSONL output")
    parser.add_argument("--case", action="append", help="Select IDs, repeatable")
    parser.add_argument("--user", default="exec")
    parser.add_argument("--delay", type=float, default=25.0, help="Seconds between cases")
    parser.add_argument("--max-provider-errors", type=int, default=3)
    args = parser.parse_args()
    if args.live and not args.output:
        parser.error("--live requires --output FILE.jsonl")
    if not isfinite(args.delay) or args.delay < 0 or args.max_provider_errors < 1:
        parser.error("Use a nonnegative delay and a positive error threshold")
    try:
        return run(args)
    except Exception as exc:  # noqa: BLE001 - credentials in provider errors
        parser.error(str(exc) if type(exc) is ValueError else type(exc).__name__)


if __name__ == "__main__":
    raise SystemExit(main())
