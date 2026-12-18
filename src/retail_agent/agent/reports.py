"""Model-facing report summaries. The private preview travels as a tool artifact."""

import sqlite3
from typing import Annotated, Any

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState

from retail_agent.safety.scrub import scrub_text
from retail_agent.storage.reports_repo import ReportsRepo, ReportSummary
from retail_agent.tools.reports import ReportTools


def _summary(report: ReportSummary) -> dict[str, str]:
    return {"title": scrub_text(report.title), "created": report.created_at.date().isoformat()}


def _error() -> dict[str, Any]:
    return {
        "error": "report_error",
        "message": "Could not complete the report operation.",
        "suggestions": ["Check the report details or try again later."],
    }


def _preview_tool(reports: ReportTools) -> BaseTool:
    @tool(response_format="content_and_artifact")
    def request_report_deletion(
        mention: str | None = None, this_conversation: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Preview saved reports by literal mention OR this conversation. Confirmation is external."""
        if (this_conversation and mention is not None) or (
            not this_conversation and not (mention or "").strip()
        ):
            return {
                "error": "invalid_arguments",
                "message": "Choose one report selector.",
                "suggestions": ["Use a literal mention or this_conversation=true."],
            }, None
        try:
            plan = reports.request_report_deletion(mention, this_conversation)
        except (ValueError, sqlite3.Error):
            return _error(), None
        if mention and "[redacted]" in mention.casefold():
            return {"error": "report_error",
                    "message": "Use a non-sensitive title or phrase to identify the reports."}, None
        if plan is None:
            return {"matched": 0}, None
        return {"matched": len(plan.items)}, plan.model_dump(mode="json")

    return request_report_deletion


def report_tools(repo: ReportsRepo) -> list[BaseTool]:
    reports = ReportTools(repo)

    @tool
    def save_report(
        title: str, entities: list[str], state: Annotated[dict[str, Any], InjectedState]
    ) -> dict[str, Any]:
        """Save the last verified answer exactly as shown, on an explicit save request."""
        body = state.get("verified_answer")
        if (
            not body or state.get("evidence") != "none" or state.get("failures")
            or state.get("revised") or state.get("decision") not in {"save", "not_run"}
        ):
            return {"error": "report_error", "message": "No verified report to save"}
        try:
            summary = reports.save_report(title, body, entities)
            return {"saved": _summary(summary)}
        except (ValueError, sqlite3.Error):
            return _error()

    @tool
    def list_reports() -> dict[str, Any]:
        """List titles and dates of your saved reports across conversations."""
        try:
            return {"reports": [_summary(item) for item in reports.list_reports()]}
        except (ValueError, sqlite3.Error):
            return _error()

    return [save_report, list_reports, _preview_tool(reports)]
