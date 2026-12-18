"""Report operations exposed to the assistant. Confirmation stays outside the tool set."""

from dataclasses import dataclass

from retail_agent.storage.reports_repo import DeletionPlan, ReportsRepo, ReportSummary


@dataclass(frozen=True)
class ReportTools:
    repo: ReportsRepo

    def save_report(self, title: str, body_md: str, entities: list[str]) -> ReportSummary:
        """Save the user's report. Include the business entities mentioned in its text."""
        return self.repo.save(title, body_md, entities)

    def list_reports(self) -> list[ReportSummary]:
        """List summaries of the user's saved reports across conversations."""
        return self.repo.list_reports()

    def request_report_deletion(
        self, mention: str | None = None, this_conversation: bool = False
    ) -> DeletionPlan | None:
        """Preview only. Supply either a literal mention or this_conversation=True."""
        return self.repo.preview(mention, this_conversation)
