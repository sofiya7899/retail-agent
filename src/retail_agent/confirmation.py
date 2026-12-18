"""The human prompt is intentionally separate from model-facing report tools."""

from retail_agent.safety.scrub import scrub_text
from retail_agent.storage.reports_repo import DeletionPlan


def ask_confirmation(plan: DeletionPlan) -> str | None:
    """Show every frozen report before accepting a single reply outside the chat."""
    print(f"Selected {len(plan.items)} report(s). Expires at {plan.expires_at.isoformat()}.")
    for item in plan.items:
        print(f"{item.id[:12]}  {item.created_at.date()}  {scrub_text(item.title)}")
    try:
        return input(f"Type '{plan.confirmation}' to delete these reports, or Enter to cancel: ")
    except (EOFError, KeyboardInterrupt):
        return None
