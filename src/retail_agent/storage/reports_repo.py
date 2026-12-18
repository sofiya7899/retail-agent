"""A report library bound to one trusted owner and conversation."""

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from retail_agent.safety.scrub import scrub_text

from .db import initialize, transaction


class StaleSelection(ValueError):
    """The preview is no longer valid. Request a fresh one."""


class ReportSummary(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    conversation_id: str
    created_at: datetime
    title: str
    version: int = 1


class DeletionPlan(BaseModel):
    model_config = ConfigDict(frozen=True)
    plan_id: str
    owner: str
    conversation_id: str
    items: tuple[ReportSummary, ...]
    expires_at: datetime

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.items)

    @property
    def confirmation(self) -> str:
        return f"delete {len(self.items)}"


def _now() -> datetime:
    return datetime.now(UTC)


def _matches(row: sqlite3.Row, term: str) -> bool:
    values = (row["title"], row["body_md"], *json.loads(row["entities"]))
    return any(term in value.casefold() for value in values)


def _fingerprint(plan: DeletionPlan) -> str:
    return hashlib.sha256(plan.model_dump_json().encode()).hexdigest()


@dataclass(frozen=True)
class ReportsRepo:
    path: Path
    owner: str
    conversation_id: str

    def __post_init__(self) -> None:
        if not self.owner.strip() or not self.conversation_id.strip():
            raise ValueError("Missing report scope")
        initialize(self.path)

    def save(self, title: str, body_md: str, entities: list[str]) -> ReportSummary:
        if not title.strip() or not title.isprintable() or not body_md.strip():
            raise ValueError("Provide a single-line title and report content")
        item = ReportSummary(
            id=uuid4().hex,
            conversation_id=self.conversation_id,
            created_at=_now(),
            title=scrub_text(title.strip()),
        )
        body = scrub_text(body_md)
        key = hashlib.sha256(json.dumps([self.owner, item.title, body]).encode()).hexdigest()
        # A retry reuses the row, including pre-migration reports. After deletion use a new ID.
        with transaction(self.path, write=True) as db:
            existing = db.execute(
                """SELECT id, conversation_id, created_at, title, version FROM reports
                   WHERE owner=? AND (save_key=? OR (save_key IS NULL AND title=? AND body_md=?))
                   ORDER BY created_at, id LIMIT 1""", (self.owner, key, item.title, body)
            ).fetchone()
            if existing:
                return ReportSummary(**existing)
            db.execute(
                """INSERT INTO reports (id, owner, conversation_id, created_at, title,
                                        body_md, entities, save_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (item.id, self.owner, self.conversation_id, item.created_at.isoformat(),
                 item.title, body,
                 json.dumps([scrub_text(e.strip()) for e in entities if e.strip()]), key),
            )
        return item

    def list_reports(self) -> list[ReportSummary]:
        with transaction(self.path) as db:
            rows = db.execute(
                """SELECT id, conversation_id, created_at, title, version FROM reports
                   WHERE owner=? ORDER BY created_at, id""", (self.owner,)
            )
            return [ReportSummary(**row) for row in rows]

    def _select(
        self, db: sqlite3.Connection, mention: str | None, this_conversation: bool
    ) -> tuple[ReportSummary, ...]:
        if this_conversation:
            if mention is not None:
                return ()
            rows = db.execute(
                """SELECT id, conversation_id, created_at, title, version FROM reports
                   WHERE owner=? AND conversation_id=? ORDER BY created_at, id""",
                (self.owner, self.conversation_id),
            )
            return tuple(ReportSummary(**row) for row in rows)
        term = (mention or "").strip().casefold()
        if not term or "[redacted]" in term:
            return ()
        rows = db.execute(
            "SELECT * FROM reports WHERE owner=? ORDER BY created_at, id", (self.owner,)
        )
        return tuple(ReportSummary(**row) for row in rows if _matches(row, term))

    def preview(self, mention: str | None, this_conversation: bool) -> DeletionPlan | None:
        with transaction(self.path, write=True) as db:
            db.execute(
                "DELETE FROM pending_deletions WHERE owner=? AND conversation_id=?",
                (self.owner, self.conversation_id),
            )
            items = self._select(db, mention, this_conversation)
            if not items:
                return None
            plan = DeletionPlan(
                plan_id=uuid4().hex,
                owner=self.owner,
                conversation_id=self.conversation_id,
                items=items,
                expires_at=_now() + timedelta(minutes=5),
            )
            db.execute(
                "INSERT INTO pending_deletions (owner, conversation_id, fingerprint) VALUES (?, ?, ?)",
                (self.owner, self.conversation_id, _fingerprint(plan)),
            )
            return plan

    def finish(self, plan: DeletionPlan, reply: str | None) -> int:
        """Consume exactly one preview. Called by the human interface only."""
        if (plan.owner, plan.conversation_id) != (self.owner, self.conversation_id):
            raise PermissionError("Wrong report scope")
        with transaction(self.path, write=True) as db:
            consumed = db.execute(
                """DELETE FROM pending_deletions
                    WHERE owner=? AND conversation_id=? AND fingerprint=?""",
                (self.owner, self.conversation_id, _fingerprint(plan)),
            )
            if consumed.rowcount != 1:
                return self._receipt(db, plan)
            if reply != plan.confirmation:
                return 0
            # Keep the prompt consumed even when a later row fails validation.
            db.execute("SAVEPOINT selection")
            try:
                return self._delete_frozen(db, plan)
            except (StaleSelection, sqlite3.Error) as exc:
                db.execute("ROLLBACK TO selection")
                error = exc
        raise error

    def _receipt(self, db: sqlite3.Connection, plan: DeletionPlan) -> int:
        row = db.execute(
            """SELECT affected FROM deletion_receipts
               WHERE plan_id=? AND owner=? AND conversation_id=? AND fingerprint=?""",
            (plan.plan_id, self.owner, self.conversation_id, _fingerprint(plan)),
        ).fetchone()
        if not row:
            raise StaleSelection("Preview cancelled, superseded or invalid")
        return row["affected"]

    def _delete_frozen(self, db: sqlite3.Connection, plan: DeletionPlan) -> int:
        if _now() >= plan.expires_at:
            raise StaleSelection("Preview expired")
        for item in plan.items:
            result = db.execute(
                "DELETE FROM reports WHERE id=? AND owner=? AND conversation_id=? AND version=?",
                (item.id, self.owner, item.conversation_id, item.version),
            )
            if result.rowcount != 1:
                raise StaleSelection("Reports changed")
        db.execute(
            """INSERT INTO deletion_receipts
               (plan_id, owner, conversation_id, fingerprint, affected) VALUES (?, ?, ?, ?, ?)""",
            (plan.plan_id, self.owner, self.conversation_id, _fingerprint(plan), len(plan.items)),
        )
        if _now() >= plan.expires_at:
            raise StaleSelection("Preview expired")
        return len(plan.items)
