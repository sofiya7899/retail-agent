"""Short-lived SQLite transactions. No connection is held during confirmation."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def transaction(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(path, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        with db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db


def initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with transaction(path, write=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS reports (
            id TEXT PRIMARY KEY, owner TEXT NOT NULL, conversation_id TEXT NOT NULL,
            title TEXT NOT NULL, body_md TEXT NOT NULL, entities TEXT NOT NULL,
            created_at TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1
        )""")
        db.execute("""CREATE INDEX IF NOT EXISTS reports_by_owner
                      ON reports(owner, created_at, id)""")
        if "save_key" not in {row["name"] for row in db.execute("PRAGMA table_info(reports)")}:
            db.execute("ALTER TABLE reports ADD COLUMN save_key TEXT")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS reports_by_key ON reports(save_key)")
        db.execute("""CREATE TRIGGER IF NOT EXISTS bump_report_version
            AFTER UPDATE ON reports WHEN NEW.version = OLD.version
            BEGIN
                UPDATE reports SET version = OLD.version + 1 WHERE id = NEW.id;
            END""")
        db.execute("""CREATE TABLE IF NOT EXISTS pending_deletions (
            owner TEXT NOT NULL, conversation_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
            PRIMARY KEY (owner, conversation_id)
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS deletion_receipts (
            plan_id TEXT PRIMARY KEY, owner TEXT NOT NULL, conversation_id TEXT NOT NULL,
            fingerprint TEXT NOT NULL, affected INTEGER NOT NULL
        )""")
