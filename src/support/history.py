"""What happened to every question, one line per step, in one SQLite file.

Lines can only be added. The database itself refuses to change or delete one.
That does not stop someone who can replace the whole file.
"""

import json
import os
import sqlite3
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

TABLES = """
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket INTEGER NOT NULL,
    at TEXT NOT NULL,
    step TEXT NOT NULL,
    who TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS by_ticket ON history(ticket);
-- One question gets one of each of these, so two reviewers can't both decide on it.
CREATE UNIQUE INDEX IF NOT EXISTS once ON history(ticket, step) WHERE step IN ('asked', 'ruled', 'reviewed');
CREATE TRIGGER IF NOT EXISTS no_change BEFORE UPDATE ON history
    BEGIN SELECT RAISE(ABORT, 'history lines cannot be changed'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON history
    BEGIN SELECT RAISE(ABORT, 'history lines cannot be deleted'); END;
-- INSERT OR REPLACE deletes the old line without asking the trigger above, so it is refused here.
CREATE TRIGGER IF NOT EXISTS no_replace BEFORE INSERT ON history
    WHEN EXISTS (SELECT 1 FROM history WHERE id = NEW.id OR (
        ticket = NEW.ticket AND step = NEW.step AND step IN ('asked', 'ruled', 'reviewed')))
    BEGIN SELECT RAISE(ABORT, 'history lines cannot be replaced'); END;
"""


class AlreadyDone(Exception):
    """This step was already taken for this question."""


class History:
    def __init__(self, path: str = None):
        self.path = path or os.environ.get("SHOP_DB", "data/shop.db")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            # Lets the pages and the API use the file together. If two start at once and one finds
            # the file locked, the other has already set this.
            with suppress(sqlite3.OperationalError):
                db.execute("PRAGMA journal_mode=WAL")
            db.executescript(TABLES)

    @contextmanager
    def _open(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def open_ticket(self, who: str, data: Dict) -> int:
        """Adds the first line for a new question, and returns its number."""
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")  # so two questions at once can't get the same number
            ticket = db.execute("SELECT COALESCE(MAX(ticket), 0) + 1 FROM history").fetchone()[0]
            self._add(db, ticket, "asked", who, data)
        return ticket

    def add(self, ticket: int, step: str, who: str, data: Dict) -> None:
        with self._open() as db:
            self._add(db, ticket, step, who, data)

    @staticmethod
    def _add(db, ticket, step, who, data) -> None:
        at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        try:
            db.execute("INSERT INTO history (ticket, at, step, who, data) VALUES (?, ?, ?, ?, ?)",
                       (ticket, at, step, who, json.dumps(data, ensure_ascii=False)))
        except sqlite3.IntegrityError:
            raise AlreadyDone(f"Question {ticket} already has the step {step!r}.") from None

    def lines(self, ticket: int = None) -> List[Dict]:
        """All lines in order, or those of one question."""
        where, values = ("WHERE ticket = ?", (ticket,)) if ticket is not None else ("", ())
        with self._open() as db:
            rows = db.execute(f"SELECT id, ticket, at, step, who, data FROM history {where} ORDER BY id", values)
            return [dict(zip(("id", "ticket", "at", "step", "who", "data"), (*r[:5], json.loads(r[5])))) for r in rows]
