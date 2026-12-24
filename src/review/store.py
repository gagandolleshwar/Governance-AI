"""The log of answers and what people decided about them, in one SQLite file."""

import json
import os
import random
import sqlite3
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

RANDOM_CHECKS = 0.1  # share of all answers a person reads no matter what the score says
RISKY_PER_RANDOM = 4  # in the queue, one random check comes after this many risky answers

TABLES = """
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY,
    logged_at TEXT NOT NULL,
    source TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    risk REAL NOT NULL,
    reasons TEXT NOT NULL,
    random_check INTEGER NOT NULL,
    checks TEXT,
    known_bad INTEGER
);
CREATE TABLE IF NOT EXISTS decisions (
    answer_id INTEGER PRIMARY KEY REFERENCES answers(id),
    decided_at TEXT NOT NULL,
    bad INTEGER NOT NULL,
    note TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str = None):
        self.path = path or os.environ.get("REVIEW_DB", "data/review.db")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            # This lets the page and the API use the file together. The setting stays with the file, so
            # when two programs start at once and one finds it locked, the other has already set it.
            with suppress(sqlite3.OperationalError):
                db.execute("PRAGMA journal_mode=WAL")
            db.executescript(TABLES)

    @contextmanager
    def _open(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def add(self, answers: Iterable[Dict], source: str, rng: random.Random = None) -> List[int]:
        """Log scored answers. Each needs prompt, response, risk and reasons.

        Whether an answer becomes a random check is settled here, before anyone
        reads it and without looking at its score.
        """
        rng, ids = rng or random.Random(), []
        with self._open() as db:
            for a in answers:
                known = a.get("known_bad")
                row = db.execute(
                    "INSERT INTO answers (logged_at, source, prompt, response, risk, reasons, random_check, checks,"
                    " known_bad) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (_now(), source, a["prompt"], a["response"], float(a["risk"]), json.dumps(a["reasons"]),
                     int(rng.random() < RANDOM_CHECKS), json.dumps(a.get("checks")),
                     None if known is None else int(known)))
                ids.append(row.lastrowid)
        return ids

    def decide(self, answer_id: int, bad: bool, note: str = "") -> None:
        """Save a decision. Deciding again replaces the first one."""
        with self._open() as db:
            if not db.execute("SELECT 1 FROM answers WHERE id = ?", (answer_id,)).fetchone():
                raise KeyError(answer_id)
            db.execute("INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?)", (answer_id, _now(), int(bad), note))

    def undo(self, answer_id: int) -> None:
        with self._open() as db:
            db.execute("DELETE FROM decisions WHERE answer_id = ?", (answer_id,))

    def answers(self) -> pd.DataFrame:
        """Every answer with its decision, if it has one. *bad* is empty until someone decides."""
        with self._open() as db:
            df = pd.read_sql("SELECT a.*, d.bad, d.note, d.decided_at FROM answers a"
                             " LEFT JOIN decisions d ON d.answer_id = a.id ORDER BY a.id", db)
        df["reasons"] = df.reasons.map(json.loads)
        df["checks"] = df.checks.map(lambda c: json.loads(c) if c else None)
        return df.astype({"random_check": bool, "bad": "Int64", "known_bad": "Int64"})


def in_top(df: pd.DataFrame, share: float) -> pd.Series:
    """The riskiest *share* of all logged answers, read or not. It is always at least one answer."""
    place = df.risk.rank(method="first", ascending=False)
    return place <= max(1, round(share * len(df)))


def queue(df: pd.DataFrame, share: float) -> pd.DataFrame:
    """What is left to read: the riskiest first, with a random check after every few.

    Without the random checks nobody would find out what the score misses.
    """
    top = in_top(df, share)
    risky = df[top].sort_values("risk", ascending=False, kind="stable")
    checks = df[~top & df.random_check]
    place = pd.concat([
        pd.Series(range(len(risky)), index=risky.index, dtype=float),
        pd.Series([(i + 1) * RISKY_PER_RANDOM - 0.5 for i in range(len(checks))], index=checks.index, dtype=float),
    ])
    # Read answers keep their place until here, so reading one does not push the next random check back.
    order = df.loc[place.sort_values(kind="stable").index]
    return order[order.bad.isna()]


def summary(df: pd.DataFrame, share: float) -> Dict[str, Optional[float]]:
    """Counts for the top of the page. The two random ones cover only random checks below the cut.

    They are a fair sample of what the score misses as long as *share* stays the same while people read.
    """
    top, read = in_top(df, share), df.bad.notna()
    below = df[~top & df.random_check & read]
    return {
        "logged": len(df),
        "left": len(queue(df, share)),
        "read": int(read.sum()),
        "bad": int(df.bad.fillna(0).sum()),
        "random_read": len(below),
        "random_bad": int(below.bad.sum()) if len(below) else 0,
    }


def by_day(df: pd.DataFrame, share: float) -> pd.DataFrame:
    """Answers logged per day, their average risk, and what the random checks below the cut found."""
    checked = df[~in_top(df, share) & df.random_check & df.bad.notna()]
    day = lambda part: part.logged_at.str[:10]
    return pd.DataFrame({
        "logged": df.groupby(day(df)).size(),
        "average_risk": df.groupby(day(df)).risk.mean(),
        "random_checks_read": checked.groupby(day(checked)).size(),
        "random_checks_bad": checked.groupby(day(checked)).bad.sum(),
    }).fillna({"random_checks_read": 0, "random_checks_bad": 0}).rename_axis("day").reset_index()
