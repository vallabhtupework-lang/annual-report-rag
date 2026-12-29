"""Persist runs and extracted entities to SQLite so results can be queried with SQL (see sql/analysis.sql)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .schema import Entity

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    method      TEXT NOT NULL,
    model       TEXT
);
CREATE TABLE IF NOT EXISTS entities (
    run_id        INTEGER NOT NULL REFERENCES runs(run_id),
    company       TEXT NOT NULL,
    source_file   TEXT NOT NULL,
    entity_name   TEXT NOT NULL,
    relation      TEXT NOT NULL,
    country       TEXT,
    ownership_pct REAL,
    page          INTEGER,
    verified      INTEGER NOT NULL,
    parent        TEXT,
    evidence      TEXT,
    review_notes  TEXT
);
CREATE TABLE IF NOT EXISTS scores (
    run_id            INTEGER NOT NULL REFERENCES runs(run_id),
    company           TEXT NOT NULL,
    tp INTEGER, fp INTEGER, fn INTEGER,
    precision REAL, recall REAL, f1 REAL, relation_accuracy REAL
);
"""


class Store:
    def __init__(self, path: str | Path = "outputs/results.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)
        # A results.db from an earlier version lacks the newer columns.
        existing = {row[1] for row in self.conn.execute("PRAGMA table_info(entities)")}
        for column in ("parent", "evidence", "review_notes"):
            if column not in existing:
                self.conn.execute(f"ALTER TABLE entities ADD COLUMN {column} TEXT")
        self.conn.commit()

    def start_run(self, method: str, model: str | None) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (started_at, method, model) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), method, model),
        )
        self.conn.commit()
        return cur.lastrowid

    def add_entities(self, run_id: int, company: str, source_file: str, entities: list[Entity]) -> None:
        self.conn.executemany(
            "INSERT INTO entities (run_id, company, source_file, entity_name, relation, country, ownership_pct, "
            "page, verified, parent, evidence, review_notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(run_id, company, source_file, e.name, e.relation, e.country, e.ownership_pct, e.page, int(e.verified),
              e.parent, e.evidence, "; ".join(e.review_notes))
             for e in entities],
        )
        self.conn.commit()

    def add_scores(self, run_id: int, rows: list[dict]) -> None:
        self.conn.executemany(
            "INSERT INTO scores VALUES (:run_id, :company, :tp, :fp, :fn, :precision, :recall, :f1, :relation_accuracy)",
            [{**r, "run_id": run_id} for r in rows],
        )
        self.conn.commit()
