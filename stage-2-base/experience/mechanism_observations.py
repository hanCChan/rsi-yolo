"""Astra-selected mechanism observations attached to model versions."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time

from kernel.common import canonical_json


class ObservationStore:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT NOT NULL,
                    author TEXT NOT NULL,
                    label TEXT NOT NULL,
                    observation TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS observations_version
                    ON observations(version, created);
            """)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(str(self.path), timeout=15, isolation_level=None)
        try:
            db.execute("PRAGMA busy_timeout=15000")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            yield db
        finally:
            db.close()

    def record(self, *, version, author, label, observation, evidence=None):
        if not isinstance(version, str) or not version:
            raise ValueError("version is required")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label is required")
        if not isinstance(observation, (dict, list)):
            raise ValueError("observation must be a JSON object or list")
        evidence = list(evidence or [])
        with self._db() as db:
            cursor = db.execute(
                "INSERT INTO observations(version,author,label,observation,evidence,created) "
                "VALUES(?,?,?,?,?,?)",
                (version, str(author), label.strip(),
                 canonical_json(observation).decode("utf-8"),
                 canonical_json(evidence).decode("utf-8"), time.time()))
            row_id = int(cursor.lastrowid)
        return self.get(row_id)

    @staticmethod
    def _row(row):
        return {"id": row["id"], "version": row["version"], "author": row["author"],
                "label": row["label"],
                "observation": json.loads(row["observation"]),
                "evidence": json.loads(row["evidence"]), "created": row["created"]}

    def get(self, observation_id):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM observations WHERE id=?",
                             (int(observation_id),)).fetchone()
        return self._row(row) if row else None

    def list(self, version=None, author=None, limit=200):
        clauses, values = [], []
        if version is not None:
            clauses.append("version=?")
            values.append(version)
        if author is not None:
            clauses.append("author=?")
            values.append(author)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._db() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                f"SELECT * FROM observations{where} ORDER BY id DESC LIMIT ?",
                (*values, min(int(limit), 1000))).fetchall()
        return [self._row(row) for row in rows]

    def summary(self, version=None, limit=20):
        return [{key: item[key] for key in ("id", "version", "author", "label", "created")}
                for item in self.list(version=version, limit=limit)]
