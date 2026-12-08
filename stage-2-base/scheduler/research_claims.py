"""Shared research claims: who is studying what, with evidence and status."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time

from kernel.common import canonical_json


class ResearchClaims:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS claims (
                    topic TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    status TEXT NOT NULL,
                    parent TEXT,
                    summary TEXT,
                    evidence TEXT,
                    created REAL NOT NULL,
                    updated REAL NOT NULL
                );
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

    def open(self, topic, owner, *, parent=None, summary=None):
        topic = str(topic).strip()
        if not topic:
            raise ValueError("topic is required")
        now = time.time()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM claims WHERE topic=?", (topic,)).fetchone()
            if row is None:
                db.execute("INSERT INTO claims(topic,owner,status,parent,summary,evidence,"
                           "created,updated) VALUES(?,?,?,?,?,?,?,?)",
                           (topic, owner, "open", parent, summary, "[]", now, now))
            db.execute("COMMIT")
        return self.get(topic)

    def update(self, topic, owner, *, status=None, summary=None, evidence=None):
        claim = self.get(topic)
        if claim is None:
            raise ValueError("Unknown claim")
        if claim["owner"] != owner:
            raise ValueError("Only the claim owner can update it")
        if status is not None and status not in {"open", "testing", "supported",
                                                 "rejected", "closed"}:
            raise ValueError("Invalid claim status")
        with self._db() as db:
            db.execute(
                "UPDATE claims SET status=COALESCE(?,status), summary=COALESCE(?,summary), "
                "evidence=COALESCE(?,evidence), updated=? WHERE topic=?",
                (status, summary,
                 canonical_json(evidence).decode("utf-8") if evidence is not None else None,
                 time.time(), topic),
            )
        return self.get(topic)

    def get(self, topic):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM claims WHERE topic=?", (topic,)).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row):
        return {"topic": row["topic"], "owner": row["owner"], "status": row["status"],
                "parent": row["parent"], "summary": row["summary"],
                "evidence": json.loads(row["evidence"] or "[]"),
                "created": row["created"], "updated": row["updated"]}

    def list(self, status=None, limit=100):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            if status:
                rows = db.execute("SELECT * FROM claims WHERE status=? ORDER BY updated DESC "
                                  "LIMIT ?", (status, min(int(limit), 500))).fetchall()
            else:
                rows = db.execute("SELECT * FROM claims ORDER BY updated DESC LIMIT ?",
                                  (min(int(limit), 500),)).fetchall()
        return [self._row(row) for row in rows]

    def summary(self, limit=12):
        return [{"topic": item["topic"], "owner": item["owner"],
                 "status": item["status"], "summary": item["summary"]}
                for item in self.list(limit=limit)]

    def tools(self, owner):
        def list_claims(arguments, *, call_id=None):
            status = arguments.get("status")
            return {"claims": self.list(status=status,
                                        limit=min(int(arguments.get("limit", 50)), 200))}

        def claim_research(arguments, *, call_id=None):
            return self.open(arguments["topic"], owner,
                             parent=arguments.get("parent"),
                             summary=arguments.get("summary"))

        def update_claim(arguments, *, call_id=None):
            return self.update(arguments["topic"], owner,
                               status=arguments.get("status"),
                               summary=arguments.get("summary"),
                               evidence=arguments.get("evidence"))

        return {
            "list_claims": {
                "description": "List shared research claims, owners and evidence.",
                "schema": {"type": "object", "properties": {
                    "status": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                }, "additionalProperties": False},
                "handler": list_claims,
            },
            "claim_research": {
                "description": "Open a research claim before investigating it. Existing claims are not overwritten.",
                "schema": {"type": "object", "properties": {
                    "topic": {"type": "string"}, "parent": {"type": "string"},
                    "summary": {"type": "string"},
                }, "required": ["topic"], "additionalProperties": False},
                "handler": claim_research,
            },
            "update_claim": {
                "description": "Update your own research claim status, summary or evidence.",
                "schema": {"type": "object", "properties": {
                    "topic": {"type": "string"}, "status": {"type": "string"},
                    "summary": {"type": "string"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                }, "required": ["topic"], "additionalProperties": False},
                "handler": update_claim,
            },
        }
