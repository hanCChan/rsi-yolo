"""Append-only Mechanism Episode store.

An episode is the smallest learnable unit: model/data/knowledge/harness
versions, hypothesis, frozen prediction, intervention, real observation and
revision. Original facts are never overwritten; revisions are new rows.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time

from kernel.common import canonical_json, sha256


class EpisodeStore:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    generation INTEGER,
                    worker TEXT,
                    version TEXT,
                    parent TEXT,
                    prediction_version TEXT,
                    payload TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS revisions (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    revision_sha256 TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS episodes_version ON episodes(version);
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

    def commit(self, episode):
        if not isinstance(episode, dict):
            raise ValueError("episode must be a JSON object")
        payload = canonical_json(episode).decode("utf-8")
        digest = sha256(payload.encode("utf-8"))
        episode_id = episode.get("id") or "E-" + digest[:16]
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload_sha256 FROM episodes WHERE id=?",
                             (episode_id,)).fetchone()
            if row is not None:
                if row[0] != digest:
                    raise ValueError("Episode id already exists with different content")
                db.execute("COMMIT")
                return episode_id
            db.execute(
                "INSERT INTO episodes(id,generation,worker,version,parent,"
                "prediction_version,payload,payload_sha256,created) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (episode_id, episode.get("generation"), episode.get("worker"),
                 episode.get("version"), episode.get("parent"),
                 episode.get("prediction_version"), payload, digest, time.time()),
            )
            db.execute("COMMIT")
        return episode_id

    def revise(self, episode_id, revision):
        payload = canonical_json(revision).decode("utf-8")
        digest = sha256(payload.encode("utf-8"))
        with self._db() as db:
            if db.execute("SELECT 1 FROM episodes WHERE id=?", (episode_id,)).fetchone() is None:
                raise ValueError("Unknown episode")
            db.execute("INSERT INTO revisions(episode_id,revision,revision_sha256,created) "
                       "VALUES(?,?,?,?)", (episode_id, payload, digest, time.time()))
        return {"episode_id": episode_id, "revision_sha256": digest}

    def get(self, episode_id):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM episodes WHERE id=?", (episode_id,)).fetchone()
            if row is None:
                return None
            revisions = db.execute("SELECT revision,revision_sha256,created FROM revisions "
                                   "WHERE episode_id=? ORDER BY seq", (episode_id,)).fetchall()
        result = json.loads(row["payload"])
        result.update({"id": row["id"], "payload_sha256": row["payload_sha256"],
                       "created": row["created"],
                       "revisions": [json.loads(item["revision"]) for item in revisions]})
        return result

    def by_version(self, version, limit=20):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT id FROM episodes WHERE version=? "
                              "ORDER BY created DESC LIMIT ?",
                              (version, min(int(limit), 100))).fetchall()
        return [self.get(row["id"]) for row in rows]

    def list(self, limit=50):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT id FROM episodes ORDER BY created DESC LIMIT ?",
                              (min(int(limit), 200),)).fetchall()
        return [self.get(row["id"]) for row in rows]
