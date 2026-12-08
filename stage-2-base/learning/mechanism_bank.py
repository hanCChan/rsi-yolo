"""Versioned MechanismBank: mathematical relations, observations and revisions."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time

from kernel.common import canonical_json, sha256


KINDS = {"mathematical", "experimental", "hypothesis", "tool_experience", "cross_model"}
STATUSES = {"active", "superseded", "rejected"}


class MechanismBank:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    conditions TEXT,
                    evidence TEXT NOT NULL,
                    procedure TEXT,
                    predicts TEXT,
                    counterexamples TEXT,
                    confidence REAL,
                    status TEXT NOT NULL,
                    supersedes INTEGER,
                    author TEXT,
                    created REAL NOT NULL,
                    hash TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_audit (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    knowledge_id INTEGER NOT NULL,
                    event TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS knowledge_status ON knowledge(status, kind);
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(knowledge)")}
            if "procedure" not in columns:
                db.execute("ALTER TABLE knowledge ADD COLUMN procedure TEXT")
            if "predicts" not in columns:
                db.execute("ALTER TABLE knowledge ADD COLUMN predicts TEXT")
            if "counterexamples" not in columns:
                db.execute("ALTER TABLE knowledge ADD COLUMN counterexamples TEXT")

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

    def _insert(self, db, *, kind, statement, conditions, evidence, confidence,
                status, supersedes, author, procedure=None, predicts=None,
                counterexamples=None):
        payload = canonical_json({
            "kind": kind, "statement": statement, "conditions": conditions,
            "evidence": evidence, "procedure": procedure, "predicts": predicts,
            "counterexamples": counterexamples,
            "confidence": confidence, "supersedes": supersedes,
        }).decode("utf-8")
        digest = sha256(payload.encode("utf-8"))
        cursor = db.execute(
            "INSERT INTO knowledge(kind,statement,conditions,evidence,procedure,predicts,"
            "counterexamples,confidence,status,supersedes,author,created,hash) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (kind, statement, canonical_json(conditions).decode("utf-8")
             if conditions is not None else None,
             canonical_json(evidence).decode("utf-8"),
             canonical_json(procedure).decode("utf-8") if procedure is not None else None,
             canonical_json(predicts).decode("utf-8") if predicts is not None else None,
             canonical_json(counterexamples).decode("utf-8")
             if counterexamples is not None else None,
             confidence, status, supersedes, author, time.time(), digest),
        )
        knowledge_id = int(cursor.lastrowid)
        db.execute("INSERT INTO knowledge_audit(knowledge_id,event,payload,created) "
                   "VALUES(?,?,?,?)", (knowledge_id, "create", payload, time.time()))
        return knowledge_id

    def submit(self, *, kind, statement, evidence, conditions=None, confidence=None,
               author="astra", procedure=None, predicts=None, counterexamples=None):
        kind = str(kind)
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {sorted(KINDS)}")
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError("statement is required")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError("evidence must be a nonempty list of references")
        if procedure is not None and not isinstance(procedure, dict):
            raise ValueError("procedure must be a JSON object")
        predicts, counterexamples = _validate_predictive(predicts, counterexamples)
        if confidence is not None:
            confidence = float(confidence)
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence must be in [0,1]")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            knowledge_id = self._insert(
                db, kind=kind, statement=statement.strip(), conditions=conditions,
                evidence=evidence, confidence=confidence, status="active",
                supersedes=None, author=str(author), procedure=procedure,
                predicts=predicts, counterexamples=counterexamples,
            )
            db.execute("COMMIT")
        return self.get(knowledge_id)

    def revise(self, knowledge_id, *, statement, evidence, conditions=None,
               confidence=None, kind=None, author="astra", procedure=None,
               predicts=None, counterexamples=None):
        old = self.get(knowledge_id)
        if old is None:
            raise ValueError("Unknown knowledge id")
        if old["status"] == "superseded":
            raise ValueError("Knowledge is already superseded")
        kind = kind or old["kind"]
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {sorted(KINDS)}")
        if procedure is not None and not isinstance(procedure, dict):
            raise ValueError("procedure must be a JSON object")
        if predicts is None:
            predicts = old.get("predicts")
        if counterexamples is None:
            counterexamples = old.get("counterexamples")
        predicts, counterexamples = _validate_predictive(predicts, counterexamples)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            new_id = self._insert(
                db, kind=kind, statement=statement, conditions=conditions,
                evidence=evidence, confidence=confidence, status="active",
                supersedes=knowledge_id, author=str(author), procedure=procedure,
                predicts=predicts, counterexamples=counterexamples,
            )
            db.execute("UPDATE knowledge SET status='superseded' WHERE id=?", (knowledge_id,))
            db.execute("COMMIT")
        return self.get(new_id)

    def get(self, knowledge_id):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM knowledge WHERE id=?", (knowledge_id,)).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row):
        return {
            "id": row["id"], "kind": row["kind"], "statement": row["statement"],
            "conditions": json.loads(row["conditions"]) if row["conditions"] else None,
            "evidence": json.loads(row["evidence"]), "confidence": row["confidence"],
            "procedure": (json.loads(row["procedure"]) if row["procedure"] else None),
            "predicts": (json.loads(row["predicts"]) if row["predicts"] else None),
            "counterexamples": (json.loads(row["counterexamples"])
                                if row["counterexamples"] else None),
            "status": row["status"], "supersedes": row["supersedes"],
            "author": row["author"], "created": row["created"], "hash": row["hash"],
        }

    def search(self, query, limit=20, module=None):
        pattern = f"%{str(query)[:200]}%"
        with self._db() as db:
            db.row_factory = sqlite3.Row
            if module:
                module_pattern = f"%{str(module)[:200]}%"
                rows = db.execute(
                    "SELECT * FROM knowledge WHERE status='active' AND "
                    "(statement LIKE ? OR conditions LIKE ? OR evidence LIKE ? OR procedure LIKE ?) "
                    "AND conditions LIKE ? "
                    "ORDER BY confidence DESC, id DESC LIMIT ?",
                    (pattern, pattern, pattern, pattern, module_pattern, min(int(limit), 100)),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM knowledge WHERE status='active' AND "
                    "(statement LIKE ? OR conditions LIKE ? OR evidence LIKE ? OR procedure LIKE ?) "
                    "ORDER BY confidence DESC, id DESC LIMIT ?",
                    (pattern, pattern, pattern, pattern, min(int(limit), 100)),
                ).fetchall()
        return [self._row(row) for row in rows]

    def top(self, limit=10, kind=None):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            if kind:
                rows = db.execute("SELECT * FROM knowledge WHERE status='active' AND kind=? "
                                  "ORDER BY confidence DESC, id DESC LIMIT ?",
                                  (kind, min(int(limit), 100))).fetchall()
            else:
                rows = db.execute("SELECT * FROM knowledge WHERE status='active' "
                                  "ORDER BY confidence DESC, id DESC LIMIT ?",
                                  (min(int(limit), 100),)).fetchall()
        return [self._row(row) for row in rows]

    def summary(self, limit=8):
        entries = self.top(limit)
        result = []
        for item in entries:
            value = {"id": item["id"], "kind": item["kind"],
                     "statement": item["statement"],
                     "confidence": item["confidence"], "conditions": item["conditions"],
                     "procedure": item["procedure"]}
            if item["predicts"] is not None:
                value["predicts"] = item["predicts"]
            if item["counterexamples"] is not None:
                value["counterexamples"] = item["counterexamples"]
            result.append(value)
        return result

    def max_id(self):
        with self._db() as db:
            row = db.execute("SELECT COALESCE(MAX(id),0) FROM knowledge").fetchone()
        return int(row[0])


PREDICT_DIRECTIONS = {"up", "down", "flat", "mixed", "unchanged", "fails",
                      "succeeds", "not_comparable", "invalid", "unknown"}


def _validate_predictive(predicts, counterexamples):
    """Reject log-only claims dressed as predictive knowledge."""
    if predicts is None:
        if counterexamples is not None:
            raise ValueError("counterexamples require at least one prediction")
        return None, None
    if not isinstance(predicts, list) or not predicts:
        raise ValueError("predicts must be a nonempty list")
    if len(predicts) > 32:
        raise ValueError("predicts has too many claims")
    normalized = []
    for claim in predicts:
        if not isinstance(claim, dict):
            raise ValueError("each prediction must be a JSON object")
        if set(claim) - {"quantity", "direction", "note", "tolerance"}:
            raise ValueError("prediction has unsupported fields")
        quantity = claim.get("quantity")
        direction = claim.get("direction")
        if not isinstance(quantity, str) or not quantity.strip():
            raise ValueError("prediction quantity is required")
        if direction not in PREDICT_DIRECTIONS:
            raise ValueError(f"prediction direction must be one of {sorted(PREDICT_DIRECTIONS)}")
        note = claim.get("note")
        if note is not None and (not isinstance(note, str) or len(note) > 1000):
            raise ValueError("prediction note must be a string <=1000 chars")
        tolerance = claim.get("tolerance")
        if tolerance is not None and (isinstance(tolerance, bool)
                                      or not isinstance(tolerance, (int, float))
                                      or tolerance < 0):
            raise ValueError("prediction tolerance must be a nonnegative number")
        normalized.append(dict(claim))
    if counterexamples is None:
        counterexamples = []
    if (not isinstance(counterexamples, list) or len(counterexamples) > 32
            or any(not isinstance(item, str) or not item.strip() or len(item) > 1000
                   for item in counterexamples)):
        raise ValueError("counterexamples must be a list of nonempty strings <=1000 chars")
    return normalized, counterexamples
