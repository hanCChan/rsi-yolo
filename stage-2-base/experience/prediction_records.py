"""Immutable pre-experiment predictions bound to a candidate and evaluation set.

The host freezes a prediction before any candidate metric is observed. Actual
metrics are appended later; the original prediction text is never updated.
"""

import json
import math
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time

from kernel.common import canonical_json, sha256


def _canonical(value):
    return canonical_json(value).decode("utf-8")


class PredictionStore:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS predictions (
                    version TEXT PRIMARY KEY,
                    parent TEXT NOT NULL,
                    state_sha256 TEXT NOT NULL,
                    eval_manifest_sha256 TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    prediction_sha256 TEXT NOT NULL,
                    author TEXT,
                    created REAL NOT NULL,
                    actual TEXT,
                    actual_at REAL,
                    comparison TEXT,
                    actual_sha256 TEXT
                );
                CREATE TABLE IF NOT EXISTS prediction_audit (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT NOT NULL,
                    event TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS independent_predictions (
                    version TEXT NOT NULL,
                    author TEXT NOT NULL,
                    parent TEXT,
                    state_sha256 TEXT,
                    eval_manifest_sha256 TEXT,
                    prediction TEXT NOT NULL,
                    prediction_sha256 TEXT NOT NULL,
                    created REAL NOT NULL,
                    actual TEXT,
                    actual_at REAL,
                    comparison TEXT,
                    PRIMARY KEY (version, author)
                );
                CREATE TABLE IF NOT EXISTS independent_prediction_audit (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT NOT NULL,
                    author TEXT NOT NULL,
                    event TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created REAL NOT NULL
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

    def _row(self, version):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            return db.execute("SELECT * FROM predictions WHERE version=?", (version,)).fetchone()

    def freeze(self, *, version, parent, state_sha256, eval_manifest_sha256,
               prediction, author="astra"):
        if not isinstance(version, str) or not version:
            raise ValueError("version is required")
        if not isinstance(prediction, dict):
            raise ValueError("prediction must be a JSON object")
        parent = parent or "ROOT"
        eval_manifest_sha256 = eval_manifest_sha256 or "none"
        payload = _canonical(prediction)
        digest = sha256(payload.encode("utf-8"))
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT prediction_sha256 FROM predictions WHERE version=?",
                             (version,)).fetchone()
            if row is not None:
                if row[0] == digest:
                    return self.get(version)
                raise ValueError("A different prediction is already frozen for this version")
            db.execute(
                "INSERT INTO predictions(version,parent,state_sha256,eval_manifest_sha256,"
                "prediction,prediction_sha256,author,created) VALUES(?,?,?,?,?,?,?,?)",
                (version, parent, state_sha256, eval_manifest_sha256, payload, digest,
                 str(author), time.time()),
            )
            db.execute("INSERT INTO prediction_audit(version,event,payload,created) "
                       "VALUES(?,?,?,?)", (version, "freeze", payload, time.time()))
            db.execute("COMMIT")
        return self.get(version)

    def get(self, version):
        row = self._row(version)
        if row is None:
            return None
        return {
            "version": row["version"], "parent": row["parent"],
            "state_sha256": row["state_sha256"],
            "eval_manifest_sha256": row["eval_manifest_sha256"],
            "prediction": json.loads(row["prediction"]),
            "prediction_sha256": row["prediction_sha256"],
            "author": row["author"], "created": row["created"],
            "actual": json.loads(row["actual"]) if row["actual"] else None,
            "comparison": json.loads(row["comparison"]) if row["comparison"] else None,
            "actual_at": row["actual_at"], "actual_sha256": row["actual_sha256"],
        }

    def has(self, version):
        return self._row(version) is not None

    # ---------- independent pre-registrations ----------

    def _independent_row(self, version, author):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            return db.execute(
                "SELECT * FROM independent_predictions WHERE version=? AND author=?",
                (version, author)).fetchone()

    @staticmethod
    def _independent_payload(row, actual_at):
        return {
            "version": row["version"], "author": row["author"],
            "parent": row["parent"], "state_sha256": row["state_sha256"],
            "eval_manifest_sha256": row["eval_manifest_sha256"],
            "prediction": json.loads(row["prediction"]),
            "prediction_sha256": row["prediction_sha256"],
            "created": row["created"],
            "actual": json.loads(row["actual"]) if row["actual"] else None,
            "actual_at": row["actual_at"],
            "comparison": json.loads(row["comparison"]) if row["comparison"] else None,
            "before_actual": (row["actual"] is None if actual_at is None
                              else row["created"] < actual_at),
        }

    def freeze_independent(self, *, version, author, prediction, parent=None,
                           state_sha256=None, eval_manifest_sha256=None):
        """Record a prediction by an author independent of the candidate creator.

        Unlike `freeze`, the key is (version, author), so V can pre-register the
        same candidate without overwriting E's prediction. The row itself is
        immutable; `before_actual` is derived from the creator's actual timestamp.
        """
        if not isinstance(version, str) or not version:
            raise ValueError("version is required")
        if not isinstance(author, str) or not author.strip():
            raise ValueError("author is required")
        if not isinstance(prediction, dict):
            raise ValueError("prediction must be a JSON object")
        payload = _canonical(prediction)
        digest = sha256(payload.encode("utf-8"))
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT prediction_sha256 FROM independent_predictions "
                "WHERE version=? AND author=?", (version, author)).fetchone()
            if row is not None:
                if row[0] == digest:
                    db.execute("COMMIT")
                    return self._independent_payload(
                        self._independent_row(version, author),
                        self._actual_at(version))
                db.execute("ROLLBACK")
                raise ValueError("A different independent prediction is already frozen")
            db.execute(
                "INSERT INTO independent_predictions(version,author,parent,state_sha256,"
                "eval_manifest_sha256,prediction,prediction_sha256,created) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (version, author, parent, state_sha256, eval_manifest_sha256 or "none",
                 payload, digest, time.time()))
            db.execute(
                "INSERT INTO independent_prediction_audit(version,author,event,payload,created) "
                "VALUES(?,?,?,?,?)", (version, author, "freeze", payload, time.time()))
            db.execute("COMMIT")
        return self._independent_payload(self._independent_row(version, author),
                                         self._actual_at(version))

    def _actual_at(self, version):
        row = self._row(version)
        return row["actual_at"] if row is not None else None

    def get_independent(self, version, author=None):
        if author is not None:
            row = self._independent_row(version, author)
            return (self._independent_payload(row, self._actual_at(version))
                    if row is not None else None)
        return self.list_independent(version=version)

    def list_independent(self, version=None, limit=100):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            if version is None:
                rows = db.execute(
                    "SELECT * FROM independent_predictions ORDER BY created DESC LIMIT ?",
                    (min(int(limit), 1000),)).fetchall()
                actual_at = {row["version"]: self._actual_at(row["version"]) for row in rows}
            else:
                rows = db.execute(
                    "SELECT * FROM independent_predictions WHERE version=? ORDER BY created",
                    (version,)).fetchall()
                actual_at = {version: self._actual_at(version)}
        return [self._independent_payload(row, actual_at.get(row["version"]))
                for row in rows]

    def _declared_comparison(self, prediction, metrics, baseline, local_baseline):
        """Score against the baseline the prediction actually declared.

        The global/local views remain available, but a prediction that names
        W003 must not be scored against W000 merely because that is the
        evaluator's global baseline.
        """
        declared = prediction.get("baseline")
        if not isinstance(declared, str) or not declared:
            return None
        target = None
        if local_baseline and declared == local_baseline.get("version"):
            target = local_baseline
        elif declared == baseline.get("version"):
            target = baseline
        if target is None:
            return {"baseline": declared, "status": "unknown_baseline",
                    "fields": {}, "direction_hits": 0, "direction_known": 0}
        result = self._compare(metrics, target, prediction)
        result["baseline"] = declared
        result["status"] = "scored"
        return result

    def record_independent_actual(self, version, *, metrics, baseline,
                                  local_baseline=None):
        """Attach the observed metrics to every independent prediction for a version."""
        rows = self.list_independent(version=version)
        pending = [row for row in rows if row["actual"] is None]
        if not pending:
            return []
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            for row in pending:
                prediction = row["prediction"]
                actual = {"metrics": metrics, "baseline": baseline}
                comparison = self._compare(metrics, baseline, prediction)
                if local_baseline:
                    actual["local_baseline"] = local_baseline
                    comparison["local"] = {
                        "baseline": local_baseline,
                        "fields": self._compare(metrics, local_baseline,
                                                prediction, "local_")["fields"],
                    }
                if local_baseline and "version" not in local_baseline:
                    local_baseline = dict(local_baseline, version=row["parent"])
                declared = self._declared_comparison(prediction, metrics, baseline,
                                                     local_baseline)
                if declared is not None:
                    comparison["declared"] = declared
                payload = _canonical(actual)
                db.execute(
                    "UPDATE independent_predictions SET actual=?,actual_at=?,comparison=? "
                    "WHERE version=? AND author=? AND actual IS NULL",
                    (payload, time.time(), _canonical(comparison), version, row["author"]))
                db.execute(
                    "INSERT INTO independent_prediction_audit(version,author,event,payload,"
                    "created) VALUES(?,?,?,?,?)",
                    (version, row["author"], "actual", payload, time.time()))
            db.execute("COMMIT")
        return self.list_independent(version=version)

    def independent_before_actual(self, version, *, exclude_author=None):
        """Independent predictions frozen before the creator observed the result."""
        rows = [row for row in self.list_independent(version=version) if row["before_actual"]]
        if exclude_author is not None:
            rows = [row for row in rows if row["author"] != exclude_author]
        return rows

    @staticmethod
    def _direction(delta, tolerance=1e-12):
        if delta > tolerance:
            return "up"
        if delta < -tolerance:
            return "down"
        return "flat"

    @staticmethod
    def _direction_word(value):
        text = str(value).strip().lower()
        found = set()
        if any(token in text for token in ("down", "decrease", "lower", "下降", "降低", "减少")):
            found.add("down")
        if any(token in text for token in ("unchanged", "flat", "stable", "不变", "持平")):
            found.add("flat")
        if any(token in text for token in ("up", "increase", "higher", "上升", "增加", "略升", "提高")):
            found.add("up")
        return found.pop() if len(found) == 1 else None

    def _compare(self, metrics, baseline, prediction, prefix=""):
        comparison = {"fields": {}, "direction_hits": 0, "direction_known": 0}
        for key in ("precision", "recall", "f1", "map50", "map50_95"):
            if key not in metrics or key not in baseline or baseline.get(key) is None:
                continue
            actual_delta = float(metrics[key]) - float(baseline[key])
            expected = prediction.get(prefix + key)
            if expected is None and prefix:
                expected = prediction.get(key)
            if expected is None:
                nested = prediction.get("expected")
                if isinstance(nested, dict):
                    expected = nested.get(prefix + key)
                    if expected is None:
                        expected = nested.get(key)
            if isinstance(expected, str):
                direction = self._direction_word(expected)
                expected = {"direction": direction} if direction else None
            elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
                expected = {"delta": expected}
            if not isinstance(expected, dict):
                alternative = prediction.get(f"expected_{key}_direction")
                if alternative is None:
                    alternative = prediction.get(f"{key}_direction")
                direction = self._direction_word(alternative) if alternative else None
                expected = {"direction": direction} if direction else None
            if not isinstance(expected, dict):
                continue
            direction = self._direction_word(expected.get("direction"))
            predicted_delta = expected.get("delta")
            entry = {"actual_delta": actual_delta,
                     "actual_direction": self._direction(actual_delta)}
            if direction in {"up", "down", "flat"}:
                entry["predicted_direction"] = direction
                entry["direction_hit"] = direction == entry["actual_direction"]
                comparison["direction_known"] += 1
                comparison["direction_hits"] += int(entry["direction_hit"])
            if predicted_delta is not None:
                try:
                    number = float(predicted_delta)
                except (TypeError, ValueError):
                    number = None
                if number is not None and math.isfinite(number):
                    entry["predicted_delta"] = number
                    entry["magnitude_error"] = abs(actual_delta - number)
            comparison["fields"][key] = entry
        return comparison

    def record_actual(self, version, *, metrics, baseline, local_baseline=None):
        row = self._row(version)
        if row is None:
            raise ValueError("No frozen prediction for this version")
        if row["actual"]:
            return self.get(version)
        actual = {"metrics": metrics, "baseline": baseline}
        prediction = json.loads(row["prediction"])
        comparison = self._compare(metrics, baseline, prediction)
        if local_baseline:
            actual["local_baseline"] = local_baseline
            comparison["local"] = {
                "baseline": local_baseline,
                "fields": self._compare(metrics, local_baseline, prediction, "local_")["fields"],
            }
        if local_baseline and "version" not in local_baseline:
            local_baseline = dict(local_baseline, version=row["parent"])
        declared = self._declared_comparison(prediction, metrics, baseline,
                                             local_baseline)
        if declared is not None:
            comparison["declared"] = declared
        payload = _canonical(actual)
        digest = sha256(payload.encode("utf-8"))
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE predictions SET actual=?,actual_at=?,comparison=?,actual_sha256=? "
                       "WHERE version=? AND actual IS NULL",
                       (payload, time.time(), _canonical(comparison), digest, version))
            db.execute("INSERT INTO prediction_audit(version,event,payload,created) "
                       "VALUES(?,?,?,?)", (version, "actual", payload, time.time()))
            db.execute("COMMIT")
        return self.get(version)

    def recompare(self, version):
        row = self._row(version)
        if row is None or not row["actual"]:
            return None
        actual = json.loads(row["actual"])
        prediction = json.loads(row["prediction"])
        metrics, baseline = actual.get("metrics", {}), actual.get("baseline", {})
        comparison = self._compare(metrics, baseline, prediction)
        local = actual.get("local_baseline")
        if local:
            comparison["local"] = {
                "baseline": local,
                "fields": self._compare(metrics, local, prediction, "local_")["fields"],
            }
        if local and "version" not in local:
            local = dict(local, version=row["parent"])
        declared = self._declared_comparison(prediction, metrics, baseline, local)
        if declared is not None:
            comparison["declared"] = declared
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE predictions SET comparison=? WHERE version=?",
                       (_canonical(comparison), version))
            db.execute("COMMIT")
        return self.get(version)

    def list(self, limit=100):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM predictions ORDER BY created DESC LIMIT ?",
                              (min(int(limit), 1000),)).fetchall()
        return [{key: row[key] for key in
                 ("version", "parent", "prediction_sha256", "created", "actual_at")}
                for row in rows]
