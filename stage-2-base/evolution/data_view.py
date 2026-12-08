"""Versioned data views: what evidence representation the next generation sees."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time

from kernel.common import canonical_json, sha256


ERROR_TYPES = {"tp", "class_confusion_fp", "class_confusion_fn", "localization_fp",
               "localization_fn", "duplicate_fp", "background_fp", "missed_fn"}


class DataViewStore:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS data_views (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description TEXT,
                    spec TEXT NOT NULL,
                    author TEXT,
                    created REAL NOT NULL,
                    hash TEXT NOT NULL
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

    @staticmethod
    def validate(spec):
        if not isinstance(spec, dict):
            raise ValueError("data view spec must be an object")
        kinds = spec.get("error_types", [])
        if not isinstance(kinds, list) or any(kind not in ERROR_TYPES for kind in kinds):
            raise ValueError("error_types must be a list of known error types")
        classes = spec.get("classes", [])
        if not isinstance(classes, list) or any(
                isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 100
                for value in classes):
            raise ValueError("classes must be a list of class ids")
        groups = spec.get("group_by", ["error_type"])
        if not isinstance(groups, list) or any(
                value not in {"error_type", "class", "image"} for value in groups):
            raise ValueError("group_by must use error_type/class/image")
        modules = spec.get("modules", [])
        if not isinstance(modules, list) or len(modules) > 16 or any(
                not isinstance(value, str) or not value for value in modules):
            raise ValueError("modules must be a short list of module names")
        max_cases = spec.get("max_cases", 60)
        if isinstance(max_cases, bool) or not isinstance(max_cases, int) or not 1 <= max_cases <= 500:
            raise ValueError("max_cases must be 1..500")
        examples = spec.get("examples_per_group", 2)
        if isinstance(examples, bool) or not isinstance(examples, int) or not 0 <= examples <= 20:
            raise ValueError("examples_per_group must be 0..20")
        if "include_images" in spec and not isinstance(spec["include_images"], bool):
            raise ValueError("include_images must be bool")
        panels = spec.get("panels", [])
        if not isinstance(panels, list) or len(panels) > 8 or any(
                not isinstance(panel, dict) for panel in panels):
            raise ValueError("panels must be a list of up to 8 objects")
        return spec

    def submit(self, *, name, spec, description=None, author="astra"):
        self.validate(spec)
        payload = canonical_json(spec).decode("utf-8")
        digest = sha256(payload.encode("utf-8"))
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute(
                "INSERT INTO data_views(name,description,spec,author,created,hash) "
                "VALUES(?,?,?,?,?,?)",
                (str(name), description, payload, str(author), time.time(), digest),
            )
            view_id = int(cursor.lastrowid)
            db.execute("COMMIT")
        return self.get(view_id)

    def get(self, view_id):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM data_views WHERE id=?", (int(view_id),)).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row):
        return {"id": row["id"], "name": row["name"], "description": row["description"],
                "spec": json.loads(row["spec"]), "author": row["author"],
                "created": row["created"], "hash": row["hash"]}

    def list(self, limit=50):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM data_views ORDER BY id DESC LIMIT ?",
                              (min(int(limit), 200),)).fetchall()
        return [self._row(row) for row in rows]

    def summary(self, limit=10):
        return [{"id": item["id"], "name": item["name"], "spec": item["spec"]}
                for item in self.list(limit)]


def materialize(view, cases):
    """Build a compact, deterministic data-view summary from real case records."""
    spec = view["spec"]
    kinds = set(spec.get("error_types") or [])
    classes = set(spec.get("classes") or [])
    selected = [case for case in cases
                if (not kinds or case["error_type"] in kinds)
                and (not classes or case.get("gt_class") in classes
                     or case.get("pred_class") in classes)]
    groups = {}
    for case in selected:
        key = []
        for field in spec.get("group_by", ["error_type"]):
            if field == "error_type":
                key.append(case["error_type"])
            elif field == "class":
                key.append(str(case.get("gt_class") if case.get("gt_class") is not None
                               else case.get("pred_class")))
            else:
                key.append(case["image"])
        groups.setdefault("|".join(key), []).append(case)
    examples = []
    for key in sorted(groups):
        examples.append({"group": key, "count": len(groups[key]),
                         "cases": [case["case_id"] for case in groups[key][:2]]})
    cohorts = spec.get("researcher_cohorts") or spec.get("panels") or []
    compact = []
    for cohort in cohorts[:8]:
        if not isinstance(cohort, dict):
            continue
        compact.append({key: cohort.get(key) for key in
                        ("researcher", "parent", "track", "question",
                         "evidence_view", "selection", "rationale")
                        if cohort.get(key) is not None})
    policy = spec.get("source_policy") or {}
    validation = spec.get("validation_policy") or {}
    return {"view_id": view["id"], "name": view["name"],
            "description": view.get("description"),
            "total_cases": len(selected),
            "groups": examples[:max(1, spec.get("max_cases", 60))],
            "cohorts": compact,
            "policy": {key: policy.get(key) for key in
                       ("primary_split", "versions", "preserve_ground_truth",
                        "missing_evidence") if policy.get(key) is not None},
            "validation": {key: validation.get(key) for key in
                           ("candidate_gate", "future_final_validation")
                           if validation.get(key) is not None},
            "note": ("Data view selects and groups real cases; cohort descriptions "
                     "organize research and do not change GT.")}
