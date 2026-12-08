"""Versioned executable data programs and their artifacts."""

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sqlite3
import time

from kernel.common import canonical_json, sha256, sha256_file


class DataProgramStore:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS data_programs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description TEXT,
                    job_id TEXT NOT NULL,
                    program_sha256 TEXT NOT NULL,
                    files TEXT NOT NULL,
                    root TEXT,
                    author TEXT,
                    parent_id INTEGER,
                    version_label TEXT,
                    status TEXT,
                    created REAL NOT NULL,
                    hash TEXT NOT NULL
                );
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(data_programs)")}
            for name, declaration in (("root", "TEXT"), ("parent_id", "INTEGER"),
                                      ("version_label", "TEXT"), ("status", "TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE data_programs ADD COLUMN {name} {declaration}")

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

    def register(self, *, job_dir, name, description=None, author="Astra-D",
                 parent_id=None, version_label=None):
        job_dir = Path(job_dir).resolve()
        binding = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        out = job_dir / "out"
        files = []
        for path in sorted(out.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            if path.stat().st_size > 512 * 1024 * 1024:
                raise ValueError(f"artifact too large: {path.name}")
            files.append({"name": str(path.relative_to(out)),
                          "bytes": path.stat().st_size,
                          "sha256": sha256_file(path)})
        if not files:
            raise ValueError("data program produced no output files")
        # Use the host's immutable source archive, not researcher-writable /work.
        source = job_dir.parent.parent / "programs" / (binding["program_sha256"] + ".py")
        if source.is_file():
            if sha256_file(source) != binding["program_sha256"]:
                raise ValueError("Archived source digest differs from job binding")
            reserved = out / "_source.py"
            if reserved.exists():
                if reserved.is_symlink() or sha256_file(reserved) != binding["program_sha256"]:
                    raise ValueError("Reserved source artifact conflicts with job source")
            else:
                shutil.copyfile(source, reserved)
                reserved.chmod(0o444)
            files = [item for item in files if item["name"] != "_source.py"]
            files.append({"name": "_source.py", "bytes": reserved.stat().st_size,
                          "sha256": binding["program_sha256"]})
        if parent_id is not None:
            if self.get(parent_id) is None:
                raise ValueError("Unknown parent data program")
            parent_id = int(parent_id)
        validation = self._validation(out, files)
        payload = canonical_json({"job_id": binding.get("job_id", job_dir.name),
                                  "program_sha256": binding.get("program_sha256"),
                                  "files": files}).decode("utf-8")
        digest = sha256(payload.encode("utf-8"))
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute(
                "INSERT INTO data_programs(name,description,job_id,program_sha256,"
                "files,root,author,parent_id,version_label,status,created,hash) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (str(name), description, job_dir.name,
                 binding.get("program_sha256", ""), payload, str(out), str(author),
                 parent_id, version_label, validation["status"], time.time(), digest),
            )
            program_id = int(cursor.lastrowid)
            db.execute("COMMIT")
        return self.get(program_id)

    @staticmethod
    def _validation(root, files):
        names = {item["name"] for item in files}
        for name in ("validation_v1.json", "validation.json"):
            if name not in names:
                continue
            try:
                value = json.loads((Path(root) / name).read_text(encoding="utf-8"))
            except Exception:
                continue
            status = value.get("status") or value.get("validation_status")
            if value.get("requires_review") or value.get("passed") is False:
                status = status or "requires_review"
            return {"status": status or "unverified", "file": name,
                    "summary": value}
        return {"status": "unverified", "file": None, "summary": None}

    def get(self, program_id):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM data_programs WHERE id=?",
                             (int(program_id),)).fetchone()
        return self._row(row) if row else None

    def _row(self, row):
        record = {"id": row["id"], "name": row["name"],
                  "description": row["description"], "job_id": row["job_id"],
                  "program_sha256": row["program_sha256"],
                  "files": json.loads(row["files"])["files"],
                  "root": row["root"], "author": row["author"],
                  "parent_id": row["parent_id"] if "parent_id" in row.keys() else None,
                  "version": row["version_label"] if "version_label" in row.keys() else None,
                  "status": row["status"] if "status" in row.keys() else None,
                  "created": row["created"], "hash": row["hash"]}
        record["validation"] = self._validation(record["root"], record["files"]) \
            if record.get("root") else {"status": "unknown", "file": None, "summary": None}
        if record["status"] is None:
            record["status"] = record["validation"]["status"]
        record["source_file"] = ("_source.py" if any(
            item["name"] == "_source.py" for item in record["files"]) else None)
        record["source_available"] = record["source_file"] is not None
        return record

    def list(self, limit=50):
        with self._db() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM data_programs ORDER BY id DESC LIMIT ?",
                              (min(int(limit), 200),)).fetchall()
        return [self._row(row) for row in rows]

    def artifact_path(self, program_id, file_name, sandbox_root=None):
        program = self.get(program_id)
        if program is None:
            raise ValueError("Unknown data program")
        if not any(item["name"] == file_name for item in program["files"]):
            raise ValueError("Unknown artifact file")
        if program.get("root"):
            root = Path(program["root"]).resolve()
        elif sandbox_root is not None:
            root = (Path(sandbox_root).resolve() / "jobs" / program["job_id"] / "out").resolve()
        else:
            raise ValueError("Artifact root is unavailable")
        path = (root / file_name).resolve()
        if path.parent != root and root not in path.parents:
            raise ValueError("Artifact escapes the job output directory")
        if not path.is_file():
            raise ValueError("Artifact file is missing")
        expected = next(item["sha256"] for item in program["files"] if item["name"] == file_name)
        if sha256_file(path) != expected:
            raise ValueError("Registered artifact hash changed")
        return path
