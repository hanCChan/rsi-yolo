"""Host-side persistence primitives; all storage directories must be host-owned."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile


class IntegrityError(ValueError):
    """Persistent data is incomplete, malformed, or inconsistent."""


def _json_types(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _json_types(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _json_types(item)
        return
    raise ValueError("Only finite JSON values and string object keys are allowed")


def canonical_json(value):
    """Return deterministic UTF-8 bytes, rejecting NaN and key coercion."""
    _json_types(value)
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def decode_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise IntegrityError("Duplicate JSON object key")
            result[key] = value
        return result

    def constant(value):
        raise IntegrityError("Non-finite JSON constant: " + value)

    try:
        value = json.loads(
            data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant,
        )
        _json_types(value)
        return value
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise IntegrityError("Invalid JSON") from exc


def read_json(path, *, max_bytes=4 * 1024 * 1024):
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    with Path(path).open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise IntegrityError("JSON size limit exceeded")
    return decode_json(data)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_sha256(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def safe_id(value):
    """Validate a single filename component, never a path."""
    if type(value) is not str or re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value,
    ) is None:
        raise ValueError("Unsafe identifier")
    return value


def within(root, path):
    """Resolve existing symlinks and reject escapes from the supplied root.

    This is not a sandbox against concurrent hostile filesystem changes.
    The host must keep the storage tree inaccessible to researcher processes.
    """
    root = Path(root).resolve()
    path = Path(path)
    resolved = (path if path.is_absolute() else root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("Path escapes storage root") from exc
    return resolved


def fsync_directory(path):
    descriptor = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_bytes(path, data, *, create=False):
    """Fsync a sibling temporary file, then link (create) or replace (update).

    A failed create raises FileExistsError without overwriting the destination.
    No existence check is used to implement the create-if-absent operation.
    """
    if type(data) is not bytes:
        raise TypeError("data must be bytes")
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if create:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        fsync_directory(path.parent)


def create_if_absent(path, data):
    atomic_bytes(path, data, create=True)


def atomic_json(path, value, *, create=False):
    atomic_bytes(path, canonical_json(value) + b"\n", create=create)


@contextmanager
def flock(path, *, shared=False):
    """Inter-process/thread lock using an independently opened descriptor."""
    descriptor = os.open(
        str(path), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600,
    )
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise IntegrityError("Lock is not a regular file")
        fcntl.flock(descriptor, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


class Journal:
    """Canonical JSONL hash chain. Never repair/truncate an incomplete tail."""

    GENESIS = "0" * 64

    def __init__(self, path, *, max_entry_bytes=1024 * 1024):
        if type(max_entry_bytes) is not int or max_entry_bytes <= 0:
            raise ValueError("max_entry_bytes must be a positive integer")
        self.path = Path(path)
        self.lock_path = self.path.with_name("." + self.path.name + ".lock")
        self.max_entry_bytes = max_entry_bytes
        with flock(self.lock_path):
            try:
                create_if_absent(self.path, b"")
            except FileExistsError:
                pass
            self._verify()

    def _verify(self):
        entries = []
        previous = self.GENESIS
        if self.path.is_symlink() or not self.path.is_file():
            raise IntegrityError("Journal must be a regular, non-symlink file")
        with self.path.open("rb") as stream:
            while True:
                line = stream.readline(self.max_entry_bytes + 1)
                if not line:
                    break
                if len(line) > self.max_entry_bytes or not line.endswith(b"\n"):
                    raise IntegrityError("Oversized or incomplete journal tail")
                entry = decode_json(line)
                if type(entry) is not dict or set(entry) != {"seq", "prev", "event", "hash"}:
                    raise IntegrityError("Invalid journal entry schema")
                if (
                    type(entry["seq"]) is not int
                    or entry["seq"] != len(entries) + 1
                    or entry["prev"] != previous
                    or type(entry["event"]) is not dict
                    or not is_sha256(entry["hash"])
                ):
                    raise IntegrityError("Invalid journal sequence or predecessor")
                payload = {key: entry[key] for key in ("seq", "prev", "event")}
                if entry["hash"] != sha256(canonical_json(payload)):
                    raise IntegrityError("Journal hash mismatch")
                if line != canonical_json(entry) + b"\n":
                    raise IntegrityError("Non-canonical journal entry")
                entries.append(entry)
                previous = entry["hash"]
        return entries

    def verify(self):
        with flock(self.lock_path, shared=True):
            return self._verify()

    def append(self, event):
        if type(event) is not dict:
            raise ValueError("Journal event must be a JSON object")
        event = decode_json(canonical_json(event))
        with flock(self.lock_path):
            entries = self._verify()
            payload = {
                "seq": len(entries) + 1,
                "prev": entries[-1]["hash"] if entries else self.GENESIS,
                "event": event,
            }
            entry = dict(payload, hash=sha256(canonical_json(payload)))
            line = canonical_json(entry) + b"\n"
            if len(line) > self.max_entry_bytes:
                raise ValueError("Journal entry size limit exceeded")
            descriptor = os.open(
                str(self.path), os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC | os.O_NOFOLLOW,
            )
            try:
                remaining = memoryview(line)
                while remaining:
                    written = os.write(descriptor, remaining)
                    if written <= 0:
                        raise OSError("Short journal write")
                    remaining = remaining[written:]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            return entry
