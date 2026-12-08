"""Atomic host-side API reservations and replay state, independent of model weights."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import time

from .contracts import canonical
from .errors import APIError


class RequestStore:
    def __init__(self, path, *, max_attempts=100, max_reserved_units=100000000,
                 unit="cost_microusd"):
        for value in (max_attempts, max_reserved_units):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise APIError("invalid_budget", "API 预算必须是非负整数。")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(descriptor)
        os.chmod(self.path, 0o600)
        if unit not in {"cost_microusd", "output_tokens"}:
            raise APIError("invalid_budget", "API 预算单位无效。")
        self.unit = unit
        self.limits = (max_attempts, max_reserved_units)
        with self.transaction() as database:
            database.execute("CREATE TABLE IF NOT EXISTS budget (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
                             "max_attempts INTEGER, max_units INTEGER, attempts INTEGER, units INTEGER, unit TEXT)")
            database.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, digest TEXT NOT NULL, "
                             "status TEXT NOT NULL, updated REAL NOT NULL, response TEXT, error TEXT)")
            database.execute("CREATE TABLE IF NOT EXISTS attempts (n INTEGER PRIMARY KEY, request_id TEXT NOT NULL, "
                             "reserved_units INTEGER NOT NULL, created REAL NOT NULL)")
            budget = database.execute("SELECT max_attempts,max_units,unit FROM budget WHERE singleton=1").fetchone()
            if budget is None:
                database.execute("INSERT INTO budget VALUES(1,?,?,0,0,?)", (*self.limits, unit))
            elif tuple(budget) != (*self.limits, unit):
                raise APIError("budget_changed", "恢复时 API 预算必须与已有账本一致；新增额度须在原账本明确授权。")

    @classmethod
    def open_existing(cls, path):
        """Open the historical ledger at its recorded, operator-authorized caps."""
        path = Path(path).resolve()
        if not path.is_file():
            raise APIError("missing_ledger", "正式科研必须使用已有历史费用账本。")
        # Read and verify together: another explicit allocation may amend caps
        # between a read-only query and constructor validation.
        for attempt in range(3):
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as database:
                row = database.execute(
                    "SELECT max_attempts,max_units,unit FROM budget WHERE singleton=1").fetchone()
            if row is None:
                raise APIError("invalid_budget", "历史费用账本缺少预算记录。")
            try:
                return cls(path, max_attempts=row[0], max_reserved_units=row[1], unit=row[2])
            except APIError as error:
                if error.code != "budget_changed" or attempt == 2:
                    raise

    def authorize_round(self, round_id, *, calls, reserved_units, resources, reason):
        """Explicit, idempotent round allocation; never reset historical counters.

        The frozen absolute ceilings include the historical baseline. Reopening
        this round returns the original allocation, not another full allowance.
        """
        if (not isinstance(round_id, str) or not round_id
                or not round_id.replace("-", "").isalnum()
                or type(calls) is not int or calls < 1
                or type(reserved_units) is not int or reserved_units < 1
                or not isinstance(resources, dict)
                or any(type(value) is not int or value < 1 for value in resources.values())
                or not isinstance(reason, str) or not reason.strip()):
            raise APIError("invalid_budget", "新轮授权必须包含固定轮次、正数额度、资源及明确理由。")
        with self.transaction() as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS round_authorizations "
                "(round_id TEXT PRIMARY KEY, allocation TEXT NOT NULL)")
            saved = database.execute(
                "SELECT allocation FROM round_authorizations WHERE round_id=?", (round_id,)).fetchone()
            if saved:
                allocation = json.loads(saved[0])
                if (allocation["calls"] != calls or allocation["reserved_units"] != reserved_units
                        or allocation["resources"] != resources):
                    raise APIError("budget_changed", "同轮恢复必须保留原调用、费用及科研资源额度。")
            else:
                old_calls, old_units, attempts, used = database.execute(
                    "SELECT max_attempts,max_units,attempts,units FROM budget WHERE singleton=1"
                ).fetchone()
                if tuple((old_calls, old_units)) != self.limits:
                    raise APIError("budget_changed", "账本授权已改变，必须重新读取。")
                if database.execute("SELECT 1 FROM requests WHERE status='pending' LIMIT 1").fetchone():
                    raise APIError("request_uncertain", "账本存在待确认请求，不能自动分配新轮额度。")
                allocation = {
                    "round_id": round_id, "calls": calls, "reserved_units": reserved_units,
                    "baseline_attempts": attempts, "baseline_reserved_units": used,
                    "attempt_ceiling": attempts + calls, "reserved_ceiling": used + reserved_units,
                    "resources": resources, "reason": reason, "created": time.time(),
                }
                new_calls = max(old_calls, allocation["attempt_ceiling"])
                new_units = max(old_units, allocation["reserved_ceiling"])
                database.execute(
                    "CREATE TABLE IF NOT EXISTS budget_authorizations "
                    "(id INTEGER PRIMARY KEY, old_attempts INTEGER, old_units INTEGER, "
                    "new_attempts INTEGER, new_units INTEGER, reason TEXT, created REAL)")
                database.execute("INSERT INTO budget_authorizations VALUES(NULL,?,?,?,?,?,?)",
                                 (old_calls, old_units, new_calls, new_units,
                                  f"{round_id}: {reason}", time.time()))
                database.execute("UPDATE budget SET max_attempts=?,max_units=? WHERE singleton=1",
                                 (new_calls, new_units))
                database.execute("INSERT INTO round_authorizations VALUES(?,?)",
                                 (round_id, canonical(allocation).decode("utf-8")))
            limits = database.execute(
                "SELECT max_attempts,max_units FROM budget WHERE singleton=1").fetchone()
        self.limits = tuple(limits)
        return allocation

    def round_allocation(self, round_id):
        with self.transaction() as database:
            exists = database.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='round_authorizations'").fetchone()
            saved = (database.execute(
                "SELECT allocation FROM round_authorizations WHERE round_id=?", (round_id,)).fetchone()
                if exists else None)
        if not saved:
            raise APIError("missing_authorization", "新正式科研轮次需要明确授权，不能自动续轮。")
        return json.loads(saved[0])

    @contextmanager
    def transaction(self):
        database = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        try:
            database.execute("PRAGMA synchronous=FULL")
            database.execute("PRAGMA busy_timeout=10000")
            database.execute("BEGIN IMMEDIATE")
            yield database
            database.execute("COMMIT")
        except BaseException:
            if database.in_transaction:
                database.execute("ROLLBACK")
            raise
        finally:
            database.close()

    def claim(self, request_id, digest):
        """Claim a request or replay a completed result. An in-flight crash is uncertain."""
        with self.transaction() as database:
            row = database.execute(
                "SELECT digest,status,response,error FROM requests WHERE id=?", (request_id,),
            ).fetchone()
            if row is None:
                database.execute(
                    "INSERT INTO requests(id,digest,status,updated) VALUES(?,?,'pending',?)",
                    (request_id, digest, time.time()),
                )
                return None
            old_digest, status, response, error = row
            if old_digest != digest:
                raise APIError("request_conflict", "同一 request_id 不能对应不同请求或不同模型配置。")
            if status == "done":
                return json.loads(response)
            if status == "failed":
                value = json.loads(error)
                raise APIError.from_record(value)
            # Pending with no charged attempt means the model was never invoked
            # (for example, the budget rejected the precharge). Reusing the id
            # then cannot double-charge, so it is safe to continue.
            used = database.execute(
                "SELECT COUNT(*) FROM attempts WHERE request_id=?", (request_id,),
            ).fetchone()[0]
            if used == 0:
                return None
            # We cannot prove whether a previous worker reached the model service.
            # Never resend automatically after a restart or concurrent duplicate.
            raise APIError("request_uncertain", "请求已在执行或执行状态不确定；不会自动重复计费调用。",
                           delivery="unknown")

    @staticmethod
    def _units(units):
        if isinstance(units, bool) or not isinstance(units, int) or units < 1:
            raise APIError("invalid_budget", "单次预算预留值必须是正整数。")

    def peek(self, request_id, digest):
        """Read a completed result without charging or claiming a new attempt.

        Used before the shared circuit breaker so a crash-recovery replay still
        works while the upstream is paused.  A failed request raises its stored
        error and is not charged again.
        """
        with self.transaction() as database:
            row = database.execute(
                "SELECT digest,status,response,error FROM requests WHERE id=?", (request_id,),
            ).fetchone()
            if row is None:
                return None
            old_digest, status, response, error = row
            if old_digest != digest:
                raise APIError("request_conflict", "同一 request_id 不能对应不同请求或不同模型配置。")
            if status == "done":
                return json.loads(response)
            if status == "failed":
                value = json.loads(error)
                raise APIError.from_record(value)
            charged = database.execute(
                "SELECT COUNT(*) FROM attempts WHERE request_id=?", (request_id,),
            ).fetchone()[0]
            if charged:
                raise APIError("request_uncertain",
                               "请求已预留调用，结果未持久化；只可读取结果，不能重发。",
                               delivery="unknown")
            return None

    def begin(self, request_id, digest, units):
        """Atomically claim a request *and* precharge its first attempt.

        A separate claim() then reserve_attempt() would let two concurrent
        workers with the same id both reserve. One transaction removes that
        window: at most one caller can move an id from absent/pending-unused to
        charged. Returns ("replay", response) or ("run", attempt_number).
        """
        self._units(units)
        with self.transaction() as database:
            row = database.execute(
                "SELECT digest,status,response,error FROM requests WHERE id=?", (request_id,),
            ).fetchone()
            if row is None:
                database.execute(
                    "INSERT INTO requests(id,digest,status,updated) VALUES(?,?,'pending',?)",
                    (request_id, digest, time.time()),
                )
            else:
                old_digest, status, response, error = row
                if old_digest != digest:
                    raise APIError("request_conflict", "同一 request_id 不能对应不同请求或不同模型配置。")
                if status == "done":
                    return ("replay", json.loads(response))
                if status == "failed":
                    value = json.loads(error)
                    raise APIError.from_record(value)
                charged = database.execute(
                    "SELECT COUNT(*) FROM attempts WHERE request_id=?", (request_id,),
                ).fetchone()[0]
                if charged:
                    raise APIError("request_uncertain",
                                   "请求已在执行或执行状态不确定；不会自动重复计费调用。",
                                   delivery="unknown")
            attempts, used = database.execute(
                "SELECT attempts,units FROM budget WHERE singleton=1",
            ).fetchone()
            if attempts + 1 > self.limits[0] or used + units > self.limits[1]:
                raise APIError("budget_exceeded", "API 调用或预留预算已耗尽。")
            database.execute("UPDATE budget SET attempts=?,units=? WHERE singleton=1",
                             (attempts + 1, used + units))
            database.execute("INSERT INTO attempts VALUES(?,?,?,?)",
                             (attempts + 1, request_id, units, time.time()))
            return ("run", attempts + 1)

    def reserve_attempt(self, request_id, units):
        self._units(units)
        with self.transaction() as database:
            row = database.execute("SELECT status FROM requests WHERE id=?", (request_id,)).fetchone()
            if row is None or row[0] != "pending":
                raise APIError("request_conflict", "只能为已领取的 pending 请求预留调用预算。")
            attempts, used = database.execute(
                "SELECT attempts,units FROM budget WHERE singleton=1",
            ).fetchone()
            if attempts + 1 > self.limits[0] or used + units > self.limits[1]:
                raise APIError("budget_exceeded", "API 调用或预留预算已耗尽。")
            database.execute("UPDATE budget SET attempts=?,units=? WHERE singleton=1",
                             (attempts + 1, used + units))
            database.execute("INSERT INTO attempts VALUES(?,?,?,?)",
                             (attempts + 1, request_id, units, time.time()))
            return attempts + 1

    def finish(self, request_id, response=None, error=None):
        if (response is None) == (error is None):
            raise ValueError("exactly one result is required")
        with self.transaction() as database:
            row = database.execute("SELECT status FROM requests WHERE id=?", (request_id,)).fetchone()
            if row is None or row[0] != "pending":
                # A concurrent worker or a replay may already have finalized this
                # id. Never overwrite a terminal record; keep the first result.
                return False
            failure = error.public() if error is not None else None
            if error is not None and error.assistant_message is not None:
                # Keep the rejected proposal for deterministic crash recovery.
                failure["assistant_message"] = error.assistant_message
            database.execute(
                "UPDATE requests SET status=?,updated=?,response=?,error=? WHERE id=?",
                ("done" if error is None else "failed", time.time(),
                 canonical(response).decode("utf-8") if response is not None else None,
                 canonical(failure).decode("utf-8") if failure is not None else None,
                 request_id),
            )
            return True

    def snapshot(self):
        with self.transaction() as database:
            attempts, units = database.execute(
                "SELECT attempts,units FROM budget WHERE singleton=1",
            ).fetchone()
            return {"attempts": attempts, "reserved_units": units, "unit": self.unit,
                    "max_attempts": self.limits[0], "max_reserved_units": self.limits[1]}

    def authorize_budget(self, *, max_attempts, max_reserved_units, reason):
        """Explicit operator amendment; retain attempts, reservations and requests."""
        if (type(max_attempts) is not int or type(max_reserved_units) is not int
                or max_attempts < self.limits[0] or max_reserved_units < self.limits[1]
                or not isinstance(reason, str) or not reason.strip()):
            raise APIError("invalid_budget", "授权调整只能增加预算并记录理由。")
        with self.transaction() as database:
            old = database.execute(
                "SELECT max_attempts,max_units,attempts,units FROM budget WHERE singleton=1"
            ).fetchone()
            if tuple(old[:2]) != self.limits:
                raise APIError("budget_changed", "账本预算已改变，必须重新读取。")
            database.execute(
                "CREATE TABLE IF NOT EXISTS budget_authorizations "
                "(id INTEGER PRIMARY KEY, old_attempts INTEGER, old_units INTEGER, "
                "new_attempts INTEGER, new_units INTEGER, reason TEXT, created REAL)")
            database.execute("INSERT INTO budget_authorizations VALUES(NULL,?,?,?,?,?,?)",
                             (*old[:2], max_attempts, max_reserved_units, reason, time.time()))
            database.execute("UPDATE budget SET max_attempts=?,max_units=? WHERE singleton=1",
                             (max_attempts, max_reserved_units))
        self.limits = (max_attempts, max_reserved_units)
        return self.snapshot()

    def attempt_count(self, request_id):
        with self.transaction() as database:
            return database.execute("SELECT COUNT(*) FROM attempts WHERE request_id=?", (request_id,)).fetchone()[0]

    def record_accounting(self, request_id, accounting):
        """Reported cost/tokens are independent from worst-case reservations."""
        with self.transaction() as database:
            database.execute("CREATE TABLE IF NOT EXISTS accounting "
                             "(attempt INTEGER PRIMARY KEY, request_id TEXT, reported TEXT)")
            attempt = database.execute(
                "SELECT MAX(n) FROM attempts WHERE request_id=?", (request_id,)).fetchone()[0]
            if attempt is not None:
                database.execute("INSERT OR IGNORE INTO accounting VALUES(?,?,?)",
                                 (attempt, request_id, canonical(accounting).decode("utf-8")))
