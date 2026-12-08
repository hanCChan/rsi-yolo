from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

from astra_api.errors import APIError
from astra_api.store import RequestStore


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "requests.sqlite3"
        self.store = RequestStore(self.path, max_attempts=3, max_reserved_units=30)

    def tearDown(self):
        self.directory.cleanup()

    def test_claim_reserve_and_replay(self):
        self.assertIsNone(self.store.claim("r1", "digest1"))
        self.assertEqual(self.store.reserve_attempt("r1", 10), 1)
        self.store.finish("r1", response={"mode": "mock"})
        self.assertEqual(self.store.claim("r1", "digest1"), {"mode": "mock"})
        self.assertEqual(self.store.snapshot()["attempts"], 1)
        self.assertEqual(self.store.attempt_count("r1"), 1)
        self.assertEqual(self.store.attempt_count("other"), 0)
        with self.assertRaises(APIError):
            self.store.claim("r1", "different")

    def test_restart_does_not_repeat_uncertain_call(self):
        self.store.claim("r1", "digest1")
        self.store.reserve_attempt("r1", 10)
        resumed = RequestStore(self.path, max_attempts=3, max_reserved_units=30)
        with self.assertRaises(APIError) as caught:
            resumed.claim("r1", "digest1")
        self.assertEqual(caught.exception.code, "request_uncertain")
        self.assertEqual(resumed.snapshot()["attempts"], 1)

    def test_failed_attempt_remains_charged(self):
        self.store.claim("r1", "digest1")
        self.store.reserve_attempt("r1", 10)
        self.store.finish("r1", error=APIError("upstream_timeout", "timeout"))
        with self.assertRaises(APIError) as caught:
            self.store.claim("r1", "digest1")
        self.assertEqual(caught.exception.code, "upstream_timeout")
        self.assertEqual(self.store.snapshot()["reserved_units"], 10)

    def test_limits_and_resume_settings(self):
        self.store.claim("r1", "digest1")
        with self.assertRaises(APIError):
            self.store.reserve_attempt("r1", 31)
        self.assertEqual(self.store.snapshot()["attempts"], 0)
        with self.assertRaises(APIError):
            RequestStore(self.path, max_attempts=4, max_reserved_units=30)

    def test_parallel_reservations_are_atomic(self):
        for index in range(8):
            self.store.claim("r" + str(index), "d" + str(index))

        def reserve(index):
            try:
                self.store.reserve_attempt("r" + str(index), 10)
                return True
            except APIError:
                return False

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(reserve, range(8)))
        self.assertEqual(sum(results), 3)
        self.assertEqual(self.store.snapshot()["attempts"], 3)

    def test_pending_without_charged_attempt_may_be_reused(self):
        self.store.claim("r1", "digest1")
        # No attempt was reserved, so no model call can have happened.
        self.assertIsNone(self.store.claim("r1", "digest1"))
        self.assertEqual(self.store.reserve_attempt("r1", 10), 1)

    def test_budget_rejection_leaves_request_reusable(self):
        store = RequestStore(Path(self.directory.name) / "tiny.db",
                             max_attempts=1, max_reserved_units=10)
        store.claim("r1", "digest1")
        store.reserve_attempt("r1", 10)
        store.finish("r1", response={"ok": True})
        store.claim("r2", "digest2")
        with self.assertRaises(APIError):
            store.reserve_attempt("r2", 10)
        # Still pending with zero charged attempts: retrying after a budget
        # increase/ledger change must not be reported as "uncertain execution".
        self.assertIsNone(store.claim("r2", "digest2"))

    def test_finish_does_not_overwrite_a_terminal_record(self):
        self.store.claim("r1", "digest1")
        self.store.reserve_attempt("r1", 10)
        self.assertTrue(self.store.finish("r1", response={"ok": 1}))
        self.assertFalse(self.store.finish("r1", response={"ok": 2}))
        self.assertEqual(self.store.claim("r1", "digest1"), {"ok": 1})

    def test_concurrent_begin_charges_exactly_once(self):
        def attempt(_):
            try:
                return self.store.begin("same-id", "same-digest", 10)[0]
            except APIError as error:
                return error.code

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(attempt, range(8)))
        self.assertEqual(results.count("run"), 1)
        self.assertEqual(results.count("request_uncertain"), 7)
        self.assertEqual(self.store.snapshot()["attempts"], 1)
        self.assertEqual(self.store.attempt_count("same-id"), 1)

    def test_begin_replays_only_a_terminal_result(self):
        self.assertEqual(self.store.begin("r1", "digest1", 10)[0], "run")
        self.store.finish("r1", response={"ok": True})
        self.assertEqual(self.store.begin("r1", "digest1", 10), ("replay", {"ok": True}))
        self.assertEqual(self.store.snapshot()["attempts"], 1)

    def test_failure_replay_restores_delivery_details_and_proposal(self):
        self.store.begin("r1", "digest1", 10)
        proposal = {"role": "assistant", "content": None, "tool_calls": [{
            "id": "proposal_0", "type": "function",
            "function": {"name": "inspect", "arguments": "{}"}}]}
        error = APIError("schema_mismatch", "offline rejected response",
                         delivery="completed", details={"subtype": "success"},
                         assistant_message=proposal)
        self.store.finish("r1", error=error)
        for lookup in (lambda: self.store.claim("r1", "digest1"),
                       lambda: self.store.peek("r1", "digest1"),
                       lambda: self.store.begin("r1", "digest1", 10)):
            with self.assertRaises(APIError) as caught:
                lookup()
            self.assertEqual(caught.exception.public(), error.public())
            self.assertEqual(caught.exception.assistant_message, proposal)
            self.assertFalse(caught.exception.retryable)
        self.assertEqual(self.store.attempt_count("r1"), 1)

    def test_historical_timeout_error_is_not_rewritten_or_inferred_safe(self):
        self.store.begin("traffic-sol-14-d0046", "recorded", 10)
        self.store.finish("traffic-sol-14-d0046", error=APIError("upstream_timeout", "公司 CLI 调用超时。"))
        with self.store.transaction() as db:
            before = db.execute("SELECT * FROM requests").fetchall()
        with self.assertRaises(APIError) as caught:
            self.store.peek("traffic-sol-14-d0046", "recorded")
        self.assertIsNone(caught.exception.delivery)
        with self.store.transaction() as db:
            self.assertEqual(db.execute("SELECT * FROM requests").fetchall(), before)

    def test_missing_historical_ledger_is_not_created(self):
        missing = Path(self.directory.name) / "empty.sqlite3"
        with self.assertRaises(APIError) as caught:
            RequestStore.open_existing(missing)
        self.assertEqual(caught.exception.code, "missing_ledger")
        self.assertFalse(missing.exists())

    def test_parallel_round_authorization_is_idempotent(self):
        def allocate(_):
            store = RequestStore.open_existing(self.path)
            return store.authorize_round("round-15", calls=4, reserved_units=40,
                                         resources={"decisions": 4}, reason="explicit test")
        with ThreadPoolExecutor(max_workers=8) as pool:
            allocations = list(pool.map(allocate, range(8)))
        self.assertTrue(all(value == allocations[0] for value in allocations))
        reopened = RequestStore.open_existing(self.path)
        self.assertEqual(reopened.limits, (4, 40))
        with reopened.transaction() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM budget_authorizations").fetchone()[0], 1)
        for index in range(4):
            request = f"round-15-d{index}"
            reopened.begin(request, request, 10)
            reopened.finish(request, response={"ok": True})
        with self.assertRaises(APIError) as caught:
            reopened.begin("extra", "extra", 10)
        self.assertEqual(caught.exception.code, "budget_exceeded")
        self.assertEqual(reopened.authorize_round(
            "round-15", calls=4, reserved_units=40,
            resources={"decisions": 4}, reason="resume"), allocations[0])
        self.assertEqual(reopened.snapshot()["attempts"], 4)
        self.assertEqual(reopened.limits, (4, 40))

    def test_new_round_cannot_automatically_bypass_a_pending_request(self):
        self.store.begin("still-running", "digest", 10)
        with self.assertRaises(APIError) as caught:
            self.store.authorize_round("round-15", calls=4, reserved_units=40,
                                       resources={"decisions": 4}, reason="explicit test")
        self.assertEqual(caught.exception.code, "request_uncertain")
        self.assertEqual(self.store.snapshot()["attempts"], 1)
        self.assertEqual(self.store.limits, (3, 30))


if __name__ == "__main__":
    unittest.main()
