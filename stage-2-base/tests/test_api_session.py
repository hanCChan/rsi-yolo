from pathlib import Path
import time
import tempfile
import unittest

from agent.session import ResearchSession
from astra_api import APIError, AstraClient
from astra_api.config import load_settings
from astra_api.store import RequestStore


class ToolFake:
    mode = "mock"

    def invoke(self, request):
        return {"result": {"content": None, "tool_calls": [{"name": "inspect",
                    "arguments": {"version": "W000"}}]},
                "usage": {}, "metadata": {"mode": "mock", "upstream_verified": False}}


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.client = AstraClient(
            load_settings(mode="mock", environ={}),
            store=RequestStore(self.root / "requests.db", max_attempts=10, max_reserved_units=10000000),
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_mock_context_is_persisted_and_resumed(self):
        kwargs = {"session_id": "test-session", "max_decisions": 2}
        session = ResearchSession(self.root / "session.json", self.client,
                                  messages=[{"role": "user", "content": "No model was called."}], **kwargs)
        first = session.advance()
        self.assertEqual(first["model_mode"], "mock")
        resumed = ResearchSession(self.root / "session.json", self.client, **kwargs)
        self.assertEqual(resumed.snapshot()["messages"], session.snapshot()["messages"])
        resumed.advance()
        with self.assertRaises(APIError):
            resumed.advance()

    def test_session_definition_cannot_silently_change(self):
        path = self.root / "session.json"
        ResearchSession(path, self.client, session_id="one", messages=[{"role": "user", "content": "x"}])
        with self.assertRaises(APIError):
            ResearchSession(path, self.client, session_id="two")

    def test_tool_declarations_are_explicit(self):
        with self.assertRaises(APIError):
            ResearchSession(
                self.root / "session.json", self.client, session_id="one",
                messages=[{"role": "user", "content": "x"}],
                tools={"python": {"schema": {}, "description": "not a sandbox", "handler": "exec"}},
            )

    def test_host_observation_persists_and_is_not_reexecuted_on_resume(self):
        calls = []

        def handler(arguments, *, call_id):
            calls.append(call_id)
            return {"observed_version": arguments["version"], "synthetic": True}

        client = AstraClient(self.client.settings, backend=ToolFake(), store=self.client.store)
        tools = {"inspect": {"description": "Offline synthetic inspect, no real model.", "handler": handler,
                             "schema": {"type": "object", "properties": {"version": {"type": "string"}},
                                        "required": ["version"], "additionalProperties": False}}}
        path = self.root / "session.json"
        session = ResearchSession(path, client, session_id="one",
                                  messages=[{"role": "user", "content": "synthetic only"}], tools=tools)
        session.advance()
        resumed = ResearchSession(path, client, session_id="one", tools=tools)
        self.assertEqual(len(calls), 1)
        self.assertEqual(resumed.snapshot()["messages"][-1]["role"], "tool")
        self.assertEqual(resumed.snapshot()["tools"][calls[0]]["status"], "done")

    def test_provenance_failure_is_saved_and_never_replayed(self):
        calls = []

        def handler(arguments, *, call_id):
            calls.append(call_id)
            raise APIError("provenance_mismatch", "synthetic identity failure")

        client = AstraClient(self.client.settings, backend=ToolFake(), store=self.client.store)
        tools = {"inspect": {"description": "synthetic only", "handler": handler,
                            "schema": {"type": "object", "properties": {"version": {"type": "string"}},
                                       "required": ["version"], "additionalProperties": False}}}
        path = self.root / "fatal.json"
        session = ResearchSession(path, client, session_id="fatal",
                                  messages=[{"role": "user", "content": "synthetic"}], tools=tools)
        with self.assertRaises(APIError):
            session.advance()
        resumed = ResearchSession(path, client, session_id="fatal", tools=tools)
        with self.assertRaises(APIError):
            resumed.advance()
        self.assertEqual(len(calls), 1)
        self.assertEqual(client.store.snapshot()["attempts"], 1)
        self.assertEqual(resumed.snapshot()["fatal_error"]["code"], "provenance_mismatch")

    def test_resume_after_api_result_before_session_save_replays_one_call(self):
        import agent.session as module
        path = self.root / "session.json"
        session = ResearchSession(path, self.client, session_id="crash-test",
                                  messages=[{"role": "user", "content": "offline only"}])
        original = module.atomic

        def fail_on_result(destination, state):
            if state["pending"] and state["pending"]["response"] is not None:
                raise OSError("synthetic interruption")
            return original(destination, state)

        from unittest.mock import patch
        with patch.object(module, "atomic", side_effect=fail_on_result), self.assertRaises(OSError):
            session.advance()
        self.assertEqual(self.client.store.snapshot()["attempts"], 1)
        resumed = ResearchSession(path, self.client, session_id="crash-test")
        result = resumed.advance()
        self.assertEqual(result["model_mode"], "mock")
        self.assertEqual(result["decisions"], 1)
        self.assertEqual(self.client.store.snapshot()["attempts"], 1)

    def test_uncertain_tool_state_never_reexecutes_after_interruption(self):
        import agent.session as module
        calls = []

        def handler(arguments, *, call_id):
            calls.append(call_id)
            return {"synthetic": True}

        tools = {"inspect": {"handler": handler, "description": "offline-only",
                             "schema": {"type": "object", "properties": {"version": {"type": "string"}},
                                        "required": ["version"], "additionalProperties": False}}}
        client = AstraClient(self.client.settings, backend=ToolFake(), store=self.client.store)
        path = self.root / "tool-crash.json"
        session = ResearchSession(path, client, session_id="tool-crash",
                                  messages=[{"role": "user", "content": "offline only"}], tools=tools)
        original = module.atomic

        def fail_after_tool(destination, state):
            if any(record["status"] == "done" for record in state["tools"].values()):
                raise OSError("synthetic interruption after handler")
            return original(destination, state)

        from unittest.mock import patch
        with patch.object(module, "atomic", side_effect=fail_after_tool), self.assertRaises(OSError):
            session.advance()
        self.assertEqual(len(calls), 1)
        resumed = ResearchSession(path, client, session_id="tool-crash", tools=tools)
        with self.assertRaises(APIError) as caught:
            resumed.advance()
        self.assertEqual(caught.exception.code, "tool_uncertain")
        self.assertEqual(len(calls), 1)
        # Explicit adjudication is the only recovery; it must not re-run the handler.
        call_id = next(iter(resumed.snapshot()["tools"]))
        resumed.resolve_uncertain(call_id, observation={"adjudicated": True})
        self.assertEqual(len(calls), 1)
        self.assertEqual(resumed.snapshot()["tools"][call_id]["status"], "done")
        resumed.advance()  # The loop works again after adjudication.
        self.assertEqual(len(calls), 1)

    def test_unknown_tool_is_reported_and_does_not_brick_session(self):
        class UnknownToolFake:
            mode = "mock"

            def __init__(self):
                self.calls = 0

            def invoke(self, request):
                self.calls += 1
                return {"result": {"content": None, "tool_calls": [
                            {"name": "not_registered", "arguments": {}}]},
                        "usage": {}, "metadata": {"mode": "mock", "upstream_verified": False}}

        fake = UnknownToolFake()
        client = AstraClient(self.client.settings, backend=fake, store=self.client.store)
        path = self.root / "unknown.json"
        session = ResearchSession(path, client, session_id="unknown-tool",
                                  messages=[{"role": "user", "content": "offline only"}],
                                  tools={"inspect": {"handler": lambda a, call_id: {},
                                                     "description": "offline-only", "schema": {}}})
        result = session.advance()
        self.assertTrue(result["rejected"]["repair_required"])
        state = session.snapshot()
        self.assertIsNone(state["pending"])
        rejection = [m for m in state["messages"] if m["role"] == "tool"][-1]
        self.assertIn("not_registered", rejection["content"])
        # The loop continues with a fresh decision instead of failing forever.
        session.advance()
        self.assertEqual(fake.calls, 2)

    def test_invalid_tool_arguments_are_reported_not_raised(self):
        class BadArgumentsFake:
            mode = "mock"

            def invoke(self, request):
                return {"result": {"content": None, "tool_calls": [
                            {"name": "inspect", "arguments": {"version": 123}}]},
                        "usage": {}, "metadata": {"mode": "mock", "upstream_verified": False}}

        client = AstraClient(self.client.settings, backend=BadArgumentsFake(), store=self.client.store)
        session = ResearchSession(self.root / "bad-args.json", client, session_id="bad-args",
                                  messages=[{"role": "user", "content": "offline only"}],
                                  tools={"inspect": {"handler": lambda a, call_id: {},
                                                     "description": "offline-only",
                                                     "schema": {"type": "object", "properties": {
                                                         "version": {"type": "string"}},
                                                         "required": ["version"]}}})
        result = session.advance()
        self.assertEqual(result["rejected"]["code"], "schema_mismatch")
        self.assertIn("schema_mismatch", session.snapshot()["messages"][-1]["content"])

    def test_uncertain_model_result_keeps_id_and_blocks_new_paid_decision(self):
        from astra_api import APIError as Error

        class UncertainFake:
            mode = "mock"

            def __init__(self):
                self.calls = 0

            def invoke(self, request):
                self.calls += 1
                if self.calls == 1:
                    raise Error("request_uncertain", "prior worker may have reached model")
                return {"result": "second call ok", "usage": {},
                        "metadata": {"mode": "mock", "upstream_verified": False}}

        fake = UncertainFake()
        client = AstraClient(self.client.settings, backend=fake, store=self.client.store)
        session = ResearchSession(self.root / "uncertain.json", client, session_id="uncertain",
                                  messages=[{"role": "user", "content": "offline only"}])
        with self.assertRaises(Error) as caught:
            session.advance()
        self.assertEqual(caught.exception.code, "request_uncertain")
        state = session.snapshot()
        self.assertEqual(state["pending"]["request_id"], "uncertain-d0000")
        self.assertEqual(state["abandoned"], 0)
        for _ in range(2):
            with self.assertRaises(Error):
                session.advance()
        self.assertEqual(session.snapshot()["decisions"], 1)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(client.store.snapshot()["attempts"], 1)
        import time
        with self.assertRaises(Error) as caught:
            session.recover_model_error(deadline=time.time() + 1000)
        self.assertEqual(caught.exception.code, "recovery_unsafe")

    def test_response_delivery_exception_reads_persisted_result_once(self):
        class LostDelivery(AstraClient):
            def chat(self, *args, **kwargs):
                super().chat(*args, **kwargs)
                raise RuntimeError("synthetic client delivery exception")

        calls = []
        client = LostDelivery(self.client.settings, backend=ToolFake(), store=self.client.store)
        tools = {"inspect": {"description": "offline", "schema": {},
                             "handler": lambda a, call_id: calls.append(call_id) or {"ok": True}}}
        session = ResearchSession(self.root / "lost.json", client, session_id="lost",
                                  messages=[{"role": "user", "content": "offline"}], tools=tools)
        result = session.advance()
        self.assertEqual(result["decisions"], 1)
        self.assertEqual(calls, ["call_lost-d0000_0"])
        self.assertEqual(client.store.snapshot()["attempts"], 1)
        self.assertEqual(session.snapshot()["events"][-1]["kind"], "tool_observation")

    def test_api_timeout_after_persistence_recovers_without_another_request(self):
        class LostDelivery(AstraClient):
            def chat(self, *args, **kwargs):
                super().chat(*args, **kwargs)
                raise APIError("upstream_timeout", "synthetic local delivery timeout")

        client = LostDelivery(self.client.settings, store=self.client.store)
        session = ResearchSession(self.root / "delayed.json", client, session_id="delayed",
                                  messages=[{"role": "user", "content": "offline"}])
        self.assertEqual(session.advance()["decisions"], 1)
        self.assertEqual(client.store.snapshot()["attempts"], 1)
        self.assertIsNone(session.snapshot()["pending"])

    def test_damaged_delivery_wrapper_uses_saved_valid_response(self):
        class DamagedDelivery(AstraClient):
            def chat(self, *args, **kwargs):
                super().chat(*args, **kwargs)
                return {"choices": []}

        client = DamagedDelivery(self.client.settings, store=self.client.store)
        session = ResearchSession(self.root / "damaged.json", client, session_id="damaged",
                                  messages=[{"role": "user", "content": "offline"}])
        self.assertEqual(session.advance()["model_mode"], "mock")
        self.assertEqual(client.store.snapshot()["attempts"], 1)

    def test_delivery_exception_without_journal_result_never_retries(self):
        class UnknownClient:
            settings = self.client.settings
            calls = 0

            def chat(self, *a, **k):
                self.calls += 1
                raise RuntimeError("synthetic unknown upstream outcome")

        client = UnknownClient()
        session = ResearchSession(self.root / "unknown-delivery.json", client, session_id="unknown-delivery",
                                  messages=[{"role": "user", "content": "offline"}])
        for _ in range(3):
            with self.assertRaises(APIError):
                session.advance()
        self.assertEqual(client.calls, 1)
        self.assertEqual(session.snapshot()["decisions"], 1)
        self.assertEqual(session.snapshot()["pending"]["request_id"], "unknown-delivery-d0000")

    def test_partial_response_exception_does_not_append_or_execute_actions(self):
        class MalformedClient:
            settings = self.client.settings
            calls = 0

            def chat(self, *a, **k):
                self.calls += 1
                return {"choices": [], "rsi": {"mode": "mock"}}

        client = MalformedClient()
        session = ResearchSession(self.root / "partial.json", client, session_id="partial",
                                  messages=[{"role": "user", "content": "offline"}])
        with self.assertRaises(APIError) as caught:
            session.advance()
        self.assertEqual(caught.exception.code, "session_invalid_response")
        self.assertEqual(len(session.snapshot()["messages"]), 1)
        with self.assertRaises(APIError):
            session.advance()
        self.assertEqual(client.calls, 1)

    def _failed_session(self, *, code="invalid_json", delivery="completed", max_decisions=5, tools=None):
        class Failure:
            mode = "mock"
            calls = 0

            def invoke(self, request):
                self.calls += 1
                raise APIError(code, "recorded synthetic failure", delivery=delivery)

        backend = Failure()
        client = AstraClient(self.client.settings, backend=backend, store=self.client.store)
        session = ResearchSession(self.root / "recovery.json", client, session_id="recovery",
                                  messages=[{"role": "user", "content": "offline"}],
                                  max_decisions=max_decisions, tools=tools)
        with self.assertRaises(APIError):
            session.advance()
        return session, client, backend

    def test_bounded_safe_recovery_preserves_state_charges_only_new_id(self):
        session, client, backend = self._failed_session()
        original = session.snapshot()
        before = client.store.snapshot()
        deadline = time.time() + 1000
        admitted = session.recover_model_error(deadline=deadline)
        self.assertTrue(admitted["queued"])
        self.assertEqual(client.store.snapshot(), before)
        self.assertEqual(session.snapshot()["messages"][:-1], original["messages"])
        self.assertEqual(session.snapshot()["tools"], original["tools"])
        # Admission is durable and idempotent; restarting cannot buy extra recovery.
        session.recover_model_error(deadline=deadline)
        session.recover_model_error(deadline=deadline + 10000)
        self.assertEqual(session.snapshot()["recovery_deadline"], deadline)
        resumed = ResearchSession(session.path, client, session_id="recovery", max_decisions=5)
        with self.assertRaises(APIError):
            resumed.advance()
        self.assertEqual(backend.calls, 2)
        self.assertEqual(client.store.attempt_count("recovery-d0000"), 1)
        self.assertEqual(client.store.attempt_count("recovery-d0001"), 1)
        with self.assertRaises(APIError) as caught:
            resumed.recover_model_error(deadline=deadline)
        self.assertEqual(caught.exception.code, "recovery_exhausted")
        self.assertEqual(client.store.snapshot()["attempts"], 2)
        with self.assertRaises(APIError) as caught:
            resumed.advance()
        self.assertEqual(caught.exception.code, "recovery_required")
        self.assertEqual(backend.calls, 2)

    def test_recovery_budget_wallclock_and_circuit_are_not_bypassed(self):
        session, client, backend = self._failed_session()
        for deadline in (time.time() - 1, time.time() + 1):
            with self.assertRaises(APIError) as caught:
                session.recover_model_error(deadline=deadline)
            self.assertEqual(caught.exception.code, "wallclock_exceeded")
        with client.store.transaction() as db:
            db.execute("UPDATE budget SET attempts=10,units=10000000 WHERE singleton=1")
        with self.assertRaises(APIError) as caught:
            session.recover_model_error(deadline=time.time() + 1000)
        self.assertEqual(caught.exception.code, "budget_exceeded")
        for _ in range(3):
            client.circuit.failure("cli_failed")
        with self.assertRaises(APIError) as caught:
            session.recover_model_error(deadline=time.time() + 1000)
        self.assertEqual(caught.exception.code, "circuit_open")
        self.assertEqual(backend.calls, 1)
        self.assertFalse(any(e["kind"] == "bounded_recovery" for e in session.snapshot()["events"]))

    def test_expired_admission_does_not_reserve_another_decision(self):
        from unittest.mock import patch
        session, client, backend = self._failed_session()
        deadline = time.time() + 1000
        session.recover_model_error(deadline=deadline)
        with patch("agent.session.time.time", return_value=deadline):
            with self.assertRaises(APIError) as caught:
                session.advance()
        self.assertEqual(caught.exception.code, "wallclock_exceeded")
        self.assertEqual(session.snapshot()["decisions"], 1)
        self.assertEqual(client.store.snapshot()["attempts"], 1)
        self.assertEqual(backend.calls, 1)

    def test_decision_budget_and_per_code_recovery_bound_survive_restart(self):
        session, client, backend = self._failed_session(max_decisions=1)
        with self.assertRaises(APIError) as caught:
            session.recover_model_error(deadline=time.time() + 1000)
        self.assertEqual(caught.exception.code, "budget_exceeded")

    def test_two_same_code_recoveries_are_the_hard_limit(self):
        session, client, backend = self._failed_session()
        deadline = time.time() + 1000
        for _ in range(2):
            session.recover_model_error(deadline=deadline, max_recoveries=3)
            with self.assertRaises(APIError):
                session.advance()
        resumed = ResearchSession(session.path, client, session_id="recovery", max_decisions=5)
        with self.assertRaises(APIError) as caught:
            resumed.recover_model_error(deadline=deadline, max_recoveries=3)
        self.assertEqual(caught.exception.code, "recovery_exhausted")
        self.assertEqual(backend.calls, 3)

    def test_recovery_response_saved_after_deadline_does_not_execute_action(self):
        from unittest.mock import patch
        calls = []
        tools = {"inspect": {"schema": {}, "description": "offline",
                             "handler": lambda a, call_id: calls.append(call_id) or {}}}
        session, client, backend = self._failed_session(tools=tools)
        deadline = time.time() + 1000
        session.recover_model_error(deadline=deadline)

        class SlowResponse(ToolFake):
            def invoke(self, request):
                answer = super().invoke(request)
                clock.return_value = deadline + 1
                return answer

        client.backend = SlowResponse()
        with patch("agent.session.time.time", return_value=deadline - 500) as clock:
            with self.assertRaises(APIError) as caught:
                session.advance()
        self.assertEqual(caught.exception.code, "wallclock_exceeded")
        self.assertEqual(calls, [])
        self.assertIsNotNone(session.snapshot()["pending"]["response"])
        self.assertEqual(client.store.snapshot()["attempts"], 2)
        with patch("agent.session.time.time", return_value=deadline + 2):
            with self.assertRaises(APIError):
                session.advance()
        self.assertEqual(client.store.snapshot()["attempts"], 2)
        self.assertEqual(calls, [])

    def test_completed_first_action_is_skipped_after_mid_batch_crash(self):
        import agent.session as module
        from unittest.mock import patch
        calls = []

        class TwoActions(ToolFake):
            def invoke(self, request):
                answer = super().invoke(request)
                answer["result"]["tool_calls"] *= 2
                return answer

        client = AstraClient(self.client.settings, backend=TwoActions(), store=self.client.store)
        tools = {"inspect": {"description": "offline", "schema": {},
                             "handler": lambda a, call_id: calls.append(call_id) or {}}}
        session = ResearchSession(self.root / "batch.json", client, session_id="batch",
                                  messages=[{"role": "user", "content": "offline"}], tools=tools)
        original = module.atomic

        def crash_before_second(path, state):
            if state["tools"].get("call_batch-d0000_1", {}).get("status") == "pending":
                raise OSError("synthetic crash before second action was journaled")
            return original(path, state)

        with patch.object(module, "atomic", side_effect=crash_before_second), self.assertRaises(OSError):
            session.advance()
        self.assertEqual(calls, ["call_batch-d0000_0"])
        resumed = ResearchSession(session.path, client, session_id="batch", tools=tools)
        resumed.advance()
        self.assertEqual(calls, ["call_batch-d0000_0", "call_batch-d0000_1"])
        self.assertEqual(client.store.snapshot()["attempts"], 1)

    def test_legacy_cleared_timeout_still_blocks_fresh_decision(self):
        from agent.session import atomic
        session = ResearchSession(self.root / "legacy.json", self.client, session_id="traffic-sol-14",
                                  messages=[{"role": "user", "content": "recorded"}], max_decisions=60)
        state = session.snapshot()
        state.update(decisions=47, pending=None, events=[
            {"kind": "decision_reserved", "request_id": "traffic-sol-14-d0046"},
            {"kind": "model_error", "request_id": "traffic-sol-14-d0046",
             "error": {"code": "upstream_timeout", "message": "公司 CLI 调用超时。"}},
        ])
        atomic(session.path, state)
        before = session.path.read_bytes()
        for operation in (session.advance, session.preflight):
            with self.assertRaises(APIError) as caught:
                operation()
            self.assertEqual(caught.exception.code, "request_uncertain")
        with self.assertRaises(APIError):
            session.recover_model_error(deadline=time.time() + 1000)
        self.assertEqual(session.path.read_bytes(), before)
        self.assertEqual(self.client.store.snapshot()["attempts"], 0)

    def test_actual_attempt700_records_are_read_only_and_prove_no_response(self):
        """Recorded failure fixture, not a live CLI/API probe."""
        import hashlib
        import sqlite3
        from astra_api.contracts import parse_json
        root = Path(__file__).resolve().parents[1]
        run = root / "traffic-research/traffic-sol-14"
        ledger = root / ".runtime/api-rsi-v1/ducc_cli/requests.sqlite3"
        if not ledger.exists() or not (run / "session.json").exists():
            self.skipTest("Historical traffic-sol-14 records unavailable")
        before = hashlib.sha256(ledger.read_bytes()).hexdigest()
        with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
            row = db.execute("SELECT request_id,reserved_units,created FROM attempts WHERE n=700").fetchone()
            self.assertEqual(row[:2], ("traffic-sol-14-d0046", 2000000))
            status, updated, response, error = db.execute(
                "SELECT status,updated,response,error FROM requests WHERE id=?", (row[0],)).fetchone()
            self.assertEqual(status, "failed")
            self.assertIsNone(response)
            self.assertAlmostEqual(updated - row[2], 300, delta=0.1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM accounting WHERE attempt=700").fetchone()[0], 0)
        restored = APIError.from_record(parse_json(error))
        self.assertEqual(restored.code, "upstream_timeout")
        self.assertIsNone(restored.delivery)
        stem = "cli-153800-140145602417216-1796643363968661601"
        for suffix in (".stdout.json", ".stderr.txt"):
            self.assertEqual((run / "private-cli-diagnostics" / (stem + suffix)).read_bytes(), b"")
        session = ResearchSession(self.root / "recorded-copy.json", self.client, session_id="traffic-sol-14",
                                  messages=[{"role": "user", "content": "copy only"}], max_decisions=60)
        from agent.session import atomic
        recorded = parse_json((run / "session.json").read_bytes())
        recorded["contract"] = session.contract  # Only the temporary fixture uses a mock contract.
        atomic(session.path, recorded)
        with self.assertRaises(APIError):
            session.advance()
        self.assertEqual(session.snapshot()["decisions"], 47)
        self.assertEqual(self.client.store.snapshot()["attempts"], 0)
        self.assertEqual(hashlib.sha256(ledger.read_bytes()).hexdigest(), before)

    def test_context_limit_fails_before_consuming_a_decision(self):
        session = ResearchSession(self.root / "limit.json", self.client, session_id="limit",
                                  messages=[{"role": "user", "content": "x" * 5000}],
                                  context_limit_bytes=4096)
        with self.assertRaises(APIError) as caught:
            session.advance()
        self.assertEqual(caught.exception.code, "context_full")
        self.assertEqual(session.snapshot()["decisions"], 0)

    def test_session_id_rejects_invalid_request_id_prefix(self):
        for value in ("-starts-with-dash", "_underscore", "", "has space"):
            with self.subTest(value=value), self.assertRaises(APIError):
                ResearchSession(self.root / (value + ".json"), self.client, session_id=value,
                                messages=[{"role": "user", "content": "x"}])

    def test_compact_context_does_not_resend_full_history(self):
        class Recording:
            mode = "mock"

            def __init__(self):
                self.requests = []

            def invoke(self, request):
                self.requests.append(request["messages"])
                return {"result": {"content": "ok" * 1000, "tool_calls": []}, "usage": {},
                        "metadata": {"mode": "mock", "upstream_verified": False}}

        backend = Recording()
        client = AstraClient(
            load_settings(mode="mock", environ={}), backend=backend,
            store=RequestStore(self.root / "compact.db", max_attempts=50,
                               max_reserved_units=50000000),
        )
        session = ResearchSession(
            self.root / "compact.json", client, session_id="compact",
            messages=[{"role": "user", "content": "start"}],
            max_decisions=20, context_mode="compact", recent_messages=6,
            context_provider=lambda: {"active": "W000", "budget": {"forwards": 10}},
            tools={"noop": {"description": "offline", "handler": lambda a, call_id: {},
                            "schema": {"type": "object", "properties": {},
                                       "additionalProperties": False}}},
        )
        for _ in range(12):
            session.advance()
        full = session.snapshot()["messages"]
        sent = backend.requests[-1]
        self.assertGreater(len(full), len(sent))
        self.assertLessEqual(len(sent), 1 + 1 + 6)
        self.assertEqual(sent[0]["role"], "user")
        self.assertEqual(sent[1]["role"], "developer")
        self.assertIn("Host-maintained research state", sent[1]["content"])
        result = session.advance()
        self.assertLess(result["context"]["sent_bytes"], result["context"]["full_bytes"])
        self.assertIn("read_transcript", session.tools, sorted(session.tools))
        page = session.tools["read_transcript"]["handler"]({"offset": 0, "limit": 5})
        self.assertGreaterEqual(page["total"], len(full))
        self.assertEqual(page["messages"][0]["role"], "user")



class TokenBudgetTests(unittest.TestCase):
    class TokenBackend:
        mode = "mock"

        def invoke(self, request):
            return {"result": "ok",
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 5,
                              "total_tokens": 1005},
                    "metadata": {"mode": "mock", "upstream_verified": False,
                                 "prompt_bytes": 3000, "context_window": 20000,
                                 "max_output_tokens": 4000}}

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.client = AstraClient(
            load_settings(mode="mock", environ={}),
            backend=self.TokenBackend(),
            store=RequestStore(self.root / "requests.db", max_attempts=20,
                               max_reserved_units=20000000),
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_real_cli_usage_calibrates_the_next_preflight(self):
        session = ResearchSession(
            self.root / "calibrated.json", self.client, session_id="calibrated",
            messages=[{"role": "user", "content": "start"}], max_decisions=4,
            max_context_tokens=20000, reserved_output_tokens=4000,
            safety_margin_tokens=1000,
        )
        result = session.advance()
        stats = session.snapshot()["token_stats"]
        self.assertEqual(stats["prompt_tokens"], 1000)
        self.assertEqual(stats["context_window"], 20000)
        self.assertAlmostEqual(stats["tokens_per_byte"], 1000 / 3000)
        preflight = session.preflight()
        self.assertTrue(preflight["calibrated"])
        self.assertLessEqual(preflight["estimated_input_tokens"],
                             preflight["soft_limit_tokens"])
        self.assertEqual(result["context"]["estimated_input_tokens"], 1000)

    def test_context_full_is_rejected_before_consuming_a_decision(self):
        session = ResearchSession(
            self.root / "too-big.json", self.client, session_id="too-big",
            messages=[{"role": "user", "content": "x" * 50000}], max_decisions=4,
            max_context_tokens=12000, reserved_output_tokens=3000,
            safety_margin_tokens=1000,
        )
        with self.assertRaises(APIError) as caught:
            session.preflight()
        self.assertEqual(caught.exception.code, "context_full")
        self.assertEqual(session.snapshot()["decisions"], 0)

    def test_orphan_tool_at_window_start_terminates(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "start"},
            {"role": "tool", "tool_call_id": "orphan-1", "content": "a"},
            {"role": "tool", "tool_call_id": "orphan-2", "content": "b"},
            {"role": "assistant", "content": "continuing"},
            {"role": "tool", "tool_call_id": "call-3", "content": "c"},
        ]
        session = ResearchSession(
            self.root / "orphan.json", self.client, session_id="orphan",
            messages=messages, max_decisions=2, recent_messages=4,
        )
        built = session.build_context()
        self.assertTrue(built["messages"])
        self.assertEqual(built["messages"][-2]["content"], "continuing")

    def test_large_tool_result_is_clipped_only_in_the_sent_context(self):
        huge = "observation-" + "z" * 80000
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "noop", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": huge},
        ]
        session = ResearchSession(
            self.root / "clip.json", self.client, session_id="clip",
            messages=messages, max_decisions=4, recent_messages=8,
            max_tool_message_bytes=4000,
            tools={"noop": {"description": "offline", "handler": lambda a, call_id: {},
                            "schema": {"type": "object", "properties": {},
                                       "additionalProperties": False}}},
        )
        built = session.build_context()
        sent_tool = [m for m in built["messages"] if m["role"] == "tool"][0]
        self.assertIn("context clip", sent_tool["content"])
        self.assertLess(len(sent_tool["content"]), 5000)
        self.assertEqual(len(session.snapshot()["messages"][-1]["content"]), len(huge))


if __name__ == "__main__":
    unittest.main()
