from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from astra_api import APIError, AstraClient
from astra_api.config import load_settings
from astra_api.ducc_backend import DuccBackend
from astra_api.store import RequestStore


class Fake:
    mode = "mock"

    def __init__(self, answer=None, fail=False):
        self.calls = 0
        self.fail = fail
        self.answer = answer or {
            "result": "mock response, not Astra",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "metadata": {"mode": "mock", "upstream_verified": False},
        }

    def invoke(self, request):
        self.calls += 1
        if self.fail:
            raise APIError("upstream_timeout", "offline timeout", retryable=True)
        return self.answer


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = load_settings(mode="mock", environ={})
        self.store = RequestStore(Path(self.temp.name) / "requests.db",
                                  max_attempts=3, max_reserved_units=3000000)

    def tearDown(self):
        self.temp.cleanup()

    def test_success_replays_without_reinvoking(self):
        fake = Fake()
        client = AstraClient(self.settings, backend=fake, store=self.store)
        messages = [{"role": "user", "content": "hello"}]
        first = client.chat(messages, request_id="test1")
        second = client.chat(messages, request_id="test1")
        self.assertEqual(first, second)
        self.assertEqual(fake.calls, 1)
        self.assertFalse(second["rsi"]["upstream_verified"])
        self.assertEqual(self.store.snapshot()["reserved_units"], 1000000)

    def test_failure_is_charged_and_resume_does_not_retry(self):
        fake = Fake(fail=True)
        client = AstraClient(self.settings, backend=fake, store=self.store)
        messages = [{"role": "user", "content": "hello"}]
        for _ in range(2):
            with self.assertRaises(APIError):
                client.chat(messages, request_id="test1")
        self.assertEqual(fake.calls, 1)
        self.assertEqual(self.store.snapshot()["attempts"], 1)

    def test_retryable_timeout_never_reinvokes_even_with_retry_config(self):
        fake = Fake(fail=True)
        client = AstraClient(replace(self.settings, max_attempts_per_request=3),
                             backend=fake, store=self.store)
        for _ in range(3):
            with self.assertRaises(APIError) as caught:
                client.chat([{"role": "user", "content": "same"}], request_id="timeout")
            self.assertEqual(caught.exception.code, "upstream_timeout")
        self.assertEqual(fake.calls, 1)
        self.assertEqual(self.store.attempt_count("timeout"), 1)

    def test_journal_recovery_never_invokes_missing_or_pending_request(self):
        fake = Fake()
        client = AstraClient(self.settings, backend=fake, store=self.store)
        messages = [{"role": "user", "content": "same"}]
        with self.assertRaises(APIError) as caught:
            client.recover_response(messages, request_id="missing")
        self.assertEqual(caught.exception.code, "response_not_found")
        self.assertEqual(caught.exception.delivery, "not_sent")
        self.assertEqual(self.store.snapshot()["attempts"], 0)
        # A pending *charged* id cannot be considered absent, even with circuit open.
        import hashlib
        from astra_api.contracts import canonical
        request = client.prepare({"messages": messages})
        digest = hashlib.sha256(canonical({"request": request,
                                          "contract": self.settings.contract()})).hexdigest()
        self.store.begin("pending", digest, 1000000)
        for _ in range(3):
            client.circuit.failure("cli_failed")
        with self.assertRaises(APIError) as caught:
            client.recover_response(messages, request_id="pending")
        self.assertEqual(caught.exception.code, "request_uncertain")
        self.assertEqual(fake.calls, 0)

    def test_saved_response_is_recoverable_with_all_slots_busy(self):
        fake = Fake()
        client = AstraClient(self.settings, backend=fake, store=self.store)
        messages = [{"role": "user", "content": "same"}]
        saved = client.chat(messages, request_id="saved")
        for _ in range(self.settings.max_concurrency):
            client.slots.acquire()
        try:
            self.assertEqual(client.chat(messages, request_id="saved"), saved)
            self.assertEqual(client.recover_response(messages, request_id="saved"), saved)
            with self.assertRaises(APIError) as caught:
                client.recover_response([{"role": "user", "content": "changed"}], request_id="saved")
            self.assertEqual(caught.exception.code, "request_conflict")
        finally:
            for _ in range(self.settings.max_concurrency):
                client.slots.release()
        self.assertEqual(fake.calls, 1)

    def test_invalid_fields_are_not_charged(self):
        client = AstraClient(self.settings, backend=Fake(), store=self.store)
        for extra in ({"max_tokens": 10}, {"reasoning_effort": "guess"}, {"stream": True},
                      {"model": "other"}, {"model": {}}, {"n": 1.0},
                      {"tools": [], "tool_choice": {}}):
            with self.subTest(extra=extra), self.assertRaises(APIError):
                client.complete({"messages": [{"role": "user", "content": "x"}], **extra})
        self.assertEqual(self.store.snapshot()["attempts"], 0)

    def test_structured_host_tools_never_execute_here(self):
        fake = Fake(answer={"result": {"content": None, "tool_calls": [
            {"name": "inspect", "arguments": {"version": "W000"}}]},
            "usage": {}, "metadata": {"mode": "mock", "upstream_verified": False}})
        client = AstraClient(self.settings, backend=fake, store=self.store)
        result = client.chat([{"role": "user", "content": "inspect"}], tools=[{
            "type": "function", "function": {"name": "inspect", "parameters": {
                "type": "object", "properties": {"version": {"type": "string"}},
                "required": ["version"], "additionalProperties": False}}}], request_id="test1")
        message = result["choices"][0]["message"]
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]), {"version": "W000"})
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")

    def test_unknown_tool_argument_is_rejected(self):
        fake = Fake(answer={"result": {"content": None, "tool_calls": [
            {"name": "inspect", "arguments": {"unexpected": True}}]},
            "usage": {}, "metadata": {"mode": "mock", "upstream_verified": False}})
        client = AstraClient(self.settings, backend=fake, store=self.store)
        with self.assertRaises(APIError):
            client.chat([{"role": "user", "content": "inspect"}], tools=[{
                "type": "function", "function": {"name": "inspect", "parameters": {
                    "type": "object", "properties": {}, "additionalProperties": False}}}])
        self.assertEqual(fake.calls, 1)

    def test_extra_action_fields_are_rejected_before_execution(self):
        for result in (
            {"content": "x", "tool_calls": [], "unexpected": True},
            {"content": None, "tool_calls": [
                {"name": "inspect", "arguments": {}, "unexpected": True}]},
        ):
            with self.subTest(result=result):
                fake = Fake(answer={"result": result, "usage": {},
                                    "metadata": {"mode": "mock", "upstream_verified": False}})
                client = AstraClient(self.settings, backend=fake, store=self.store)
                with self.assertRaises(APIError):
                    client.chat([{"role": "user", "content": "inspect"}], tools=[{
                        "type": "function", "function": {"name": "inspect", "parameters": {
                            "type": "object", "properties": {}, "additionalProperties": False}}}])

    def test_backend_mode_cannot_silently_change(self):
        live = replace(self.settings, backend="ducc_cli")
        with self.assertRaises(APIError):
            AstraClient(live, backend=Fake(), store=self.store)


class DuccTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = load_settings(environ={"RSI_DUCC_USERNAME": "test-account"})
        self.settings = replace(self.settings, state_dir=Path(self.temp.name))
        self.commands = []

    def tearDown(self):
        self.temp.cleanup()

    def executor(self, command, prompt, **kwargs):
        self.commands.append((command, prompt, kwargs))
        return json.dumps({
            "is_error": False, "result": "offline fake", "num_turns": 1,
            "modelUsage": {"gpt-6.2-astra": {"inputTokens": 2, "outputTokens": 3}},
        }).encode()

    def test_command_no_tools_mcp_fallback_or_inherited_local_secret(self):
        answer = DuccBackend(self.settings, executor=self.executor).invoke(
            {"messages": [{"role": "user", "content": "test"}]})
        command, prompt, kwargs = self.commands[0]
        for flag, value in (("--model", "gpt-6.2-astra"), ("--effort", "max"), ("--tools", ""),
                            ("--username", "test-account"), ("--setting-sources", "")):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn("--strict-mcp-config", command)
        self.assertNotIn("--fallback-model", command)
        self.assertEqual(kwargs["env"].get("RSI_API_TOKEN"), "")
        self.assertEqual(answer["usage"]["total_tokens"], 5)

    def test_model_mismatch_rejected(self):
        def executor(*args, **kwargs):
            return b'{"is_error":false,"result":"x","modelUsage":{"other-model":{}}}'
        with self.assertRaises(APIError) as caught:
            DuccBackend(self.settings, executor=executor).invoke(
                {"messages": [{"role": "user", "content": "test"}]})
        self.assertEqual(caught.exception.code, "model_mismatch")

    def test_deepseek_text_json_omits_only_cli_schema_helper(self):
        settings = replace(self.settings, model="DeepSeek-V4-Pro")
        captured = []

        def executor(command, prompt, **kwargs):
            captured.append((command, prompt))
            return json.dumps({
                "is_error": False,
                "result": '{"content":"inspect","tool_calls":[{"name":"inspect","arguments":{}}]}',
                "modelUsage": {"DeepSeek-V4-Pro": {"inputTokens": 10, "outputTokens": 20}},
            }).encode()

        answer = DuccBackend(settings, executor=executor).invoke({
            "messages": [{"role": "user", "content": "inspect"}],
            "tools": [{"type": "function", "function": {"name": "inspect", "parameters": {
                "type": "object", "properties": {}, "additionalProperties": False}}}],
            "tool_choice": "auto",
        })
        self.assertNotIn("--json-schema", captured[0][0])
        self.assertEqual(captured[0][0][captured[0][0].index("--tools") + 1], "")
        self.assertIn(b'"additionalProperties":false', captured[0][1])
        self.assertEqual(answer["result"]["tool_calls"][0]["name"], "inspect")
        self.assertEqual(answer["metadata"]["action_transport"], "text_json_host_validated")

    def test_error_envelope_keeps_cost_and_does_not_echo_raw_errors(self):
        def executor(*args, **kwargs):
            return json.dumps({
                "type": "result", "is_error": True,
                "subtype": "error_max_structured_output_retries", "num_turns": 6,
                "errors": ["credential-secret"], "total_cost_usd": 0.138559,
                "modelUsage": {"gpt-6.2-astra": {"inputTokens": 10, "outputTokens": 20}},
            }).encode()

        with self.assertRaises(APIError) as caught:
            DuccBackend(self.settings, executor=executor).invoke({
                "messages": [{"role": "user", "content": "inspect"}]})
        self.assertEqual(caught.exception.code, "cli_structured_output_failed")
        self.assertEqual(caught.exception.accounting["reported_cost_usd"], 0.138559)
        self.assertNotIn("credential-secret", str(caught.exception.public()))

    def test_cli_error_not_echoed(self):
        def executor(*args, **kwargs):
            return b'{"is_error":true,"result":"credential-secret"}'
        with self.assertRaises(APIError) as caught:
            DuccBackend(self.settings, executor=executor).invoke(
                {"messages": [{"role": "user", "content": "test"}]})
        self.assertNotIn("credential-secret", str(caught.exception))

    def test_terminal_usage_shape_exception_is_completed_not_unknown(self):
        def executor(*args, **kwargs):
            return b'{"type":"result","is_error":false,"result":"x","total_cost_usd":0.25,"modelUsage":{"gpt-6.2-astra":[]}}'
        with self.assertRaises(APIError) as caught:
            DuccBackend(self.settings, executor=executor).invoke({
                "messages": [{"role": "user", "content": "x"}], "response_schema": {}})
        self.assertEqual(caught.exception.code, "cli_invalid_result")
        self.assertEqual(caught.exception.delivery, "completed")
        self.assertEqual(caught.exception.accounting["reported_cost_usd"], 0.25)

    def test_empty_or_nonterminal_output_is_unknown_delivery(self):
        for raw in (b"", b"not json", b'{"type":"assistant","is_error":false,"result":"x"}'):
            with self.subTest(raw=raw), self.assertRaises(APIError) as caught:
                DuccBackend(self.settings, executor=lambda *a, **k: raw).invoke({
                    "messages": [{"role": "user", "content": "x"}]})
            self.assertEqual(caught.exception.delivery, "unknown")

    def test_business_content_never_in_argv_even_large_system_message(self):
        marker = "private-business-marker-"
        messages = [{"role": "system", "content": marker + "x" * 200000},
                    {"role": "user", "content": "test"}]
        DuccBackend(self.settings, executor=self.executor).invoke({"messages": messages})
        command, prompt, _ = self.commands[0]
        self.assertNotIn(marker, "\n".join(command))
        self.assertIn(marker.encode(), prompt)
        self.assertLess(max(len(arg.encode()) for arg in command), 4096)

    def test_business_schema_only_in_stdin_with_fixed_value_wrapper(self):
        captured = []

        def executor(command, prompt, **kwargs):
            captured.append((command, prompt))
            return json.dumps({"is_error": False, "structured_output": {"value": {"ok": True}},
                               "modelUsage": {"gpt-6.2-astra": {}}}).encode()

        answer = DuccBackend(self.settings, executor=executor).invoke({
            "messages": [{"role": "user", "content": "test"}],
            "response_schema": {"type": "object", "description": "business-private-schema-marker",
                                "properties": {"ok": {"type": "boolean"}}},
        })
        self.assertEqual(answer["result"], {"ok": True})
        command, prompt = captured[0]
        self.assertNotIn("business-private-schema-marker", "\n".join(command))
        self.assertIn(b"business-private-schema-marker", prompt)

    def test_prompt_size_guard_rejects_before_executor(self):
        calls = []

        def executor(command, prompt, **kwargs):
            calls.append(prompt)
            return b"{}"

        backend = DuccBackend(self.settings, executor=executor)
        with mock.patch.dict("os.environ", {"RSI_MAX_PROMPT_TOKENS": "5000"}):
            with self.assertRaises(APIError) as caught:
                backend.invoke({"messages": [
                    {"role": "user", "content": "x" * 20000}]})
        self.assertEqual(caught.exception.code, "context_full")
        self.assertEqual(calls, [])

    def test_cli_window_metadata_is_reported(self):
        def executor(command, prompt, **kwargs):
            return json.dumps({
                "is_error": False, "result": "ok", "num_turns": 1,
                "modelUsage": {"gpt-6.2-astra": {
                    "inputTokens": 1234, "outputTokens": 5,
                    "contextWindow": 200000, "maxOutputTokens": 32000}},
            }).encode()

        answer = DuccBackend(self.settings, executor=executor).invoke(
            {"messages": [{"role": "user", "content": "test"}]})
        self.assertEqual(answer["metadata"]["context_window"], 200000)
        self.assertEqual(answer["metadata"]["max_output_tokens"], 32000)
        self.assertGreater(answer["metadata"]["prompt_bytes"], 0)


class CircuitTests(unittest.TestCase):
    class Failing:
        mode = "mock"

        def __init__(self):
            self.calls = 0

        def invoke(self, request):
            self.calls += 1
            raise APIError("cli_invalid_result", "synthetic infrastructure failure")

    class Working:
        mode = "mock"

        def __init__(self):
            self.calls = 0

        def invoke(self, request):
            self.calls += 1
            return {"result": "ok",
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                              "total_tokens": 2},
                    "metadata": {"mode": "mock", "upstream_verified": False}}

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = load_settings(mode="mock", environ={})

    def tearDown(self):
        self.temp.cleanup()

    def client(self, backend):
        return AstraClient(
            self.settings, backend=backend,
            store=RequestStore(self.root / "requests.db", max_attempts=100,
                               max_reserved_units=100000000),
        )

    def test_consecutive_infrastructure_failures_open_shared_circuit(self):
        backend = self.Failing()
        client = self.client(backend)
        for index in range(3):
            with self.assertRaises(APIError):
                client.chat([{"role": "user", "content": "x"}],
                            request_id=f"fail-{index}")
        self.assertEqual(backend.calls, 3)
        with self.assertRaises(APIError) as caught:
            client.chat([{"role": "user", "content": "x"}], request_id="fail-3")
        self.assertEqual(caught.exception.code, "circuit_open")
        self.assertEqual(backend.calls, 3)
        self.assertEqual(client.info()["circuit"]["state"], "open")
        self.assertFalse(client.circuit_available())
        client.reset_circuit()
        self.assertTrue(client.circuit_available())

    def test_replay_still_works_while_circuit_is_open(self):
        backend = self.Working()
        client = self.client(backend)
        messages = [{"role": "user", "content": "same request"}]
        first = client.chat(messages, request_id="replay-1")
        for _ in range(3):
            client.circuit.failure("cli_failed")
        self.assertFalse(client.circuit_available())
        replay = client.chat(messages, request_id="replay-1")
        self.assertEqual(first, replay)
        self.assertEqual(backend.calls, 1)


if __name__ == "__main__":
    unittest.main()
