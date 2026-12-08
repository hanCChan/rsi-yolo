"""Only synthetic local Python subprocesses; never runs ducc or a model."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

from astra_api.errors import APIError
from astra_api.process import run_bounded


class ProcessTests(unittest.TestCase):
    def invoke(self, script, *, limit=1024, timeout=3, prompt=b"test"):
        with tempfile.TemporaryDirectory() as cwd:
            return run_bounded(
                [sys.executable, "-I", "-B", "-c", script], prompt,
                cwd=cwd, env={"PATH": os.environ.get("PATH", "")}, timeout=timeout, output_limit=limit,
            )

    def test_stdin_and_stdout(self):
        result = self.invoke("import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())")
        self.assertEqual(result, b"test")

    def test_output_limit_includes_stderr(self):
        for stream in ("stdout", "stderr"):
            with self.subTest(stream=stream), self.assertRaises(APIError) as caught:
                self.invoke(f'import sys; sys.{stream}.write("x"*2048)', limit=1024)
            self.assertEqual(caught.exception.code, "upstream_too_large")

    def test_timeout(self):
        with self.assertRaises(APIError) as caught:
            self.invoke("import time; time.sleep(3)", timeout=0.15)
        self.assertEqual(caught.exception.code, "upstream_timeout")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(caught.exception.delivery, "unknown")
        self.assertFalse(caught.exception.details["upstream_cancellation_confirmed"])

    def test_nonzero_error_does_not_echo_stderr(self):
        with self.assertRaises(APIError) as caught:
            self.invoke('import sys; sys.stderr.write("secret-value"); sys.exit(3)')
        self.assertEqual(caught.exception.status, 3)
        self.assertNotIn("secret-value", str(caught.exception))
        self.assertEqual(caught.exception.details["category"], "unknown")

    def test_nonzero_result_envelope_reaches_backend_for_accounting(self):
        result = self.invoke(
            'import json, sys; print(json.dumps({"type":"result","is_error":True,'
            '"subtype":"error_max_structured_output_retries","total_cost_usd":0.1})); sys.exit(1)')
        self.assertIn(b'"total_cost_usd": 0.1', result)

    def test_transport_category_does_not_prove_safe_delivery(self):
        with self.assertRaises(APIError) as caught:
            self.invoke('import sys; sys.stderr.write("503 connection reset"); sys.exit(1)')
        self.assertEqual(caught.exception.details["category"], "transient_transport")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(caught.exception.delivery, "unknown")
        with self.assertRaises(APIError) as caught:
            self.invoke('import sys; sys.stderr.write("unauthorized"); sys.exit(1)')
        self.assertFalse(caught.exception.retryable)

    def test_private_capture_preserves_actual_stderr_without_echo(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root, patch.dict(
                os.environ, {"RSI_CLI_CAPTURE_DIR": root}):
            with self.assertRaises(APIError) as caught:
                self.invoke('import sys; sys.stderr.write("secret-value"); sys.exit(7)')
            details = caught.exception.details
            self.assertEqual(Path(details["stderr_file"]).read_text(), "secret-value")
            self.assertEqual(details["exit_code"], 7)
            self.assertNotIn("secret-value", str(caught.exception.public()))

    def test_empty_timeout_has_private_counts_and_paths_not_a_safe_retry(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root, patch.dict(
                os.environ, {"RSI_CLI_CAPTURE_DIR": root}):
            with self.assertRaises(APIError) as caught:
                self.invoke("import sys,time; sys.stdin.buffer.read(); time.sleep(3)", timeout=0.15)
            error = caught.exception
            self.assertEqual(error.details["stdout_bytes"], 0)
            self.assertEqual(error.details["stderr_bytes"], 0)
            self.assertEqual(error.details["stdin_bytes_written"], 4)
            self.assertEqual(Path(error.details["stdout_file"]).read_bytes(), b"")
            self.assertEqual(Path(error.details["stderr_file"]).read_bytes(), b"")
            self.assertFalse(error.retryable)
            self.assertEqual(error.delivery, "unknown")


if __name__ == "__main__":
    unittest.main()
