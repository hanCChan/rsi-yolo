"""All HTTP tests bind loopback and use a labelled mock, not Astra."""

from contextlib import contextmanager
import threading
import socket
import time
import unittest

import requests

from astra_api.errors import APIError
from astra_api.server import ProjectServer

TOKEN = "offline-test-local-token-32-characters"


class MockClient:
    model_alias = "astra-max"

    def __init__(self):
        self.calls = []

    def info(self):
        return {"mode": "mock", "upstream_verified": False}

    def complete(self, body, *, request_id):
        self.calls.append((body, request_id))
        return {"object": "chat.completion", "mode": "mock", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "mock, not Astra"},
             "finish_reason": "stop"}]}


@contextmanager
def running():
    client = MockClient()
    server = ProjectServer(("127.0.0.1", 0), client, TOKEN)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", client
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class ServerTests(unittest.TestCase):
    def test_loopback_and_token_required(self):
        for address, token in ((("0.0.0.0", 0), TOKEN), (("127.0.0.1", 0), "short")):
            with self.assertRaises(APIError):
                ProjectServer(address, MockClient(), token)

    def test_auth_and_health_is_not_connectivity_claim(self):
        with running() as (url, _):
            self.assertEqual(requests.get(url + "/healthz", timeout=5).status_code, 401)
            response = requests.get(url + "/healthz", headers={"Authorization": "Bearer " + TOKEN}, timeout=5)
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["upstream_verified"])

    def test_chat_and_request_id(self):
        with running() as (url, client):
            body = {"messages": [{"role": "user", "content": "x"}]}
            response = requests.post(url + "/v1/chat/completions", json=body, timeout=5,
                                     headers={"Authorization": "Bearer " + TOKEN, "X-Request-Id": "test1"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(client.calls, [(body, "test1")])
            self.assertEqual(response.json()["mode"], "mock")

    def test_invalid_json_and_origin_never_call_model(self):
        with running() as (url, client):
            headers = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}
            response = requests.post(url + "/v1/chat/completions", data='{"a":1,"a":2}',
                                     headers=headers, timeout=5)
            self.assertEqual(response.status_code, 400)
            response = requests.post(url + "/v1/chat/completions", json={"messages": []},
                                     headers={**headers, "Origin": "https://example.invalid"}, timeout=5)
            self.assertEqual(response.status_code, 403)
            self.assertEqual(client.calls, [])

    def test_error_not_traceback(self):
        class Broken(MockClient):
            def complete(self, body, *, request_id):
                raise RuntimeError("hidden-secret-and-path")
        server = ProjectServer(("127.0.0.1", 0), Broken(), TOKEN)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            response = requests.post(
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                json={}, headers={"Authorization": "Bearer " + TOKEN}, timeout=5,
            )
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("hidden-secret", response.text)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_absolute_header_deadline_defeats_continuous_drip(self):
        server = ProjectServer(("127.0.0.1", 0), MockClient(), TOKEN,
                               input_deadline_seconds=0.3)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with socket.create_connection(("127.0.0.1", server.server_port), timeout=2) as client:
                client.sendall(b"GET /healthz HTTP/1.1\r\nX-Drip: ")
                started = time.monotonic()
                closed = False
                while time.monotonic() - started < 1:
                    try:
                        client.sendall(b"x")
                    except (BrokenPipeError, ConnectionResetError):
                        closed = True
                        break
                    time.sleep(0.04)  # Synthetic local timing test only.
                client.settimeout(1)
                try:
                    closed = closed or client.recv(1) == b""
                except ConnectionResetError:
                    closed = True
                self.assertTrue(closed)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
