#!/usr/bin/env python3
"""Explicit one-call live HTTP verification, with in-memory local credentials."""

import argparse
import json
from pathlib import Path
import secrets
import sys
import threading

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import requests

from astra_api import AstraClient
from astra_api.config import load_settings
from astra_api.server import ProjectServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Required: consumes one company model call.")
    args = parser.parse_args()
    if not args.live:
        parser.error("--live is required; no implicit paid model calls")
    settings = load_settings()
    client = AstraClient(settings)
    token = secrets.token_hex(32)  # Only in memory, never printed or persisted.
    server = ProjectServer(("127.0.0.1", 0), client, token,
                           request_limit_bytes=settings.request_limit_bytes)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request_id = "live-http-" + secrets.token_hex(12)
    headers = {"Authorization": "Bearer " + token, "X-Request-Id": request_id}
    body = {"model": "astra-max", "messages": [{"role": "user", "content":
            "Reply with exactly ASTRA_API_OK. This is a connectivity test, no tools or experiment."}],
            "stream": False}
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        response = requests.post(url + "/v1/chat/completions", headers=headers, json=body,
                                 timeout=(5, settings.timeout_seconds + 20))
        if response.status_code != 200:
            print(json.dumps({"passed": False, "local_status": response.status_code,
                              "error": response.json().get("error")}, ensure_ascii=False))
            return 1
        first = response.json()
        if first["choices"][0]["message"]["content"].strip() != "ASTRA_API_OK":
            print(json.dumps({"passed": False, "error": "response_not_probe_sentinel"}))
            return 1
        replay = requests.post(url + "/v1/chat/completions", headers=headers, json=body,
                               timeout=(5, settings.timeout_seconds + 20))
        health = requests.get(url + "/healthz", headers=headers, timeout=5)
        charged_attempts = client.store.attempt_count(request_id)
        result = {
            "passed": replay.status_code == 200 and first == replay.json()
                      and charged_attempts == 1
                      and first["rsi"]["reported_models"] == [settings.model],
            "request_id": request_id, "response": "ASTRA_API_OK",
            "reported_models": first["rsi"]["reported_models"],
            "requested_effort": first["rsi"]["requested_effort"],
            "effort_verification": first["rsi"]["effort_verification"],
            "http_status": response.status_code, "replay_status": replay.status_code,
            "charged_attempts": charged_attempts,
            "reported_cost_usd": first["rsi"].get("total_cost_usd"),
            "health_upstream_verified": health.json()["upstream_verified"],
            "service_stopped_after_test": True,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
