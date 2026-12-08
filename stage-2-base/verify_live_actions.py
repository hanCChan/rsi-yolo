#!/usr/bin/env python3
"""Two explicit model calls verify action/observation IO, not weight research."""

import argparse
import json
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from astra_api import APIError, AstraClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not args.live:
        parser.error("--live is required; this consumes up to two company model calls")
    client = AstraClient()
    prefix = "action-probe-" + secrets.token_hex(10)
    tools = [{"type": "function", "function": {
        "name": "inspect_synthetic_record",
        "description": "Only an API test. Returns synthetic test data; no model weights or data are read.",
        "parameters": {"type": "object", "properties": {"version": {"type": "string", "enum": ["TEST"]}},
                       "required": ["version"], "additionalProperties": False},
    }}]
    messages = [{"role": "system", "content":
                 "This is only a host-action API test, not a research task. "
                 "First call inspect_synthetic_record(version=TEST) exactly once. "
                 "After its tool result, reply with exactly ACTION_API_OK, and no further tool calls."},
                {"role": "user", "content": "Perform the API protocol test."}]
    try:
        first = client.chat(messages, tools=tools, tool_choice="required", request_id=prefix + "-1")
        message = first["choices"][0]["message"]
        calls = message.get("tool_calls", [])
        if len(calls) != 1 or calls[0]["function"]["name"] != "inspect_synthetic_record":
            raise APIError("probe_mismatch", "工具探针未返回预期动作。")
        messages.append(message)
        messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "content":
                         '{"synthetic":true,"api_test_only":true,"version":"TEST","observed":"ok"}'})
        second = client.chat(messages, tools=tools, request_id=prefix + "-2")
        end = second["choices"][0]["message"]
        passed = end["content"].strip() == "ACTION_API_OK" and not end.get("tool_calls")
        print(json.dumps({
            "passed": passed, "reported_models": first["rsi"]["reported_models"],
            "requested_effort": first["rsi"]["requested_effort"],
            "action": calls[0]["function"]["name"], "response": end["content"],
            "charged_attempts": client.store.attempt_count(prefix + "-1")
                                + client.store.attempt_count(prefix + "-2"),
            "synthetic_observation_only": True, "weight_research_started": False,
        }, ensure_ascii=False, indent=2))
        return 0 if passed else 1
    except APIError as error:
        print(json.dumps({"passed": False, "error": error.public()}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
