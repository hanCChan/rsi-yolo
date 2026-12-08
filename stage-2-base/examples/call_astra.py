#!/usr/bin/env python3
"""Call the local Astra API from any Python project (only requests is required)."""

import json
import os
import secrets

import requests


def main():
    token = os.environ.get("RSI_API_TOKEN")
    if not token:
        raise SystemExit("Set RSI_API_TOKEN to the local gateway token first.")
    response = requests.post(
        "http://127.0.0.1:8765/v1/chat/completions",
        headers={"Authorization": "Bearer " + token, "X-Request-Id": "example-" + secrets.token_hex(12)},
        json={"model": "astra-max", "messages": [
            {"role": "user", "content": "用一句话解释权重空间编程。"}], "stream": False},
        timeout=(5, 200),
    )
    response.raise_for_status()
    data = response.json()
    print(data["choices"][0]["message"]["content"])
    print(json.dumps(data["rsi"], ensure_ascii=False))


if __name__ == "__main__":
    main()
