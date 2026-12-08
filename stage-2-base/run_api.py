#!/usr/bin/env python3
"""Host API commands. A live probe is a bounded model call, never a research run."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from astra_api import APIError, AstraClient
from astra_api.config import load_settings
from astra_api.server import serve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "api.yaml")
    parser.add_argument("--mock", action="store_true", help="Explicit offline mock, never Astra.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Local config/budget only; does not call a model.")
    sub.add_parser("serve", help="Run the loopback-only, authenticated HTTP API.")
    sub.add_parser("probe", help="One minimal connectivity probe, not autonomous research.")
    chat = sub.add_parser("chat", help="Read a UTF-8 prompt from stdin; output JSON.")
    chat.add_argument("--request-id", default=None)
    args = parser.parse_args()
    try:
        settings = load_settings(args.config, mode="mock" if args.mock else None)
        client = AstraClient(settings)
        if args.command == "status":
            result = client.info()
        elif args.command == "serve":
            token = os.environ.get(settings.token_env, "")
            serve(client, token, port=settings.port)
            return 0
        else:
            if args.command == "probe":
                prompt = "Reply with exactly ASTRA_API_OK. No tools. This is only a connectivity test."
                request_id = None
            else:
                raw = sys.stdin.buffer.read(settings.request_limit_bytes + 1)
                if not raw or len(raw) > settings.request_limit_bytes:
                    raise APIError("request_too_large", "stdin 提示词为空或超过字节上限。")
                try:
                    prompt = raw.decode("utf-8")
                except UnicodeError:
                    raise APIError("invalid_request", "stdin 必须是 UTF-8 文本。") from None
                request_id = args.request_id
            result = client.chat([{"role": "user", "content": prompt}], request_id=request_id)
            if args.command == "probe":
                expected = result["choices"][0]["message"]["content"].strip()
                if client.backend.mode == "ducc_cli" and expected != "ASTRA_API_OK":
                    raise APIError("probe_mismatch", "模型响应未满足最小连通性探针要求。")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    except APIError as error:
        print(json.dumps({"error": error.public()}, ensure_ascii=False), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
