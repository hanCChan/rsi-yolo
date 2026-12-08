#!/usr/bin/env python
"""Measure real Astra API concurrency and latency. Explicit --live is required."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from astra_api import AstraClient  # noqa: E402


def one(client, index, concurrency):
    request_id = f"bench-c{concurrency}-{index}-{secrets.token_hex(3)}"
    started = time.monotonic()
    result = client.chat(
        [{"role": "user", "content":
          "Reply with exactly BENCH_OK. This is a latency measurement, no tools or research."}],
        request_id=request_id,
    )
    elapsed = time.monotonic() - started
    return {
        "request_id": request_id, "elapsed_seconds": elapsed,
        "text": result["choices"][0]["message"]["content"].strip(),
        "usage": result.get("usage"),
        "cost_usd": result.get("rsi", {}).get("total_cost_usd"),
        "reported_models": result.get("rsi", {}).get("reported_models"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if not args.live:
        parser.error("--live is required; this spends real API calls")
    client = AstraClient()
    report = {"model": client.settings.model, "max_concurrency": client.settings.max_concurrency,
              "runs": {}}
    for concurrency in [int(value) for value in args.concurrency.split(",")]:
        results = []
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(one, client, index, concurrency)
                       for index in range(concurrency * args.repeats)]
            results = [future.result() for future in futures]
        wall = time.monotonic() - started
        report["runs"][str(concurrency)] = {
            "requests": len(results), "wall_seconds": wall,
            "requests_per_second": len(results) / wall if wall else None,
            "latencies": sorted(item["elapsed_seconds"] for item in results),
            "tokens": sum((item["usage"] or {}).get("total_tokens", 0) for item in results),
            "cost_usd": sum(item["cost_usd"] or 0 for item in results),
            "texts": [item["text"] for item in results],
            "models": sorted({model for item in results
                              for model in (item["reported_models"] or [])}),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
