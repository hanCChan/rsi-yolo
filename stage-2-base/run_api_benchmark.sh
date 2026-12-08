#!/bin/bash
set -euo pipefail
if [[ "${RSI_ENABLE_LEGACY_WORKFLOWS:-0}" != "1" ]]; then
  printf '%s\n' "Historical paid benchmark is disabled by default; it is not the scientific mainline." >&2
  exit 2
fi
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export RSI_DUCC_USERNAME="${RSI_DUCC_USERNAME:-hanchengcheng01}"
exec env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
  "$ROOT/../yolo1/bin/python" -I -B benchmark_api.py --live --concurrency 1,2,4 --repeats 1
