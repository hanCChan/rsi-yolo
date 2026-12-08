#!/bin/bash
set -euo pipefail
if [[ "${RSI_ENABLE_LEGACY_WORKFLOWS:-0}" != "1" ]]; then
  printf '%s\n' "Historical Pilot/full13356 validation is retired; use only the current research/validation contracts." >&2
  exit 2
fi
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
split="${1:-all}"
log="pilot-01/validation/run-${split}-$(date +%Y%m%d_%H%M%S).log"
mkdir -p pilot-01/validation
if pgrep -f 'run_stage1_validation.py' >/dev/null; then
  echo "another validation runner is active; refusing duplicate GPU job" >&2
  exit 3
fi
setsid nohup env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
  "$ROOT/../yolo1/bin/python" -I -B pilot-01/validation/run_stage1_validation.py \
  --split "$split" --cases W000,W003,W007 >"$log" 2>&1 &
echo $! >"$log.pid"
echo "started validation split=$split pid=$(cat "$log.pid") log=$log"
