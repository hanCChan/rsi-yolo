#!/bin/bash
set -euo pipefail
if [[ "${RSI_ENABLE_LEGACY_WORKFLOWS:-0}" != "1" ]]; then
  printf '%s\n' "DM expert workflow is retired. Use run_traffic_continuous.py; historical source is retained for shared tool imports." >&2
  exit 2
fi
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export RSI_DUCC_USERNAME="${RSI_DUCC_USERNAME:-hanchengcheng01}"
mode="${1:-status}"
shift || true
mkdir -p dm-rsi/logs
run_py() {
  env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
    "$ROOT/../yolo1/bin/python" -I -B dm_rsi.py "$@"
}
case "$mode" in
  run|learn)
    log="dm-rsi/logs/${mode}-$(date +%Y%m%d_%H%M%S).log"
    setsid nohup bash -c 'exec "$@"' _ \
      env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
      "$ROOT/../yolo1/bin/python" -I -B dm_rsi.py "$mode" "$@" >"$log" 2>&1 &
    echo $! >"$log.pid"
    echo "started mode=$mode pid=$(cat "$log.pid") log=$log"
    ;;
  promote|plan|audit|status|compare|reselect|recover-knowledge|continue)
    run_py "$mode" "$@"
    ;;
  *)
    echo "usage: $0 {run|promote|plan|learn|audit|compare|reselect|recover-knowledge|continue|status} [args]" >&2
    exit 2
    ;;
esac
