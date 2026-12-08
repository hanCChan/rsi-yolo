#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
exec /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/yolo1/bin/python -I -B -u \
    /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/run_wsp.py "$@"
