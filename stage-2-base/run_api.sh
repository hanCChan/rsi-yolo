#!/usr/bin/env bash
set -euo pipefail
stage_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname -- "$stage_dir")"
python_bin="$project_dir/yolo1/bin/python"
if [[ ! -x "$python_bin" ]]; then
    printf '找不到项目 yolo1 Python：%s\n' "$python_bin" >&2
    exit 1
fi
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
umask 077
exec "$python_bin" -I -B -u "$stage_dir/run_api.py" "$@"
