#!/usr/bin/env bash
set -euo pipefail

stage_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname -- "$stage_dir")"
python_bin="$project_dir/yolo1/bin/python"
if [[ ! -x "$python_bin" ]]; then
    printf '找不到可执行的 yolo1 Python：%s\n' "$python_bin" >&2
    exit 1
fi
# The environment has been moved under rsi-yolo. Use its explicit interpreter,
# not an old pip/yolo shebang or a base/foreign environment on PATH.
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
exec "$python_bin" -I -B -u "$stage_dir/run_baseline.py" "$@"
