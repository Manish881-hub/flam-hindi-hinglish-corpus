#!/usr/bin/env bash
# Offline curation pipeline. Usage: ./run.sh <raw_dir> <out_dir> [--text-column NAME]
#
# Works with or without a local virtualenv: prefers .venv/bin/python, falls
# back to $PYTHON or python3 so a fresh clone runs in the reviewer's own
# environment (deps listed in requirements.txt).
#
# Kill/restart-safe: if a previous run was interrupted (ledger exists but no
# manifest), the torn artifacts are repaired automatically before resuming,
# so a plain kill-and-restart produces the same output as an uninterrupted
# run with no duplicated rows.
set -euo pipefail
cd "$(dirname "$0")"

if [ "$#" -lt 2 ]; then
    echo "usage: ./run.sh <raw_dir> <out_dir> [--text-column NAME]" >&2
    exit 2
fi
RAW="$1"; OUT="$2"; shift 2

if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
else
    PY="${PYTHON:-python3}"
    if ! command -v "$PY" >/dev/null 2>&1; then
        echo "error: no python found. Create a venv and install deps:" >&2
        echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
        exit 1
    fi
    if ! "$PY" -c "import numpy, pyarrow" >/dev/null 2>&1; then
        echo "error: missing dependencies for $PY. Install them:" >&2
        echo "  $PY -m pip install -r requirements.txt" >&2
        exit 1
    fi
fi

mkdir -p "$OUT"

# Auto-repair an interrupted run. Idempotent, and a no-op on a clean dir.
if [ -f "$OUT/ledger.jsonl" ] && [ ! -f "$OUT/manifest.json" ]; then
    echo "run.sh: incomplete run detected in $OUT - repairing before resume"
    "$PY" src/repair.py "$OUT"
fi

exec "$PY" src/pipeline.py "$RAW" "$OUT" "$@"
