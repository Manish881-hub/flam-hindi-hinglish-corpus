#!/usr/bin/env bash
# Offline curation pipeline. Usage: ./run.sh <raw_dir> <out_dir>
set -euo pipefail
cd "$(dirname "$0")"
RAW="$1"; OUT="$2"
mkdir -p "$OUT"
exec .venv/bin/python src/pipeline.py "$RAW" "$OUT"
