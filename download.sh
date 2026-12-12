#!/usr/bin/env bash
# Download all raw data. Network required for this script only; run.sh is offline.
#
# Prefers .venv/bin/python, falls back to $PYTHON or python3 so a fresh clone
# works in the reviewer's own environment (deps in requirements.txt).
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
else
    PY="${PYTHON:-python3}"
fi

mkdir -p raw
# Sources (see src/download.py and raw/SOURCES.json for URLs, licenses,
# sha256):
#   ai4bharat/sangraha            Hindi Devanagari       CC-BY-4.0
#   rvv-karma/English-Hinglish    Hinglish               Apache-2.0
#   festvox/cmu_hinglish_dog      conversational Hinglish CC-BY-SA-3.0
exec "$PY" src/download.py
