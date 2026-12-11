#!/usr/bin/env bash
# Download all raw data. Network required for this script only; run.sh is offline.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw
# resolve-urls: AI4Bharat Sangraha verified-hindi (CC-BY-4.0),
# diwank/hinglish-dump (MIT). See src/download.py for source records.
exec .venv/bin/python src/download.py
