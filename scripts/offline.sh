#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for f in scripts/*.sh practice/run.sh; do bash -n "$f"; done
exec "${PYTHON:-python3}" -I -S -B tests/offline.py
