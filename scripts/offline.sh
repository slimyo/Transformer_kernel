#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Source trees, generated reports and archived evidence must be usable without torch.
for op in flashattention flashdecoding fused_ops; do
  test -s "src/$op/EVOLUTION.md"
done
for f in scripts/*.sh practice/run.sh; do bash -n "$f"; done
exec "${PYTHON:-python3}" -I -S -B tests/offline.py
