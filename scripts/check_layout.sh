#!/usr/bin/env bash
# Host assertions only. No device, driver, Python or PyTorch is needed.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUTLASS_INC:?Set CUTLASS_INC to the directory containing cute/tensor.hpp}"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/layout"; rmdir "$tmp"' EXIT
nvcc -std=c++17 --expt-relaxed-constexpr -arch="sm_${ARCH:-120}" \
    -Isrc/flashattention -I"$CUTLASS_INC" tests/flash_layout.cu -o "$tmp/layout"
"$tmp/layout"
