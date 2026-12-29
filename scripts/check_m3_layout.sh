#!/usr/bin/env bash
# 只运行主机断言，打印真实 partition_D 的嵌套形状。
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUTLASS_INC:?set CUTLASS_INC to the folder containing cute/tensor.hpp}"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/layout"; rmdir "$tmp"' EXIT
nvcc -std=c++20 --expt-relaxed-constexpr --extended-lambda -arch="sm_${ARCH:-120}" \
    -I. -I"$CUTLASS_INC" tests/m3_layout.cu -o "$tmp/layout"
"$tmp/layout"
