#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
id="${1:-00}"
[[ "$id" =~ ^0[0-8]$ ]] || { echo "usage: bash run.sh 00..08 [--reference]"; exit 2; }
files=(tasks/p"$id"_*.cu)
name="$(basename "${files[0]}" .cu)"
if [[ -z "${ARCH:-}" ]]; then
  ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sed -n '1s/\.//p' || true)"
fi
if command -v cmake >/dev/null; then
  cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="${ARCH:-80}"
  cmake --build build --target "$name" -j2
else
  mkdir -p build
  nvcc -std=c++17 -arch="sm_${ARCH:-80}" -O3 -lineinfo -I. "${files[0]}" -o "./build/$name"
fi
exec "./build/$name" "${@:2}"
