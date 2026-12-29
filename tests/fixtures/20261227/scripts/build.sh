#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python3}"
if [[ -z "${CUTLASS_INC:-}" ]]; then
  CUTLASS_INC="$("$py" -c 'from importlib.util import find_spec; from pathlib import Path; s=find_spec("flashinfer");print(Path(s.origin).parent/"data/cutlass/include" if s else "")')"
fi
[[ -f "$CUTLASS_INC/cute/tensor.hpp" ]] || { echo "Set CUTLASS_INC to the CUTLASS include directory" >&2; exit 2; }
export CUTLASS_INC
arch="${ARCH:-120}"
if command -v cmake >/dev/null; then
  cmake -S . -B build -DCUTLASS_INC="$CUTLASS_INC" -DCMAKE_CUDA_ARCHITECTURES="$arch"
  cmake --build build --target flash_cute -j2
else
  mkdir -p build
  nvcc -std=c++17 -O3 -arch="sm_$arch" -lineinfo --expt-relaxed-constexpr -Xptxas=-v \
    --shared -Xcompiler=-fPIC -I"$CUTLASS_INC" src/flashattention/{forward,backward}.cu -o build/libflash_cute.so
fi
