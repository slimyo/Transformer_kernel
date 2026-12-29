#!/usr/bin/env bash
# setup.py 与源码树的构建共用这里的工具链选择。ARCH 接受 120 或 '80;89;90;120'。
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python3}"
if [[ -z "${CUTLASS_INC:-}" ]]; then
  CUTLASS_INC=$("$py" -c 'import importlib.util as u, pathlib as p
s=u.find_spec("flashinfer")
print(p.Path(s.origin).parent/"data/cutlass/include" if s else "")')
fi
export CUTLASS_INC
bundled=$("$py" -c 'import torch,pathlib
print(pathlib.Path(torch.__file__).resolve().parents[1]/"nvidia"/("cu"+torch.version.cuda.split(".")[0]))')
if [[ -n "${TORCH_CUDA_HOME:-}" ]]; then
  export CUDA_HOME="$TORCH_CUDA_HOME"
elif [[ -z "${CUDA_HOME:-}" && -x "$bundled/bin/nvcc" ]]; then
  export CUDA_HOME="$bundled"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
  export PATH="$CUDA_HOME/bin:$PATH" LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
fi
nvcc --version
build="${TK_BUILD_DIR:-build}"
arch=()
if [[ -n "${ARCH:-}" ]]; then arch=(-DCMAKE_CUDA_ARCHITECTURES="$ARCH"); fi
cmake -S . -B "$build" -DPython3_EXECUTABLE="$(command -v "$py")" \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCUTLASS_INC="$CUTLASS_INC" "${arch[@]}"
cmake --build "$build" --target flash_cute -j "${MAX_JOBS:-2}"
