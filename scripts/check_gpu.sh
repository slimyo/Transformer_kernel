#!/usr/bin/env bash
# Run from any directory. Python paths should refer to the active PyTorch environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHON="${PYTHON:-python3}" PYTHONDONTWRITEBYTECODE=1 MAX_JOBS="${MAX_JOBS:-2}"
if [[ -z "${CUTLASS_INC:-}" ]]; then
  CUTLASS_INC=$("$PYTHON" -c 'import importlib.util as u, pathlib as p
s=u.find_spec("flashinfer")
print(p.Path(s.origin).parent/"data/cutlass/include" if s else "")')
  export CUTLASS_INC
fi

# PyTorch C++ extensions use torch's CUDA major. Some environments ship nvcc in a separate Python package.
torch_toolchain() {
  local bundled
  bundled=$("$PYTHON" -c 'import torch,pathlib
print(pathlib.Path(torch.__file__).resolve().parents[1]/"nvidia"/("cu"+torch.version.cuda.split(".")[0]))')
  if [[ -n "${TORCH_CUDA_HOME:-}" ]]; then
    export CUDA_HOME="$TORCH_CUDA_HOME"
  elif [[ -x "$bundled/bin/nvcc" ]]; then
    export CUDA_HOME="$bundled"
  fi
  if [[ -n "${CUDA_HOME:-}" ]]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
  nvcc --version
}
check_flash() {
  bash scripts/build.sh
  "$PYTHON" -B tests/flash_check.py
  "$PYTHON" -B tests/flash_api.py
  "$PYTHON" -B tests/check_tiles.py
}
check_decode() {
  (torch_toolchain; cd src/flashdecoding; "$PYTHON" -B setup.py build_ext --inplace)
  "$PYTHON" -B tests/decode_inputs.py
  "$PYTHON" -B tests/decode_check.py
}
check_fused() {
  (torch_toolchain; cd src/fused_ops; "$PYTHON" -B setup.py build_ext --inplace)
  "$PYTHON" -B bench/rms/correctness.py --impl custom
  "$PYTHON" -B bench/rope/correctness.py --impl custom
}
case "${1:-all}" in
  flash) check_flash;;
  decode) check_decode;;
  fused) check_fused;;
  all) check_flash; check_decode; check_fused;;
  *) echo "usage: bash scripts/check_gpu.sh [flash|decode|fused|all]" >&2; exit 2;;
esac
