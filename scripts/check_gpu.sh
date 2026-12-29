#!/usr/bin/env bash
# FA v0/v1/v2、解码与前处理共用 libflash_cute.so，旧 DSL 与 CuTe C ABI 的调用方式仍然可用。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHON="${PYTHON:-python3}" PYTHONDONTWRITEBYTECODE=1
mode="${1:-all}"
case "$mode" in flash|decode|fused|all) ;; *) echo "usage: bash scripts/check_gpu.sh [flash|decode|fused|all]" >&2; exit 2;; esac
bash scripts/build.sh
export FLASH_CUTE_LIB="$(cd "${TK_BUILD_DIR:-build}" && pwd)/libflash_cute.so"
if [[ "$mode" == flash || "$mode" == all ]]; then
  "$PYTHON" -B tests/ops_check.py flash
  "$PYTHON" -B tests/flash_check.py
  "$PYTHON" -B tests/flash_api.py
  "$PYTHON" -B tests/check_tiles.py
  "$PYTHON" -B tests/meta_fa.py
  "$PYTHON" -B tests/attention_m2.py
fi
if [[ "$mode" == decode || "$mode" == all ]]; then
  "$PYTHON" -B tests/ops_check.py decode
  "$PYTHON" -B tests/decode_inputs.py
  "$PYTHON" -B tests/decode_check.py
  "$PYTHON" -B tests/m3_meta.py
  "$PYTHON" -B tests/m3_check.py decode
fi
if [[ "$mode" == fused || "$mode" == all ]]; then
  "$PYTHON" -B tests/fused_check.py
  "$PYTHON" -B tests/m3_check.py fused
fi
if [[ "$mode" == all ]]; then
  options=()
  if [[ -z "${QWEN4_MODEL_PATH:-}" ]]; then options+=(--synthetic-weights); fi
  "$PYTHON" -B tests/qwen4_check.py "${options[@]}"
fi
