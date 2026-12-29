#!/usr/bin/env bash
# 每个进程只检查项目核，避免把 FP32 参考的框架算子计入本算子报告。
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?usage: bash scripts/sanitize.sh NEW_DIRECTORY}
mkdir "$out"
for op in flash decode append; do
  case "$op" in
    flash) filters=(--kernel-name kns=flash_fwd --kernel-name kns=flash_grad --kernel-name kns=row_delta)
           target=(tests/ops_check.py flash);;
    decode) filters=(--kernel-name kns=flash_decoding_)
            target=(tests/ops_check.py decode);;
    append) filters=(--kernel-name kns=append_kernel)
            target=(tests/fused_check.py --quick);;
  esac
  for tool in memcheck racecheck synccheck; do
    log="$out/${op}_$tool.log"
    compute-sanitizer --tool "$tool" --error-exitcode 1 "${filters[@]}" \
      "${PYTHON:-python3}" -B "${target[@]}" >"$log" 2>&1 || { tail -20 "$log"; exit 1; }
    grep -q '^PASS ' "$log"
    grep -Eq '0 hazards displayed \(0 errors, 0 warnings\)|ERROR SUMMARY: 0 errors' "$log"
    echo "PASS $op $tool"
  done
done
