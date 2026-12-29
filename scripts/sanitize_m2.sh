#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?new log directory}
mkdir "$out"
for tool in memcheck racecheck synccheck; do
    log="$out/$tool.log"
    # 以命名空间覆盖前处理、主循环、归并和 GQA。v2 大网格会调用 v1。
    compute-sanitizer --tool "$tool" --error-exitcode 1 --kernel-name-base demangled \
        --kernel-name kns=fa_v1 --kernel-name kns=fa_v2 \
        "${PYTHON:-python3}" -B tests/attention_m2.py --quick > "$log" 2>&1 || {
        tail -35 "$log"
        exit 1
    }
    grep -q '^PASS FA M2' "$log"
    grep -Eq '0 hazards displayed \(0 errors, 0 warnings\)|ERROR SUMMARY: 0 errors' "$log"
    if grep -Ei 'No kernels|no target|no matching|did not match|not run' "$log"; then exit 1; fi
    echo "PASS $tool"
done
