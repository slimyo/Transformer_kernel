#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?new log directory}
mkdir "$out"
for tool in memcheck racecheck synccheck; do
    log="$out/$tool.log"
    # 按命名空间覆盖两个阶段、前处理与拆分教学核。
    compute-sanitizer --tool "$tool" --error-exitcode 1 --demangle full \
        --kernel-name kns=fd --kernel-name kns=prep_v1 --kernel-name kns=learn_fd --kernel-name kns=learn_prep \
        "${PYTHON:-python3}" -B tests/m3_check.py quick > "$log" 2>&1 || {
        tail -35 "$log"
        exit 1
    }
    grep -q '^PASS M3 quick' "$log"
    grep -Eq '0 hazards displayed \(0 errors, 0 warnings\)|ERROR SUMMARY: 0 errors' "$log"
    if grep -Ei 'No kernels|no target|no matching|did not match|not run' "$log"; then exit 1; fi
    echo "PASS $tool"
done
