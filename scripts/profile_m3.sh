#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
kind=${1:?decode or prep}
tag=${2:?backend}
out=${3:?new csv path}
shift 3
[[ ! -e "$out" && ! -e "$out.log" ]] || exit 2
# 保留 profiler 窗口内的每一次发射，防止过滤命令掩盖额外的 fill/scale/copy。
counters=(
  gpu__time_duration.sum dram__bytes.sum
  dram__throughput.avg.pct_of_peak_sustained_elapsed
  sm__throughput.avg.pct_of_peak_sustained_elapsed
  sm__warps_active.avg.pct_of_peak_sustained_active
  launch__registers_per_thread launch__shared_mem_per_block_static launch__shared_mem_per_block_dynamic
  launch__grid_size launch__block_size
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
  l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum
  l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
  smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct
  smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
  smsp__warp_issue_stalled_barrier_per_warp_active.pct
)
ncu --profile-from-start off --csv --page raw --print-units base --metrics "$(IFS=,; echo "${counters[*]}")" \
  "${PYTHON:-python3}" -B bench/m3/run.py "$kind" --mode profile --profile "$tag" "$@" > "$out" 2>"$out.log" || { tail -25 "$out.log"; exit 1; }
grep -q 'PROFILE_PASS' "$out.log"
grep -Eq 'Kernel Name' "$out"
echo "PASS profile $kind $tag"
