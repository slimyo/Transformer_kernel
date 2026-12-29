#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:?usage: bash scripts/profile.sh NEW.csv [flash|fused|decode|append]}"
[[ ! -e "$out" && ! -e "$out.log" ]] || { echo "Output exists" >&2; exit 2; }
extra=()
case "${2:-flash}" in
  append) target=bench/fused_ops/bench.py; kernels=(append_kernel);;
  fused) target=bench/flashattention.py; kernels=(flash_fwd flash_grad row_delta); extra=(--fused);;
  flash) target=bench/flashattention.py; kernels=(flash_fwd flash_grad row_delta);;
  decode) target=bench/flashdecoding/focus.py; kernels=(flash_decoding_stage1_d128 flash_decoding_fp8_stage1 flash_decoding_stage2);;
  *) echo "expected flash, fused, decode or append" >&2; exit 2;;
esac
counters=(
  gpu__time_duration.sum dram__bytes.sum
  dram__throughput.avg.pct_of_peak_sustained_elapsed
  sm__throughput.avg.pct_of_peak_sustained_elapsed
  sm__warps_active.avg.pct_of_peak_sustained_active
  launch__registers_per_thread launch__shared_mem_per_block_static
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
  "${PYTHON:-python3}" -B "$target" --profile "${extra[@]}" >"$out" 2>"$out.log" || { tail -20 "$out.log"; exit 1; }
grep -q 'PROFILE_PASS' "$out.log"
for kernel in "${kernels[@]}"; do grep -q "$kernel" "$out"; done
echo "Saved $out"
