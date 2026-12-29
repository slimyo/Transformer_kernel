#pragma once
// [M2 5070 Ti] 小网格首尾配对与分段归并，GQA 按 stride 直读。 B1 4K 因果 BF16 D64，v1 → v2。
// [M2 5070 Ti] 前向 77.456 → 53.680 μs，融合前反向 273.952 → 205.344 μs，耗时降幅 +25.04%。
// [M2 5070 Ti] dKV 寄存器 228 → 229，dQ long scoreboard 1.7% → 0.86%，本版 local 读写均 0。否决 D256 完全展开，插入 warp 同步仍 spill。 D256 16/2 4K 前向 1991.728 μs。 详见 ../../EVOLUTION.md。
// v2 GQA ABI。q/k/v 可以有各自的 batch、token、head 跨度，均以标量为单位。
// Packed 时 batch 维被前缀和替代。O 连续，L2 的外维顺序与 O 去掉 D 后完全相同。
#include <cuda_runtime_api.h>
#include <cstdint>
namespace fa_v2 {
struct View {
    void const* ptr;
    int64_t batch, row, head;
};
struct Wide {
    View q,k,v;
    void* out;
    float* l2;
    int const *cuq, *cuk;
    int batch, nq, nk, total_q, total_k, hq, hk, dim;
    bool causal, right, half;
};
cudaError_t prefill(Wide, cudaStream_t);
}
