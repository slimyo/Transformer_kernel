#pragma once
// [M2 5070 Ti] 分组 K/V 和三次融合反向，替换运行期 Config。 B1 4K 因果 BF16 D64，v0 → v1。
// [M2 5070 Ti] 前向 103.216 → 77.456 μs，融合前反向 387.440 → 273.952 μs，耗时降幅 +29.29%。
// [M2 5070 Ti] dKV 寄存器 249 → 228，dQ long scoreboard 7.70% → 1.7%，本版 local 读写均 0。否决只把 dQ 缓冲扩到三组，等待未过门槛。 详见 ../../EVOLUTION.md。
// v1 的三维 ABI。Q/O/dO/dQ 为 [B,Nq,64]，K/V/dK/dV 为 [B,Nk,64] BF16。
// FP32 L2、delta 各 [B,Nq]。v2 在同一张量契约上加分块调度和独立的宽头入口。
#include <cuda_runtime_api.h>
#include <cutlass/bfloat16.h>

namespace fa_v1 {
using BF = cutlass::bfloat16_t;
struct Inputs {
    BF const *q, *k, *v;
    BF* o;
    float* l2;
    int b, nq, nk;
};
struct Grad {
    BF const* go;
    BF *dq, *dk, *dv;
    float *delta, *dqacc;
};
cudaError_t forward(Inputs, bool causal, cudaStream_t);
cudaError_t preprocess(Inputs, Grad, cudaStream_t);
cudaError_t backward(Inputs, Grad, bool causal, cudaStream_t);
}
