#pragma once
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
