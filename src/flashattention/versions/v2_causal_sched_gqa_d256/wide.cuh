#pragma once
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
