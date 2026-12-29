#pragma once
// 分页解码 v1/v2 共用的只含指针和数值的启动参数。所有 stride 在连续 NHD 契约下可推导。
// FP8 按 K/V 两个张量分别反量化。临时结果的最后一维始终为连续 D。见 ../../EVOLUTION.md。
// sm_120 单 warp D128 主核，v1 的 BF16 / FP8 池各用 160 / 180 个寄存器，v2 整块特化为 182 / 200，均为 0 B spill。 详见 doc/M3.md。
#include <cuda_runtime.h>
#include <cstdint>

namespace fd {
struct Params {
    const void *q,*k,*v;
    const int *table,*lens;
    void* out;
    float *po,*lse;
    int b,m,h,hk,group,d,ps,cols,pages,splits;
    float scale,ks,vs;
    bool half,fp8,dynamic;
};
cudaError_t run_v1(Params,cudaStream_t);
cudaError_t run_v2(Params,int,cudaStream_t);
cudaError_t merge(Params,int,cudaStream_t);
}
