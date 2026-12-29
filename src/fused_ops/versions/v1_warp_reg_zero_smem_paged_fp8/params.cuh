#pragma once
// Qwen4 前处理 v1。每头只读一次激活，Q 与 Gate 分离，KV 落到扁平物理槽。
// GPU 仅接收元数据和现有缓冲地址。与 v0 的资源及计时对照见 ../../EVOLUTION.md。
// sm_120 Qwen4 对齐路径实测，BF16 / FP8 池各用 32 / 36 个寄存器，静态和动态共享内存均为 0 B。 详见 doc/M3.md。
#include <cuda_runtime.h>
#include <cstdint>

namespace prep_v1 {
struct Index {
    const void* p;
    bool wide;
    __device__ int64_t operator()(int64_t i) const {
        return wide ? static_cast<const int64_t*>(p)[i] : static_cast<const int*>(p)[i];
    }
};
struct Row {
    const void* p;
    int64_t stride;                         // 单位为激活元素，三个源的同行跨度互相独立
};
struct Params {
    Row x,k,v;
    const void *wq,*wk,*table;
    Index pos,loc;
    void *q,*gate,*kp,*vp;
    int64_t n,max_pos,capacity;
    uint64_t axes;
    int hq,hk,table_kind;
    float eps,shift,ks,vs;
    bool gate_in,multi,round_norm,fp32_weight,fp8;
};
// 教学分解独立持有中间张量，正式 _out 路径完全不需要这些缓冲。
struct Steps { void *q,*k,*v,*rotated; float *nq,*nk; uint8_t *k8,*v8; };
void naive(Params,Steps,bool,int,cudaStream_t);
void launch(Params p, bool half, int d, cudaStream_t s);
void write_cache(Params p, bool half, int d, cudaStream_t s);
} // namespace prep_v1
