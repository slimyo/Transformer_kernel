#pragma once
// Split-KV 从每请求固定 S 个 CTA 演进到按当前长度分配同一批 B*S 个槽。
// 在设备端重建前缀和，避免 host .item()。重放时 lens 可变。对照见 ../../EVOLUTION.md。
// sm_120 D256、组内 8 头单查询的整块特化实测，BF16 / FP8 池各用 214 / 240 个寄存器，0 B spill。 详见 doc/M3.md。
#include "../v1_conflict_free_bf16_tc/api.cuh"
namespace fd {
struct Interval { int b,first,count; };
constexpr unsigned full=0xffffffffu;

// ================= 一个 warp 的前 32 个请求各占一条 lane =================
template<bool Inverse>
__device__ __forceinline__ Interval schedule(Params const& p,int task,int tile) {
    int b=Inverse ? task : task/p.splits;
    auto length=[&](int i) { return max(0,min(p.lens[i],p.cols*p.ps)); };
    if (!p.dynamic || p.b==1 || p.b>32 || p.splits==1) {
        int n=(length(b)+tile-1)/tile;
        return {b,b*p.splits,min(p.splits,max(n,1))};
    }
    int lane=threadIdx.x&31;
    // (1) 每个请求先拿 1 段。剩余需求只计算 ceil(L/tile)-1，空请求也有定义好的零输出。
    int w=lane<p.b ? max(0,(length(lane)+tile-1)/tile-1) : 0;
    int sum=w;
    #pragma unroll
    for (int d=1;d<=16;d*=2) {
        int other=__shfl_up_sync(full,sum,d);
        if (lane>=d) sum+=other;
    }
    int total=__shfl_sync(full,sum,31);
    // (2) 对累积量取整，差分后不会重复分段。下标总数不超过 B*S。
    int spare=min(total,p.b*(p.splits-1));
    int end=lane+1+int(int64_t(spare)*sum/max(1,total));
    int prev=__shfl_up_sync(full,end,1);
    int begin=lane?prev:0;
    if constexpr (!Inverse) {
        unsigned mask=__ballot_sync(full,lane<p.b && task<end);
        if (!mask) return {0,0,0};
        b=__ffs(mask)-1;
    }
    // (3) Stage 1 从任务号定位 b，Stage 2 从 b 恢复同一段区间，不读无效临时槽。
    return {b,__shfl_sync(full,begin,b),__shfl_sync(full,end-begin,b)};
}
}
