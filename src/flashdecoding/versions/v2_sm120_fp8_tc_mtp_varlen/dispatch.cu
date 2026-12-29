// v2 扩大 D256 FP8 到四个 warp，M=16 容纳 8 头 × 2 个草稿 token。
// 默认以通过 FP32 对拍的精度路径为准。另暴露两种原生 FP8 实验，见 ../../EVOLUTION.md。
// sm_120 D256、组内 8 头单查询的整块特化实测，BF16 / FP8 池各用 214 / 240 个寄存器，0 B spill。 详见 doc/M3.md。
#include "../v1_conflict_free_bf16_tc/scan.cuh"
namespace fd {
template<int D,int Rows>
cudaError_t fp8_v2(Params p,int policy,cudaStream_t s) {
    // 两种 k32 的选择发生在 host，不能在主机分支里用 __CUDA_ARCH__。
    // 在不支持 FP8 的设备上，外部 dispatcher 把 policy 归零。
    if (policy==1) return start<D,true,false,Rows,4,1>(p,s);
    if (policy==2) return start<D,true,false,Rows,4,2>(p,s);
    if constexpr (Rows==1 && D==256) return start<256,true,false,1,4,0,true>(p,s);
    if constexpr (D==128) return run_v1(p,s);
    else return start<256,true,false,Rows,4>(p,s);
}
cudaError_t run_v2(Params p,int policy,cudaStream_t s) {
    // sm_120 下特化后 BF16 / FP8 池分别占 182 / 200 个寄存器。尾波会随分段预算改变。
    // E47。D128 单 warp 同样把整页地址计算提出搬运循环，尾页继续逐行判定。
    if (p.d==128 && p.group*p.m<=8 && !policy) {
        if (p.fp8) return start<128,true,false,1,1,0,true>(p,s);
        if (!p.half) return start<128,false,true,1,1,0,true>(p,s);
    }
    // 单查询 D256 的整块把地址检查提到向量循环外。保留多查询原布局以限制寄存器。
    if (!p.fp8 && !p.half && p.d==256 && p.group*p.m<=8)
        return start<256,false,true,1,2,0,true>(p,s);
    if (!p.fp8) return run_v1(p,s);
    bool wide=p.group*p.m>8;
    if (p.d==128) return wide?fp8_v2<128,2>(p,policy,s):fp8_v2<128,1>(p,policy,s);
    return wide?fp8_v2<256,2>(p,policy,s):fp8_v2<256,1>(p,policy,s);
}
}
