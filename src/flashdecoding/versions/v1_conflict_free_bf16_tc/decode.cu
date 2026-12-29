// v1 以每 warp 16 个 token 进入 MMA，D256 同型减半 warp 数以保持 32 KiB 数据区。
// GQA 超过 8 时启用第二个 A 行片段。FP8 页池用 FP16 QK 和 PV。见 ../../EVOLUTION.md。
// sm_120 单 warp D128 主核，v1 的 BF16 / FP8 池各用 160 / 180 个寄存器，v2 整块特化为 182 / 200，均为 0 B spill。 详见 doc/M3.md。
#include "scan.cuh"
namespace fd {
template<int D,int Rows>
cudaError_t precision(Params p,cudaStream_t s) {
    constexpr int W=D==128?(Rows==1?1:4):2;
    if (p.fp8) return start<D,true,false,Rows,W>(p,s);
    if (p.half) return start<D,false,false,Rows,W>(p,s);
    return start<D,false,true,Rows,W>(p,s);
}
cudaError_t run_v1(Params p,cudaStream_t s) {
    bool wide=p.group*p.m>8;
    if (p.d==128) return wide?precision<128,2>(p,s):precision<128,1>(p,s);
    return wide?precision<256,2>(p,s):precision<256,1>(p,s);
}
}
