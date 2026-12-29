// [M2 5070 Ti] 小网格首尾配对与分段归并，GQA 按 stride 直读。 B1 4K 因果 BF16 D64，v1 → v2。
// [M2 5070 Ti] 前向 77.456 → 53.680 μs，融合前反向 273.952 → 205.344 μs，耗时降幅 +25.04%。
// [M2 5070 Ti] dKV 寄存器 228 → 229，dQ long scoreboard 1.7% → 0.86%，本版 local 读写均 0。否决 D256 完全展开，插入 warp 同步仍 spill。 D256 16/2 4K 前向 1991.728 μs。 详见 ../../EVOLUTION.md。
// v2 D64 BF16 因果小网格。v1 沿单轴独占所有扫描，v2 给对称的两行块分配 P 个 CTA。
// dQ 看前缀，dKV 看后缀，融合版仍然仅三次发射。开销与反例见 ../../EVOLUTION.md。
#include "schedule.cuh"
#include "../v1_kv_pipe_reg_diet/grad.cuh"
namespace fa_v2 {
using namespace fa;
// ================= (1) 沿用 v1 的 delta 与清零，(2) 只替换扫描范围和输出地址 =================
template<bool KV, bool Fused>
__global__ __launch_bounds__(128,2) void flash_grad_paired(Inputs a, Grad g, float* workspace,
        const __grid_constant__ fa_v1::Transfer<KV> maps) {
    __shared__ __align__(1024) BF sm[(Fused?6:4)*M*D];
    extern __shared__ __align__(16) float stats[];             // 当前和下一组 L2 / delta，各 2×64 FP32
    auto s=map<BwdParts,KV>(a.nq/M,blockIdx.x);
    size_t stride=size_t(a.b)*a.nq*D;
    auto dst=[&](int plane) {
        float* base=workspace+stride*(plane*(BwdParts-1)+s.index);
        auto t=global_tile(base,blockIdx.y,a.nq,s.block);
        return Mma<M>{}.get_slice(threadIdx.x).partition_C(t); // C ((2,2),1,8)
    };
    fa_v1::grad_scan<KV,Fused,true>(a,g,sm,stats,s.block,s.first,s.last,maps,
        [&](auto const& grad, auto const& dv) {
            copy(grad,dst(KV?0:2));
            if constexpr (KV) copy(dv,dst(1));
        });
}

// ================= (3) 一个 grid 直接完成 dQ、dK、dV 的归并与 BF16 量化 =================
template<bool Fused>
__global__ __launch_bounds__(128,4) void merge_grads(Inputs a, Grad g, float const* workspace) {
    int i=blockIdx.x*16+threadIdx.x/8, plane=blockIdx.z;
    size_t offset=((size_t(blockIdx.y)*a.nq+i)*D)+(threadIdx.x%8)*8;
    size_t stride=size_t(a.b)*a.nq*D;
    int w=plane==2 ? 1+i/M : (a.nq/M-i/M);
    int count=parts<BwdParts>(a.nq/M,w);
    // dQ 融合时所有分段通过向量原子完成了归约。其余输出只读本行实际提交过的段。
    bool atomic=Fused && plane==2;
    auto src=atomic ? g.dqacc : workspace+stride*plane*(BwdParts-1);
    float sum[8]={};
    CUTE_UNROLL
    for (int t=0; t<BwdParts-1; ++t) if (t<(atomic ? 1 : count)) {
        auto ptr=reinterpret_cast<float4 const*>(src+offset+t*stride);
        CUTE_UNROLL
        for (int h=0; h<2; ++h) {
            auto x=ptr[h];
            sum[h*4]+=x.x;
            sum[h*4+1]+=x.y;
            sum[h*4+2]+=x.z;
            sum[h*4+3]+=x.w;
        }
    }
    auto dst=plane==0 ? g.dk : (plane==1 ? g.dv : g.dq);
    alignas(16) BF pack[8];
    CUTE_UNROLL
    for (int k=0; k<8; ++k) pack[k]=BF(sum[k]);
    *reinterpret_cast<uint4*>(dst+offset)=*reinterpret_cast<uint4*>(pack);
}

cudaError_t backward(Inputs a, Grad g, float* workspace, cudaStream_t s) {
    if (auto rc=fa_v1::preprocess(a,g,s)) return rc;
    dim3 grid((a.nq/M)*BwdParts/2,a.b), merge(a.nq/16,a.b,3);
    if (g.dqacc) {
        if (auto rc=cudaFuncSetAttribute(flash_grad_paired<true,true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,1024)) return rc;
        flash_grad_paired<true,true><<<grid,128,1024,s>>>(a,g,workspace,{});
        if (auto rc=cudaGetLastError()) return rc;
        merge_grads<true><<<merge,128,0,s>>>(a,g,workspace);
    } else {
        flash_grad_paired<true,false><<<grid,128,1024,s>>>(a,g,workspace,{});
        if (auto rc=cudaGetLastError()) return rc;
        fa_v1::Maps maps{};
        if (auto rc=fa_v1::encode(a,g,maps)) return rc;
        flash_grad_paired<false,false><<<grid,128,16,s>>>(a,g,workspace,maps);
        if (auto rc=cudaGetLastError()) return rc;
        merge_grads<false><<<merge,128,0,s>>>(a,g,workspace);
    }
    return cudaGetLastError();
}
} // namespace fa_v2
