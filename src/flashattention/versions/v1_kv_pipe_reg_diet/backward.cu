// [M2 5070 Ti] 分组 K/V 和三次融合反向，替换运行期 Config。 B1 4K 因果 BF16 D64，v0 → v1。
// [M2 5070 Ti] 前向 103.216 → 77.456 μs，融合前反向 387.440 → 273.952 μs，耗时降幅 +29.29%。
// [M2 5070 Ti] dKV 寄存器 249 → 228，dQ long scoreboard 7.70% → 1.7%，本版 local 读写均 0。否决只把 dQ 缓冲扩到三组，等待未过门槛。 详见 ../../EVOLUTION.md。
// D64 BF16，FP32 delta 与 dQacc。v1 合并 delta/清零，原子前完成缩放，向量化转写。
// v0 融合反向的五次发射降到三次。寄存器、冲突和反例见 ../../EVOLUTION.md。
#include "grad.cuh"
namespace fa_v1 {
// ================= 每个 warp 一行，低 16 个 lane 各清零四个连续元素 =================
template<bool Fused>
__global__ __launch_bounds__(128,4) void flash_bwd_preprocess(Inputs a, Grad g) {
    int i=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x&31;
    if (i>=a.nq) return;
    size_t row=size_t(blockIdx.y)*a.nq+i;
    if constexpr (Fused) {
        if (lane<16) reinterpret_cast<float4*>(g.dqacc+row*D)[lane]=make_float4(0,0,0,0);
    }
    // (1) dot(O,dO) 用 lane、lane+32 两列。xor 依次翻转 lane 的 bit[4..0]。
    size_t x=row*D+lane;
    float sum=float(a.o[x])*float(g.go[x])+float(a.o[x+32])*float(g.go[x+32]);
    CUTE_UNROLL
    for (int d=16; d; d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    if (!lane) g.delta[row]=sum;
}

// ================= (2) 固定左操作数与梯度共享同一分区，细节见 grad.cuh =================
template<bool KV, bool Fused, bool Causal>
__global__ __launch_bounds__(128,2) void flash_grad(Inputs a, Grad g,
        const __grid_constant__ Transfer<KV> maps) {
    __shared__ __align__(1024) BF sm[(Fused?6:4)*M*D];
    extern __shared__ __align__(16) float stats[];   // KV 另需两组统计量，1 KiB 动态区避开 48 KiB 静态上限
    int block=blockIdx.x;
    int first=KV && Causal ? block : 0;
    int end=KV ? a.nq : (Causal ? min(a.nk,(block+1)*M) : a.nk);
    grad_scan<KV,Fused,Causal>(a,g,sm,stats,block,first,(end+N-1)/N,maps,
        [&](auto const& grad, auto const& dv) {
            if constexpr (KV) {
                store(g.dk,blockIdx.y,a.nk,block,grad);
                store(g.dv,blockIdx.y,a.nk,block,dv);
            } else store(g.dq,blockIdx.y,a.nq,block,grad);
        });
}

// ================= (3) 每线程两个 128-bit 读和一个 128-bit 写，完全覆盖 64 列 =================
__global__ __launch_bounds__(128,4) void flash_bwd_postprocess(Inputs a, Grad g) {
    int i=blockIdx.x*16+threadIdx.x/8;
    if (i>=a.nq) return;
    size_t group=(size_t(blockIdx.y)*a.nq+i)*8+(threadIdx.x&7);
    auto src=reinterpret_cast<float4 const*>(g.dqacc)+2*group;
    float4 u=src[0],v=src[1];
    alignas(16) BF data[8]={BF(u.x),BF(u.y),BF(u.z),BF(u.w),BF(v.x),BF(v.y),BF(v.z),BF(v.w)};
    reinterpret_cast<uint4*>(g.dq)[group]=*reinterpret_cast<uint4*>(data);
}

cudaError_t preprocess(Inputs a, Grad g, cudaStream_t s) {
    dim3 grid((a.nq+3)/4,a.b);
    if (g.dqacc) flash_bwd_preprocess<true><<<grid,Threads,0,s>>>(a,g);
    else flash_bwd_preprocess<false><<<grid,Threads,0,s>>>(a,g);
    return cudaGetLastError();
}
template<bool Causal>
cudaError_t launch(Inputs a, Grad g, cudaStream_t s) {
    if (auto rc=preprocess(a,g,s)) return rc;
    dim3 qgrid((a.nq+63)/64,a.b), kgrid((a.nk+63)/64,a.b);
    if (g.dqacc) {
        if (auto rc=cudaFuncSetAttribute(flash_grad<true,true,Causal>,
                  cudaFuncAttributeMaxDynamicSharedMemorySize,1024)) return rc;
        flash_grad<true,true,Causal><<<kgrid,Threads,1024,s>>>(a,g,{});
        if (auto rc=cudaGetLastError()) return rc;
        flash_bwd_postprocess<<<dim3((a.nq+15)/16,a.b),Threads,0,s>>>(a,g);
    } else {
        flash_grad<true,false,Causal><<<kgrid,Threads,1024,s>>>(a,g,{});
        if (auto rc=cudaGetLastError()) return rc;
        Maps maps{};
        if (auto rc=encode(a,g,maps)) return rc;
        flash_grad<false,false,Causal><<<qgrid,Threads,16,s>>>(a,g,maps);
    }
    return cudaGetLastError();
}
cudaError_t backward(Inputs a, Grad g, bool causal, cudaStream_t s) {
    return causal ? launch<true>(a,g,s) : launch<false>(a,g,s);
}
} // namespace fa_v1
