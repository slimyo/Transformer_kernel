#pragma once
// D64 BF16 反向内循环。保留 FP32 的 L2、delta、dQacc 与 MMA 累加。
// v0 同时保留 P 和 dP 的 64 个 FP32，v1 只给它们一份 32 槽的 acc。
// v2 复用本文件，仅改变区间与归并。4K 资源和负例见 ../../EVOLUTION.md。
#include "api.cuh"
#include "../v0_e06_baseline/tiles.cuh"
namespace fa_v1 {
using namespace fa;

// ================= 融合梯度的所有权交换，K 固定，当前 Q/dO 两个槽读完后可合并 =================
template<class Acc, class Tile>
DEV void atomic_dq(Acc const& ds, Tile scratch, Tile sK, BF* pair_storage,
                   float* dq, size_t b, int nq, int qb) {
    // (1) dSᵀ 的行归 key warp。先按 C 写，再以转置视图和 ldmatrix.trans 交给 query warp。
    auto thr=Mma<64>{}.get_slice(threadIdx.x);
    copy(ds,thr.partition_C(scratch));
    __syncthreads();                            // 发布跨 warp 的 dS，同时等所有 warp 读完 Q、dO
    auto rDS=load_left(transpose_view(scratch),LdAT{}); // A ((2,2,2),1,4)
    auto part=accumulator();                    // C ((2,2),1,8)，每线程 16 个连续列对
    mma_step(part,rDS,transpose_view(sK),LdBT{});
    // (2) 一对 8 KiB 的 Q、dO 槽正好容纳 64×64 FP32。bit[1:4) ^= bit[6:9)，
    // 同行的 float2 不拆开。先并入 1/sqrt(64)，从而取消最终单独的缩放发射。
    auto layout=composition(Swizzle<3,1,5>{},Layout<Block<64>,Stride<_64,_1>>{});
    auto s=make_tensor(make_smem_ptr(reinterpret_cast<float*>(pair_storage)),layout);
    CUTE_UNROLL
    for (int x=0; x<size(part); ++x) part(x)*=scale;
    copy(part,thr.partition_C(s));
    __syncthreads();                            // C 片段全部发布，同时确认没有 warp 仍在读取 dS
    // (3) 一个 warp 写整行，lane t 负责 [2t,2t+1]。SM90+ 向量原子逐分量保证原子性。
    CUTE_UNROLL
    for (int r=0; r<64; r+=4) {
        int row=r+threadIdx.x/32, col=(threadIdx.x&31)*2;
        int i=qb*M+row;
        if (i<nq) {
            auto* dst=dq+(b*nq+i)*D+col;
            float2 x=make_float2(s(row,col),s(row,col+1));
#if __CUDA_ARCH__ >= 900
            atomicAdd(reinterpret_cast<float2*>(dst),x);
#else
            atomicAdd(dst,x.x);
            atomicAdd(dst+1,x.y);
#endif
        }
    }
}

// ================= 一份固定左操作数 + 一对可预取的右操作数 =================
template<bool KV, bool Fused, bool Causal, class Finish>
DEV void grad_scan(Inputs a, Grad g, BF* sm, float* stats, int block,
                   int first, int last, Finish finish) {
    static_assert(!Fused || KV);
    size_t b=blockIdx.y;
    int own=KV ? a.nk : a.nq, other=KV ? a.nq : a.nk;
    int base=block*M;
    auto tile=[&](int i) { return shared_tile(sm+i*M*D); };
    auto coord=coordinates(threadIdx.x);
    auto left=tile(0), right=tile(1);
    auto slot=[&](int j) {
        // dQ 的第一、第二次预取落到槽对 1、2。Q/dO 装入寄存器后才回绕到槽对 0。
        if constexpr (!KV) return 2*((j-first+1)%3);
        return (Fused ? 2 : 0) + 2*(j&1);
    };
    auto l2=a.l2+b*a.nq;
    auto delta=g.delta+b*a.nq;
    // ================= 序言。dQ 固定 Q/dO，dKV 固定 K/V，均常驻 A 片段 =================
    stage(global_tile(KV?a.k:a.q,b,own,block),left,own-base);
    if constexpr (!KV) cp_async_fence();        // Q 独立先行，允许先装载 rQ
    stage(global_tile(KV?a.v:g.go,b,own,block),right,own-base);
    cp_async_fence();
    float row_l[2], row_d[2];
    if constexpr (!KV) {
        CUTE_UNROLL
        for (int h=0; h<2; ++h) {
            int row=base+get<0>(coord(make_coord(0,h),0,0));
            row_l[h]=row<a.nq ? l2[row] : 0.f;
            row_d[h]=row<a.nq ? delta[row] : 0.f;
        }
    }
    auto fetch=[&](int j) {
        if (j<last) stage(global_tile(KV?a.q:a.k,b,other,j),tile(slot(j)),other-j*N);
        if (j<last) stage(global_tile(KV?g.go:a.v,b,other,j),tile(slot(j)+1),other-j*N);
        if constexpr (KV) {
            // 当前扫描轴是 query。每线程运一个 4 B 统计量，与 Q/dO 同组，不在 MMA 后等全局读。
            int t=threadIdx.x, i=j*N+(t&63);
            auto* src=t<64 ? l2 : delta;
            SM80_CP_ASYNC_CACHEALWAYS_ZFILL<float>::copy(src[i<a.nq?i:0],
                        stats[(j&1)*128+t],i<a.nq);
        }
        cp_async_fence();
    };
    if constexpr (!KV) {
        fetch(first);
        cp_async_wait<2>();                     // 只等 Q，dO 和 K0/V0 仍可在途
    } else cp_async_wait<0>();                 // dKV 保持原有固定 K/V 的等待顺序
    __syncthreads();                            // Q 或 K/V 可见，同时固定槽在读前不被覆盖
    auto rX=load_left(left);                    // A ((2,2,2),1,4)
    if constexpr (!KV) {
        fetch(first+1);
        cp_async_wait<2>();                     // dO 已到达，K0/V0 和 K1/V1 在途
        __syncthreads();                        // 所有 warp 读完 Q 且可安全消费 dO
    }
    auto rY=load_left(right);                   // A ((2,2,2),1,4)
    __syncthreads();                            // 确认所有 A 已常驻，释放 V 或两块初始缓冲供覆盖

    auto grad=accumulator(), dv=accumulator();   // C ((2,2),1,8)，dQ 分支的 dv 在编译期消失
    if constexpr (KV) if (first<last) fetch(first);
    for (int j=first; j<last; ++j) {
        cp_async_wait<KV ? 0 : 1>();            // dQ 只等当前 K/V，保留下一组在途
        __syncthreads();                        // 发布当前槽，并保证旧的 float2 合并读完成后才覆盖它
        if constexpr (KV) { if (j+1<last) fetch(j+1); }
        else fetch(j+2);                        // 空组也提交，wait<1> 的编号不随尾块改变
        auto sx=tile(slot(j)), sy=tile(slot(j)+1);
        auto acc=accumulator();
        // (1) 先重算 S。KV 的 (row,col) 是 (key,query)，dQ 则是 (query,key)。
        mma_step(acc,rX,sx,LdB{});
        CUTE_UNROLL
        for (int x=0; x<size(acc); ++x) {
            int r=base+get<0>(coord(x)), c=j*N+get<1>(coord(x));
            int i=KV?c:r, key=KV?r:c;
            float z=KV ? stats[(j&1)*128+get<1>(coord(x))] : row_l[(x>>1)&1];
            bool valid=i<a.nq && key<a.nk && (!Causal || key<=i);
            acc(x)=valid ? exp2f(acc(x)*scale2-z) : 0.f;
        }
        // (2) C → A：n=2*kb+kh。线性槽号 e+2*h+4*kh+8*kb 不变，rP 只占 16 个寄存器。
        auto rp=as_left(acc);                   // A ((2,2,2),1,4)
        if constexpr (KV) mma_step(dv,rp,transpose_view(sy),LdBT{});
        clear(acc);
        mma_step(acc,rY,sy,LdB{});              // (3) 原地重用为 dP，再乘 P 得 dS
        CUTE_UNROLL
        for (int x=0; x<size(acc); ++x) {
            float d=KV ? stats[(j&1)*128+64+get<1>(coord(x))] : row_d[(x>>1)&1];
            acc(x)=float(rp(x))*(acc(x)-d);
        }
        // (4) 分离版沿各自扫描轴累加，融合版把同一 dSᵀ 再转交给 query warp。
        mma_step(grad,as_left(acc),transpose_view(sx),LdBT{});
        if constexpr (Fused) atomic_dq(acc,right,left,sm+slot(j)*M*D,g.dqacc,b,a.nq,j);
    }
    // ================= 收尾。即使因果右上整块被遮住，仍须给空梯度写零 =================
    CUTE_UNROLL
    for (int x=0; x<size(grad); ++x) grad(x)*=scale;
    finish(grad,dv);
}
} // namespace fa_v1
