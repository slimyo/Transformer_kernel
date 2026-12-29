#pragma once
// [M2 5070 Ti] 分组 K/V 和三次融合反向，替换运行期 Config。 B1 4K 因果 BF16 D64，v0 → v1。
// [M2 5070 Ti] 前向 103.216 → 77.456 μs，融合前反向 387.440 → 273.952 μs，耗时降幅 +29.29%。
// [M2 5070 Ti] dKV 寄存器 249 → 228，dQ long scoreboard 7.70% → 1.7%，本版 local 读写均 0。否决只把 dQ 缓冲扩到三组，等待未过门槛。 详见 ../../EVOLUTION.md。
// D64 的寄存器流水。v1 每块独占 64 行，v2 可把一行的扫描拆成互不重叠的区间。
// 复用 v0 的 CuTe 坐标代数。KV 分开提交，Q 读完归还 K[1]，共 32 KiB。
// 资源口径和被否决的配置见 ../../EVOLUTION.md。
#include "api.cuh"
#include "../v0_e06_baseline/tiles.cuh"

namespace fa_v1 {
using namespace fa;
// 一个 warp 对 16 行，lane=4*g+t，g 与 g+8 为本线程两行。同组 xor 2、1 不越行。
DEV float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 2);
    return x + __shfl_xor_sync(0xffffffff, x, 1);
}

// ================= (m,l,o) 同尺度递推，避免把跨 lane 归约放在每次求和上 =================
template<bool LazyRescale, class Scores, class Output>
DEV void update(Scores s, Output o, float (&m)[2], float (&l)[2], float scale2) {
    CUTE_UNROLL
    for (int h=0; h<2; ++h) {
        // (1) 每线程四条独立 max 链，两个 xor 交换低两位，四个 lane 共享相同的 m。
        float hi[4] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY};
        CUTE_UNROLL
        for (int c=0; c<size<1>(s); ++c) hi[c%4] = fmaxf(hi[c%4],s(h,c));
        float x = fmaxf(fmaxf(hi[0],hi[1]),fmaxf(hi[2],hi[3]));
        x = fmaxf(x,__shfl_xor_sync(0xffffffff,x,2));
        x = fmaxf(x,__shfl_xor_sync(0xffffffff,x,1));
        float next = fmaxf(m[h],x*scale2);
        // (2) 右下对齐可能有全空行。用 0 作 exp2 的平移量，保持 m=-inf、l=0。
        float shift = next == -INFINITY ? 0.f : next;
        float alpha = exp2f(m[h]-shift);
        float sums[4] = {};
        CUTE_UNROLL
        for (int c=0; c<size<1>(s); ++c) {
            float p = exp2f(s(h,c)*scale2-shift);
            sums[c%4] += p;
            s(h,c) = p;
        }
        // (3) 分母仅保存本 lane 贡献，分子和分母都要回到新尺度，然后才能加本轮 PV。
        l[h] = alpha*l[h]+((sums[0]+sums[1])+(sums[2]+sums[3]));
        if (!LazyRescale || next > m[h]) {
            CUTE_UNROLL
            for (int c=0; c<size<1>(o); ++c) o(h,c) *= alpha;
        }
        m[h] = next;
    }
}

// ================= 自包含的 v1 主循环。Store 选择 BF16 写回或 FP32 分段暂存 =================
template<bool Causal, int Stages=2, bool LazyRescale=false, class Store>
DEV void scan(Inputs a, BF* sm, int qb, int first, int last, Store finish) {
    static_assert(Stages==2);
    const size_t b=blockIdx.y;
    int q0=qb*M;
    auto key = [&](int j) { return shared_tile(sm+(j&1)*N*D); };
    auto val = [&](int j) { return shared_tile(sm+(Stages+(j&1))*N*D); };
    auto sQ=key(first^1);
    auto coord=coordinates(threadIdx.x);
    auto acc_o=accumulator();                    // C ((2,2),1,8) → 两行，各 16 列 FP32
    auto o=rows_view(acc_o);
    float m[2]={-INFINITY,-INFINITY}, l[2]={};

    // ================= 序言 Q、K、V 三组。空组也提交，wait 的编号不依赖尾部 =================
    auto fetch = [&](BF const* src, auto dst, int j) {
        if (j<last) stage(global_tile(src,b,a.nk,j),dst,a.nk-j*N);
        cp_async_fence();
    };
    stage(global_tile(a.q,b,a.nq,qb),sQ,a.nq-q0);
    cp_async_fence();
    fetch(a.k,key(first),first);
    fetch(a.v,val(first),first);
    cp_async_wait<2>();                         // Q 已完成，当前的 K、V 可以继续飞行
    __syncthreads();                            // 发布 Q 各线程的向量，所有 warp 都在别名覆盖之前
    auto rQ=load_left(sQ);                      // A ((2,2,2),1,4)，16 个 BF16x2 寄存器
    for (int j=first; j<last; ++j) {
        // (1) 此时管线尾部为 K_j,V_j。屏障既发布 K_j，又保证上一轮的 K 或序言 Q 读完。
        cp_async_wait<1>();
        __syncthreads();
        auto acc=accumulator();                 // C ((2,2),1,8)，S 与 P 同槽
        mma_step(acc,rQ,key(j),LdB{});           // B ((2,2),8,4) 逐 k16 读
        fetch(a.k,key(j+1),j+1);

        // (2) 零填充只保护地址。对角线之外的无效列必须在求最大值前置 -inf。
        if (j*N+N>a.nk || (Causal && j==qb)) {
            CUTE_UNROLL
            for (int x=0; x<size(acc); ++x) {
                int col=j*N+get<1>(coord(x));
                if (col>=a.nk || (Causal && col>q0+get<0>(coord(x)))) acc(x)=-INFINITY;
            }
        }
        update<LazyRescale>(rows_view(acc),o,m,l,scale2);
        auto rP=as_left(acc);                   // n8=2*kb+kh，C → A ((2,2,2),1,4)
        // (3) V_j 就绪，K_{j+1} 仍可在途。全体 warp 离开旧 V 槽后方可投递 V_{j+1}。
        cp_async_wait<1>();
        __syncthreads();
        mma_step(acc_o,rP,transpose_view(val(j)),LdBT{});
        fetch(a.v,val(j+1),j+1);
    }
    // ================= 每四个 lane 合并一次分母，L2 用 base-2，分段时只归一化本段 =================
    CUTE_UNROLL
    for (int h=0; h<2; ++h) {
        float sum=quad_sum(l[h]);
        float inv=sum==0 ? 0.f : 1.f/sum;
        CUTE_UNROLL
        for (int c=0; c<size<1>(o); ++c) o(h,c)*=inv;
        int i=q0+get<0>(coord(make_coord(0,h),0,0));
        if (!(threadIdx.x&3) && i<a.nq) a.l2[b*a.nq+i]=m[h]+log2f(sum);
    }
    finish(acc_o);
}
} // namespace fa_v1
