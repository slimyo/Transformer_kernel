#include "tiles.cuh"

namespace fa {
// 对照 dsl/flash_attn_bwd.py 的 FlashBwdDQ、FlashBwdDKDV 和 FlashBwdFused。
// 统一记号：i 是 query，j 是 key。前向只保存 O 和 L2，不保存 Nq × Nk 的 P。

// ==================== 预处理：每 warp 计算一行 delta ====================
// sum_j(P_ij * dP_ij) = dot(O_i, dO_i)。把沿 Nk 的归约换成固定 64 维点积，
// 一个 CTA 内四个 warp 互不通信；无效行整 warp 退出，不会让 shuffle 缺少参与者。
__global__ void row_delta(BF const* O, BF const* dO, float* delta, int nq) {
    int i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= nq) return;
    size_t row = size_t(blockIdx.y) * nq + i;
    int lane = threadIdx.x % 32;
    auto row_view = [&](BF const* x) {
        auto g = make_tensor(make_gmem_ptr(x + row*D), Layout<Shape<_32,_2>>{});
        return g(lane,_);
    };
    auto a = row_view(O), b = row_view(dO);
    float sum = float(a(0))*float(b(0)) + float(a(1))*float(b(1));
    CUTE_UNROLL
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (lane == 0) delta[row] = sum;
}

// ==================== 重算 P 与 softmax 梯度 ====================
// dQ 路径的 C 坐标是 (i,j)，dKV 路径是 (j,i)。L2、delta 始终按 i 寻址。
// 在读取统计量之前检查尾行。dS 此处对“缩放后的 logits”求导，1/√D 留到写回。
template<bool KV, class Acc>
DEV void reconstruct(Acc& p, Acc& ds, float const* L2, float const* delta,
                     int base, int scan, int nq, int nk, bool causal) {
    auto coord = coordinates(threadIdx.x);
    CUTE_UNROLL
    for (int x = 0; x < size(p); ++x) {
        int r = base + get<0>(coord(x));
        int c = scan + get<1>(coord(x));
        int i = KV ? c : r;
        int j = KV ? r : c;
        if (i < nq && j < nk && (!causal || j <= i)) {
            p(x) = exp2f(p(x)*scale2 - L2[i]);
            ds(x) = p(x) * (ds(x) - delta[i]);
        } else {
            p(x) = ds(x) = 0.0f;
        }
    }
}

// ==================== 融合路径独有：跨 warp 交换所有权 ====================
// dSᵀ 的行属于 key warp，dQ 的行属于 query warp。仅把 C 片段变为 A 无法
// 交换不同 warp 持有的数据。借用已读完的 V 槽写 dSᵀ，再转置读取。
template<class Acc, class Shared>
DEV void accumulate_dq(Acc const& ds, Shared scratch, Shared sK,
                       float* dQacc, size_t b, int nq, int qb) {
    auto thr = Mma<M>{}.get_slice(threadIdx.x);
    auto dst = thr.partition_C(scratch);
    copy(ds, dst);
    __syncthreads();                              // 所有 dSᵀ 写完，才可沿另一轴读
    auto rDS = load_left(transpose_view(scratch), LdAT{});
    auto part = accumulator();
    mma_step(part, rDS, transpose_view(sK), LdBT{});
    auto g = thr.partition_C(global_tile(dQacc,b,nq,qb));
    auto coord = coordinates(threadIdx.x);
    CUTE_UNROLL
    for (int x = 0; x < size(part); ++x) {
        // 不同 key CTA 可同时贡献给同一 query。调用方先清零 FP32 工作区，
        // 再于所有原子加结束后统一缩放并转 BF16；相加顺序没有逐位确定性。
        if (qb*M + get<0>(coord(x)) < nq) atomicAdd(&g(x), part(x));
    }
}

// 每 CTA 独占 64 行输出。固定左侧两个操作数，沿另一轴每轮搬一对 tile。
//   KV=false   固定 Q,dO，扫描 K,V    → dQ   += dS K
//   KV=true    固定 K,V，扫描 Q,dO    → dK   += dSᵀ Q，dV += Pᵀ dO
//   Fused=true 同一轮再用 dSᵀ 算 dQ   → 省去第二次重算，增加共享交换与全局原子加
template<bool KV, bool Fused = false>
__global__ __launch_bounds__(Threads) void flash_grad(
    BF const* Q, BF const* K, BF const* V, BF const* dO,
    float const* L2, float const* delta, BF* dQ, BF* dK, BF* dV,
    float* dQacc, int nq, int nk, bool causal) {
    static_assert(!Fused || KV);
    size_t b = blockIdx.y;
    int block = blockIdx.x;
    int base = block * M;
    int own = KV ? nk : nq;
    int other = KV ? nq : nk;
    int begin = causal && KV ? block : 0;
    int end = causal && !KV ? min(nk,base+M) : other;
    int stop = (end+N-1) / N;

    // ==================== 序言：固定左操作数进寄存器 ====================
    // 分离版复用起始两槽，总共 4 × 8 KiB。融合版另留 K 和 V/dSᵀ 两槽。
    __shared__ __align__(128) BF sm[Fused ? 6 : 4][M*D];
    auto left = shared_tile(sm[0]), right = shared_tile(sm[1]);
    stage(global_tile(KV ? K : Q,b,own,block), left, own-base);
    stage(global_tile(KV ? V : dO,b,own,block), right, own-base);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();
    auto rX = load_left(left);
    auto rY = load_left(right);
    __syncthreads();                             // 所有 warp 读完，V 槽才可另用

    // ==================== 两对槽交替，一次提交一对 ====================
    auto slot = [&](int t) { return (Fused ? 2 : 0) + 2 * ((t-begin) & 1); };
    auto fetch = [&](int t) {
        stage(global_tile(KV ? Q : K,b,other,t), shared_tile(sm[slot(t)]), other-t*N);
        stage(global_tile(KV ? dO : V,b,other,t), shared_tile(sm[slot(t)+1]), other-t*N);
        cp_async_fence();
    };
    auto grad = accumulator(), grad_v = accumulator();
    if (begin < stop) fetch(begin);
    for (int t = begin; t < stop; ++t) {
        cp_async_wait<0>();
        __syncthreads();                         // 当前对可见，上一轮读者已离开另一对和 dSᵀ
        if (t+1 < stop) fetch(t+1);
        auto sX = shared_tile(sm[slot(t)]);
        auto sY = shared_tile(sm[slot(t)+1]);

        // (1) S 与 dP 共用分区。KV 分支直接算 KQᵀ、VdOᵀ，不物化转置矩阵。
        auto p = accumulator(), ds = accumulator();
        mma_step(p, rX, sX, LdB{});
        mma_step(ds, rY, sY, LdB{});
        reconstruct<KV>(p,ds,L2+b*nq,delta+b*nq,base,t*N,nq,nk,causal);

        // (2) C → A 只需线程内换视图。与前向 PV 一样，右操作数按转置视图加载。
        if constexpr (KV) mma_step(grad_v, as_left(p), transpose_view(sY), LdBT{});
        mma_step(grad, as_left(ds), transpose_view(sX), LdBT{});
        if constexpr (Fused) accumulate_dq(ds,right,left,dQacc,b,nq,t);
    }

    // ==================== 收尾：无人可见的 key 块也必须写零 ====================
    // causal 且 Nk>Nq 时 begin 可能已越过 stop。不可提前返回，输出来自 empty_like。
    CUTE_UNROLL
    for (int x = 0; x < size(grad); ++x) grad(x) *= scale;
    if constexpr (KV) {
        if (dK) store(dK,b,nk,block,grad);
        if (dV) store(dV,b,nk,block,grad_v);
    } else {
        store(dQ,b,nq,block,grad);
    }
}
} // namespace fa

// 空指针表示 need=False。dQ 与 dQacc 分别选择分离版和融合版，二者互斥。
extern "C" int flash_bwd_cute(fa::BF const* Q, fa::BF const* K, fa::BF const* V,
                              fa::BF const* O, float const* L2, fa::BF const* dO,
                              fa::BF* dQ, fa::BF* dK, fa::BF* dV, float* delta, float* dQacc,
                              int b, int nq, int nk, int causal, cudaStream_t stream) {
    using namespace fa;
    row_delta<<<dim3((nq+3)/4,b),Threads,0,stream>>>(O,dO,delta,nq);
    if (auto err = cudaGetLastError()) return err;
    dim3 q_grid((nq+M-1)/M,b), k_grid((nk+N-1)/N,b);
    if (dQacc) {
        flash_grad<true,true><<<k_grid,Threads,0,stream>>>(
            Q,K,V,dO,L2,delta,nullptr,dK,dV,dQacc,nq,nk,causal);
    } else {
        if (dK || dV) {
            flash_grad<true><<<k_grid,Threads,0,stream>>>(
                Q,K,V,dO,L2,delta,nullptr,dK,dV,nullptr,nq,nk,causal);
            if (auto err = cudaGetLastError()) return err;
        }
        if (dQ) flash_grad<false><<<q_grid,Threads,0,stream>>>(
            Q,K,V,dO,L2,delta,dQ,nullptr,nullptr,nullptr,nq,nk,causal);
    }
    return cudaGetLastError();
}
