#pragma once
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm75.hpp>
#include <cute/atom/copy_traits_sm80.hpp>
#include <cute/atom/mma_traits_sm80.hpp>

// 对照 dsl/flash_attn_naive.py 的 __call__、_smem_layout、_vt、_g2s。
// 三种坐标别混用：全局行用于掩码，tile 坐标用于寻址，(线程, 寄存器槽) 用于计算。
// g/s/r/c 前缀分别表示 global、shared、register、coordinate。所有布局以元素为单位。
namespace fa {
using namespace cute;
using BF = bfloat16_t;
constexpr int M = 64, N = 64, D = 64, Threads = 128;
constexpr float scale = 0.125f, scale2 = scale * 1.4426950408889634f;
template<int R, int C = D> using Block = Shape<Int<R>, Int<C>>;
static_assert(M == N && N == D, "backward uses square tiles");
#define DEV __device__ __forceinline__

// ==================== 1. 先定谁算，再定谁搬 ====================
// 每个 warp 算完整 16 行。N 不拆给别的 warp，softmax 不必跨 warp 交换最大值。
// 同一份 MMA 分区也用于反向的 (key,query) 视图；改变的是坐标含义。
template<int BQ> using Mma = decltype(make_tiled_mma(
    SM80_16x8x16_F32BF16BF16F32_TN{}, Layout<Shape<Int<BQ/16>,_1,_1>>{}));
static_assert(size(Mma<M>{}) == Threads);

using G2SAtom = Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, BF>;
template<int BQ> using G2S = decltype(make_tiled_copy(
    G2SAtom{},
    Layout<Shape<Int<BQ/4>,_8>, Stride<_8,_1>>{},  // 相邻线程沿 D 排，默认 16 行 × 8 线程
    Layout<Shape<_1,_8>>{}));                // 一个线程一次 8 个 BF16 = 16 B
static_assert(size(G2S<M>{}) == Threads);

// 先选 batch，再 local_tile。tile 编号也用 size_t，长序列的行偏移不能用 32 位乘法。
template<int R = M, class T>
CUTE_HOST_DEVICE auto global_tile(T* ptr, size_t batch, int rows, size_t block) {
    auto matrix = make_tensor(make_gmem_ptr(ptr + batch * rows * D),
                              make_shape(rows, Int<D>{}), Stride<Int<D>, _1>{});
    return local_tile(matrix, Block<R>{}, make_coord(block, _0{}));
}

// 行长 128 B。元素偏移 bit[3:6) ^= bit[6:9)，只置换 16 B 组，组内仍连续。
// 两个方向都用这一份布局；读 V 时若直接交换 stride，容易把 swizzle 一起丢掉。
template<int R = M, bool SwizzleOn = true>
CUTE_HOST_DEVICE constexpr auto shared_layout() {
    auto base = Layout<Block<R>, Stride<Int<D>,_1>>{};
    if constexpr (SwizzleOn) return composition(Swizzle<3,3,3>{}, base);
    else return base;
}
template<int R = M, bool SwizzleOn = true>
DEV auto shared_tile(BF* storage) {
    return make_tensor(make_smem_ptr(storage), shared_layout<R, SwizzleOn>());
}

template<class Tensor>
CUTE_HOST_DEVICE auto transpose_view(Tensor s) {
    // CuTe MMA 的右操作数约定为 B(n,k)。PV 要求 B(d,j) = V(j,d)。
    // 内层先生成 V 的逻辑列主序编号 j + BK*d，外层再交给原布局求物理地址。
    auto swap = make_layout(make_shape(size<1>(s), size<0>(s)),
                            make_stride(size<0>(s), _1{}));
    return make_tensor(s.data(), composition(s.layout(), swap));
}

// ==================== 2. gmem → smem，提交与等待由调用者决定 ====================
template<int BQ = M, class Global, class Shared>
DEV void stage(Global g, Shared s, int remaining) {
    auto thr = G2S<BQ>{}.get_slice(threadIdx.x);
    auto dst = thr.partition_D(s);
    if (remaining >= size<0>(g)) {
        copy(G2S<BQ>{}, thr.partition_S(g), dst);
        return;
    }

    // 尾块：给坐标张量做同一个 partition_S，默认每线程得到四个向量的起点。
    // 不为无效行构造越界源指针。假谓词让 cp.async 把 16 B 目的向量写成零。
    // 这保护后续矩阵乘的输入；softmax 仍必须单独排除越界列。
    auto coord = thr.partition_S(make_identity_tensor(shape(g)));
    CUTE_UNROLL
    for (int m = 0; m < size<1>(coord); ++m) {
        auto ij = coord(0,m,0);
        bool valid = get<0>(ij) < remaining;
        auto src = make_tensor(g.data() + (valid ? g.layout()(ij) : 0), Layout<_8>{});
        copy(G2SAtom{}.with(valid), src, dst(_,m,0));
    }
}

// ==================== 3. smem → 寄存器 → Tensor Core ====================
// partition_S 回答“哪些地址由我送给 ldmatrix”，retile_D 把 MMA 已分配的寄存器
// 看成 ldmatrix 写出的形状。两者的线程分工不必等于上面 cp.async 的分工。
// m16n8k16 每线程的 A 有 8 个 BF16，B 只有 4 个。因此用 x4 装 A，x2 装 B。
using LdA  = Copy_Atom<SM75_U32x4_LDSM_N, BF>;
using LdAT = Copy_Atom<SM75_U16x8_LDSM_T, BF>;
using LdB  = Copy_Atom<SM75_U32x2_LDSM_N, BF>;
using LdBT = Copy_Atom<SM75_U16x4_LDSM_T, BF>;

template<class Shared, class Atom = LdA>
DEV auto load_left(Shared sA, Atom atom = {}) {
    constexpr int BQ = decltype(size<0>(sA))::value;
    auto mma = Mma<BQ>{}.get_slice(threadIdx.x);
    auto rA = mma.partition_fragment_A(sA);       // ((2,2,2),1,4)，跨整个扫描常驻
    auto load = make_tiled_copy_A(atom, Mma<BQ>{});
    auto thr = load.get_slice(threadIdx.x);
    copy(load, thr.partition_S(sA), thr.retile_D(rA));
    return rA;
}

template<int BQ = M, class Acc, class Left, class Shared, class Atom>
DEV void mma_step(Acc& acc, Left const& rA, Shared sB, Atom atom) {
    auto mma = Mma<BQ>{}.get_slice(threadIdx.x);
    auto rB = mma.partition_fragment_B(sB);       // 默认 ((2,2),8,4)
    auto load = make_tiled_copy_B(atom, Mma<BQ>{});
    auto thr = load.get_slice(threadIdx.x);
    auto src = thr.partition_S(sB);
    auto dst = thr.retile_D(rB);
    // 每次只读一个 k16，默认马上消费 8 个 n8，不要求整块 B 同时存活。
    CUTE_UNROLL
    for (int k = 0; k < size<2>(rA); ++k) {
        copy(load, src(_,_,k), dst(_,_,k));
        gemm(Mma<BQ>{}, rA(_,_,k), rB(_,_,k), acc);
    }
}

// ==================== 4. C 片段的两种读法 ====================
template<int BQ = M, int C = D>
CUTE_HOST_DEVICE auto coordinates(int tid) {
    return Mma<BQ>{}.get_slice(tid).partition_C(make_identity_tensor(Block<BQ,C>{}));
}
template<int BQ = M, int C = D>
DEV auto accumulator() {
    auto acc = partition_fragment_C(Mma<BQ>{}, Block<BQ,C>{});
    clear(acc);
    return acc;
}

// C((e,h),0,n) → row(h,(e,n))。默认每线程的两行各有 16 个元素，不能一起归约。
// 数据与 identity 的 stride 不同，按各自布局取子模式，保留原来的坐标基底。
template<class Tensor>
CUTE_HOST_DEVICE auto rows_view(Tensor& t) {
    auto l = t.layout();
    CUTE_STATIC_ASSERT_V(size<1>(l) == _1{});
    auto rows = make_layout(get<0,1>(l), make_layout(get<0,0>(l), get<2>(l)));
    return make_tensor(t.data(), rows);
}

// P 是 QKᵀ 的 C，也是 PV 的 A。把 n8 块号拆成 (kh,kb)，n = kh + 2*kb。
// C((e,h),0,n) ↔ A((e,h,kh),0,kb)。只改观察方式，无需经 smem 或 shuffle。
template<class Tensor>
CUTE_HOST_DEVICE auto as_left(Tensor const& acc) {
    auto l = logical_divide(acc.layout(), make_tile(_, _, _2{}));
    auto a = make_layout(make_layout(get<0,0>(l), get<0,1>(l), get<2,0>(l)),
                         get<1>(l), get<2,1>(l));
    auto view = make_tensor(acc.data(), a);
    auto rA = make_tensor<BF>(shape(view));
    copy(view, rA);                              // 唯一的数据转换是 FP32 → BF16
    return rA;
}

template<int BQ = M, class Acc>
DEV void store(BF* ptr, size_t batch, int rows, int block, Acc const& acc) {
    auto g = global_tile<BQ>(ptr, batch, rows, block);
    auto dst = Mma<BQ>{}.get_slice(threadIdx.x).partition_C(g);
    auto coord = coordinates<BQ>(threadIdx.x);
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
        if (block * BQ + get<0>(coord(make_coord(0,h),0,0)) >= rows) continue;
        CUTE_UNROLL
        for (int n = 0; n < size<2>(acc); ++n) {
            // 相邻两列属于同一线程；切出 e 模式，按相同 C 分区写回。
            auto pair = make_coord(_,h);
            copy(acc(pair,0,n), dst(pair,0,n));
        }
    }
}
} // namespace fa
