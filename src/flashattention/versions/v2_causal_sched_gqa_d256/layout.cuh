#pragma once
// v2 共享布局，以 16 B 为最小交换单位。对每行中每个 64 列子块独立做 128 B swizzle。
// v1 只处理 D64，v2 增加 128/256，不复制 KV 头。静态形状校验见 tests/paired_layout.cu。
#include "../v0_e06_baseline/tiles.cuh"
namespace fa_v2 {
using namespace cute;
template<int R,int D>
CUTE_HOST_DEVICE constexpr auto layout() {
    // 行跨度为 2^L。bit[3:6) ^= bit[L:L+3)，即 (d/8)^=(row&7)。
    // 高位的 64 列子块编号保持原值，低三位仍可直接发 128-bit cp.async。
    static_assert(D==64 || D==128 || D==256);
    constexpr int L=D==256 ? 8 : (D==128 ? 7 : 6);
    return composition(Swizzle<3,3,L-3>{}, Layout<fa::Block<R,D>,Stride<Int<D>,_1>>{});
}
template<class T>
using MMA=decltype(make_tiled_mma(
    conditional_t<is_same_v<T,half_t>,SM80_16x8x16_F32F16F16F32_TN,
                                    SM80_16x8x16_F32BF16BF16F32_TN>{},
    Layout<Shape<_4,_1,_1>>{}));               // 4 个 warp 各算 16 行，N 与 K 方向不切
template<class T>
using Async=Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>,T>;
template<class T,int D>
using Move=decltype(make_tiled_copy(Async<T>{},
    Layout<Shape<Int<1024/D>,Int<D/8>>,Stride<Int<D/8>,_1>>{},
    Layout<Shape<_1,_8>>{}));                  // D256 每轮 4 行 × 32 线程，每线程 8 个元素
} // namespace fa_v2
