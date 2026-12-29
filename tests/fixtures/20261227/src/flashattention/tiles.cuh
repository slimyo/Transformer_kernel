#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm80.hpp>

namespace fa {
using BF = __nv_bfloat16;
using Vec = cute::uint128_t;
using MMA = cute::SM80_16x8x16_F32BF16BF16F32_TN;
constexpr int D = 64, M = 64, N = 64, Threads = 128;
constexpr float scale = 0.125f, scale2 = scale * 1.4426950408889634f;
#define DEV __device__ __forceinline__

// A 128-byte row. Swizzle the eight 16-byte groups while preserving their alignment.
DEV auto tile(BF* storage) {
    using namespace cute;
    auto layout = composition(Swizzle<3,3,3>{},
        make_layout(make_shape(_64{}, _64{}), make_stride(_64{}, _1{})));
    return make_tensor(make_smem_ptr(storage), layout);
}

template<class Tensor>
DEV void stage(Tensor dst, BF const* src, int rows) {
    using Copy = cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<Vec, Vec>;
    int c = (threadIdx.x % 8) * 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = threadIdx.x / 8 + 16 * i;
        // Never form a pointer beyond the allocation, even for a predicated copy.
        const BF* p = src + (r < rows ? r * D + c : 0);
        Copy::copy(*reinterpret_cast<Vec const*>(p),
                   *reinterpret_cast<Vec*>(&dst(r,c)), r < rows);
    }
}

struct AReg { uint32_t x[4]; };
struct BReg { uint32_t x[2]; };
struct Acc  { float x[4]; };
struct Frag { Acc n[8]; };  // 16 rows x 64 cols shared by the lanes of one warp
struct Left { AReg k[4]; };

DEV void mma(Acc& d, AReg const& a, BReg const& b) {
    MMA::fma(d.x[0], d.x[1], d.x[2], d.x[3],
             a.x[0], a.x[1], a.x[2], a.x[3], b.x[0], b.x[1],
             d.x[0], d.x[1], d.x[2], d.x[3]);
}

template<class Tensor>
DEV Left load_left(Tensor s) {
    Left a;
    int lane = threadIdx.x % 32;
    int row = (threadIdx.x / 32) * 16 + lane % 16;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int col = 16 * k + (lane / 16) * 8;
        auto& x = a.k[k].x;
        cute::SM75_U32x4_LDSM_N::copy(*reinterpret_cast<Vec const*>(&s(row, col)),
                                      x[0], x[1], x[2], x[3]);
    }
    return a;
}

// Transpose=false computes A @ B.T, true computes A @ B.
template<bool Transpose, class Tensor>
DEV void product(Frag& c, Left const& a, Tensor s) {
    int l = threadIdx.x % 16;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            BReg b;
            if constexpr (Transpose) {
                auto p = reinterpret_cast<Vec const*>(&s(k * 16 + l, n * 8));
                cute::SM75_U16x4_LDSM_T::copy(*p, b.x[0], b.x[1]);
            } else {
                auto p = reinterpret_cast<Vec const*>(&s(n * 8 + l % 8, k * 16 + l / 8 * 8));
                cute::SM75_U32x2_LDSM_N::copy(*p, b.x[0], b.x[1]);
            }
            mma(c.n[n], a.k[k], b);
        }
    }
}

DEV uint32_t pack(float x, float y) {
    __nv_bfloat162 b = __floats2bfloat162_rn(x,y);
    return __bfloat16_as_ushort(b.x) | (unsigned(__bfloat16_as_ushort(b.y)) << 16);
}

// Two adjacent m16n8 accumulators have precisely the layout of one m16k16 operand A.
DEV Left as_left(Frag const& x) {
    Left a;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            a.k[n/2].x[2*(n%2)+r] = pack(x.n[n].x[2*r], x.n[n].x[2*r+1]);
    }
    return a;
}

DEV int row_in_tile(int r) {
    return (threadIdx.x / 32) * 16 + (threadIdx.x % 32) / 4 + r * 8;
}
DEV int col_in_tile(int n) { return n * 8 + (threadIdx.x % 4) * 2; }

DEV void store(BF* dst, int rows, Frag const& x) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int i = row_in_tile(r);
        if (i < rows) {
            #pragma unroll
            for (int n = 0; n < 8; ++n)
                *reinterpret_cast<__nv_bfloat162*>(dst + i * D + col_in_tile(n))
                    = __floats2bfloat162_rn(x.n[n].x[2*r], x.n[n].x[2*r+1]);
        }
    }
}
} // namespace fa
