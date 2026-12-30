// [导读] E05A · 保留 D256 的 E04 路径，给 D128 另起 32 行 tile 和半 warp 点积。
// [导读] 旧提交 730e365，正文保留原样。只新增带 [导读] 的行。对照和独立运行见本目录 README.md。
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/swizzle.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

using namespace cute;

namespace cute_fd {

constexpr float kLog2e = 1.44269504088896340736f;

template <typename T>
__device__ __forceinline__ T from_float(float x);

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float x) {
    return __float2half(x);
}

// Direct packed-vector -> FP32 dot product (zero intermediate float[] arrays!)
template <typename T, int N>
__device__ __forceinline__ float dot_packed(const float* q_reg, const T* k_ptr);

template <>
__device__ __forceinline__ float dot_packed<__nv_bfloat16, 8>(
    const float* q_reg, const __nv_bfloat16* k_ptr
) {
    uint4 v = *reinterpret_cast<const uint4*>(k_ptr);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        acc = fmaf(q_reg[2 * i], f.x, acc);
        acc = fmaf(q_reg[2 * i + 1], f.y, acc);
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_packed<__nv_bfloat16, 4>(
    const float* q_reg, const __nv_bfloat16* k_ptr
) {
    uint2 v = *reinterpret_cast<const uint2*>(k_ptr);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        acc = fmaf(q_reg[2 * i], f.x, acc);
        acc = fmaf(q_reg[2 * i + 1], f.y, acc);
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_packed<__half, 8>(
    const float* q_reg, const __half* k_ptr
) {
    uint4 v = *reinterpret_cast<const uint4*>(k_ptr);
    const __half2* p2 = reinterpret_cast<const __half2*>(&v);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(p2[i]);
        acc = fmaf(q_reg[2 * i], f.x, acc);
        acc = fmaf(q_reg[2 * i + 1], f.y, acc);
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_packed<__half, 4>(
    const float* q_reg, const __half* k_ptr
) {
    uint2 v = *reinterpret_cast<const uint2*>(k_ptr);
    const __half2* p2 = reinterpret_cast<const __half2*>(&v);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 f = __half22float2(p2[i]);
        acc = fmaf(q_reg[2 * i], f.x, acc);
        acc = fmaf(q_reg[2 * i + 1], f.y, acc);
    }
    return acc;
}

// Direct packed-vector -> FP32 scaled accumulate into o_acc (zero intermediate float[] arrays!)
template <typename T, int N>
__device__ __forceinline__ void fma_packed(float p, const T* v_ptr, float* o_acc);

template <>
__device__ __forceinline__ void fma_packed<__nv_bfloat16, 8>(
    float p, const __nv_bfloat16* v_ptr, float* o_acc
) {
    uint4 v = *reinterpret_cast<const uint4*>(v_ptr);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        o_acc[2 * i]     = fmaf(p, f.x, o_acc[2 * i]);
        o_acc[2 * i + 1] = fmaf(p, f.y, o_acc[2 * i + 1]);
    }
}

template <>
__device__ __forceinline__ void fma_packed<__nv_bfloat16, 4>(
    float p, const __nv_bfloat16* v_ptr, float* o_acc
) {
    uint2 v = *reinterpret_cast<const uint2*>(v_ptr);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        o_acc[2 * i]     = fmaf(p, f.x, o_acc[2 * i]);
        o_acc[2 * i + 1] = fmaf(p, f.y, o_acc[2 * i + 1]);
    }
}

template <>
__device__ __forceinline__ void fma_packed<__half, 8>(
    float p, const __half* v_ptr, float* o_acc
) {
    uint4 v = *reinterpret_cast<const uint4*>(v_ptr);
    const __half2* p2 = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(p2[i]);
        o_acc[2 * i]     = fmaf(p, f.x, o_acc[2 * i]);
        o_acc[2 * i + 1] = fmaf(p, f.y, o_acc[2 * i + 1]);
    }
}

template <>
__device__ __forceinline__ void fma_packed<__half, 4>(
    float p, const __half* v_ptr, float* o_acc
) {
    uint2 v = *reinterpret_cast<const uint2*>(v_ptr);
    const __half2* p2 = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 f = __half22float2(p2[i]);
        o_acc[2 * i]     = fmaf(p, f.x, o_acc[2 * i]);
        o_acc[2 * i + 1] = fmaf(p, f.y, o_acc[2 * i + 1]);
    }
}

template <typename T, int N>
__device__ __forceinline__ void load_q_scaled(const T* q_ptr, float scale, float* q_reg);

template <>
__device__ __forceinline__ void load_q_scaled<__nv_bfloat16, 8>(
    const __nv_bfloat16* q_ptr, float scale, float* q_reg
) {
    uint4 v = *reinterpret_cast<const uint4*>(q_ptr);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        q_reg[2 * i]     = f.x * scale;
        q_reg[2 * i + 1] = f.y * scale;
    }
}

template <>
__device__ __forceinline__ void load_q_scaled<__nv_bfloat16, 4>(
    const __nv_bfloat16* q_ptr, float scale, float* q_reg
) {
    uint2 v = *reinterpret_cast<const uint2*>(q_ptr);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        q_reg[2 * i]     = f.x * scale;
        q_reg[2 * i + 1] = f.y * scale;
    }
}

template <>
__device__ __forceinline__ void load_q_scaled<__half, 8>(
    const __half* q_ptr, float scale, float* q_reg
) {
    uint4 v = *reinterpret_cast<const uint4*>(q_ptr);
    const __half2* p2 = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(p2[i]);
        q_reg[2 * i]     = f.x * scale;
        q_reg[2 * i + 1] = f.y * scale;
    }
}

template <>
__device__ __forceinline__ void load_q_scaled<__half, 4>(
    const __half* q_ptr, float scale, float* q_reg
) {
    uint2 v = *reinterpret_cast<const uint2*>(q_ptr);
    const __half2* p2 = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 f = __half22float2(p2[i]);
        q_reg[2 * i]     = f.x * scale;
        q_reg[2 * i + 1] = f.y * scale;
    }
}

__device__ __forceinline__ void half_warp_reduce_sum2(float& a, float& b) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffff, a, offset);
        b += __shfl_xor_sync(0xffffffff, b, offset);
    }
}

__device__ __forceinline__ float half_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ void cp_async_cg_16_zfill(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void warp_reduce_sum2(float& a, float& b) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffff, a, offset);
        b += __shfl_xor_sync(0xffffffff, b, offset);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

// ============================================================================
// E04 Stage-1: Zero-Spill (<= 64 regs/thread, 0B stack) CuTe FlashDecoding
//   - Direct packed uint4/uint2 K & V FMA (eliminates E03's 64B stack spill!)
// [导读] 先跳到 launch_paged_decode_impl 看分派。下方通用路径保留给 D256，D128 走专用核。
//   - sScore[8][BLOCK_N] in smem (saves 16 regs/thread -> 3 CTAs/SM = 50%+ occ)
//   - 2-stage cp.async CuTe TiledCopy + Swizzle<3,3,3> + 2-way ILP SHFL + exp2f
// ============================================================================
template <typename T, int HEAD_DIM, int BLOCK_N = 16, int STAGES = 2>
__global__ void __launch_bounds__(256, 3)
flash_decoding_stage1_v4_kernel(
    const T* __restrict__ q_ptr,            // [B, H_q, D]
    const T* __restrict__ k_cache_ptr,      // [num_pages, page_size, H_kv, D] (NHD)
    const T* __restrict__ v_cache_ptr,      // [num_pages, page_size, H_kv, D] (NHD)
    const int32_t* __restrict__ block_table,// [B, max_blocks]
    const int32_t* __restrict__ kv_lens,    // [B]
    float* __restrict__ partial_o,          // [B, H_q, num_splits, D]
    float* __restrict__ partial_lse,        // [B, H_q, num_splits]
    T* __restrict__ direct_out,             // [B, H_q, D]
    int H_q,
    int H_kv,
    int page_size,
    int max_blocks,
    int num_splits,
    float sm_scale_log2
) {
    constexpr int NUM_THREADS = 256;
    constexpr int ELEMS_PER_LANE = HEAD_DIM / 32; // 8 for D=256, 4 for D=128

    const int split_idx = blockIdx.x;
    const int hkv = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int gqa_group = H_q / H_kv;
    const int hq = hkv * gqa_group + warp_id;
    const bool warp_active = (warp_id < gqa_group);

    const int kv_len = kv_lens[b];
    const int total_tiles = (kv_len + BLOCK_N - 1) / BLOCK_N;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int tile_start = split_idx * tiles_per_split;
    const int tile_end = min(tile_start + tiles_per_split, total_tiles);

    if (tile_start >= tile_end) {
        if (warp_active && lane_id == 0 && num_splits > 1) {
            const int64_t lse_offset =
                (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
            partial_lse[lse_offset] = -INFINITY;
        }
        return;
    }

    __shared__ alignas(16) T sK_raw[STAGES][BLOCK_N * HEAD_DIM];
    __shared__ alignas(16) T sV_raw[STAGES][BLOCK_N * HEAD_DIM];
    __shared__ float sScore[8][BLOCK_N]; // 512 B: saves 16 registers/thread!

    auto smem_layout = composition(
        Swizzle<3, 3, 3>{},
        make_layout(
            make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
            make_stride(Int<HEAD_DIM>{}, Int<1>{})
        )
    );

    constexpr int THR_D = HEAD_DIM / 8;
    constexpr int THR_N = NUM_THREADS / THR_D;
    auto tiled_copy = make_tiled_copy(
        Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, T>{},
        make_layout(make_shape(Int<THR_N>{}, Int<THR_D>{}), make_stride(Int<THR_D>{}, Int<1>{})),
        make_layout(make_shape(Int<1>{}, Int<8>{}))
    );
    auto thr_copy = tiled_copy.get_slice(tid);

    float q_reg[ELEMS_PER_LANE];
    float o_acc[ELEMS_PER_LANE];
    float m_i = -INFINITY;
    float l_i = 0.0f;
    const int col_base = lane_id * ELEMS_PER_LANE;

    if (warp_active) {
        const T* q_head = q_ptr + (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;
        load_q_scaled<T, ELEMS_PER_LANE>(q_head + col_base, sm_scale_log2, q_reg);
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            o_acc[i] = 0.0f;
        }
    }

    const int64_t page_stride = static_cast<int64_t>(page_size) * H_kv * HEAD_DIM;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * HEAD_DIM;
    auto gmem_layout = make_layout(
        make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
        make_stride(tok_stride, Int<1>{})
    );

    auto issue_tile_copy = [&](int tile_idx, int stage) {
        const int tok_start = tile_idx * BLOCK_N;
        const int page_logical = tok_start / page_size;
        const int page_offset = tok_start % page_size;
        const int phys_page = block_table[b * max_blocks + page_logical];
        const int64_t base_kv = static_cast<int64_t>(phys_page) * page_stride
                              + static_cast<int64_t>(page_offset) * tok_stride
                              + static_cast<int64_t>(hkv) * HEAD_DIM;

        auto gK = make_tensor(make_gmem_ptr(k_cache_ptr + base_kv), gmem_layout);
        auto gV = make_tensor(make_gmem_ptr(v_cache_ptr + base_kv), gmem_layout);
        auto sK = make_tensor(make_smem_ptr(sK_raw[stage]), smem_layout);
        auto sV = make_tensor(make_smem_ptr(sV_raw[stage]), smem_layout);

        copy(tiled_copy, thr_copy.partition_S(gK), thr_copy.partition_D(sK));
        copy(tiled_copy, thr_copy.partition_S(gV), thr_copy.partition_D(sV));
        cp_async_fence();
    };

    issue_tile_copy(tile_start, 0);

    int cur_stage = 0;
    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
        const int next_tile = tile_idx + 1;
        const int next_stage = cur_stage ^ 1;
        if (next_tile < tile_end) {
            issue_tile_copy(next_tile, next_stage);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (warp_active) {
            const int tok_start = tile_idx * BLOCK_N;
            const int valid_n = min(BLOCK_N, kv_len - tok_start);
            auto sK = make_tensor(make_smem_ptr(sK_raw[cur_stage]), smem_layout);
            auto sV = make_tensor(make_smem_ptr(sV_raw[cur_stage]), smem_layout);
            float* w_scores = sScore[warp_id];

            float m_tile = -INFINITY;
            if (valid_n == BLOCK_N) {
                #pragma unroll
                for (int n = 0; n < BLOCK_N; n += 2) {
                    float d0 = dot_packed<T, ELEMS_PER_LANE>(q_reg, &sK(n + 0, col_base));
                    float d1 = dot_packed<T, ELEMS_PER_LANE>(q_reg, &sK(n + 1, col_base));
                    warp_reduce_sum2(d0, d1);
                    if (lane_id == 0) {
                        w_scores[n + 0] = d0;
                        w_scores[n + 1] = d1;
                    }
                    m_tile = fmaxf(m_tile, fmaxf(d0, d1));
                }
                __syncwarp();

                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    o_acc[i] *= alpha;
                }
                float l_tile = 0.0f;
                #pragma unroll
                for (int n = 0; n < BLOCK_N; n += 2) {
                    const float p0 = exp2f(w_scores[n + 0] - m_new);
                    const float p1 = exp2f(w_scores[n + 1] - m_new);
                    l_tile += p0 + p1;
                    fma_packed<T, ELEMS_PER_LANE>(p0, &sV(n + 0, col_base), o_acc);
                    fma_packed<T, ELEMS_PER_LANE>(p1, &sV(n + 1, col_base), o_acc);
                }
                m_i = m_new;
                l_i = l_i * alpha + l_tile;
            } else {
                for (int n = 0; n < valid_n; ++n) {
                    float d0 = dot_packed<T, ELEMS_PER_LANE>(q_reg, &sK(n, col_base));
                    d0 = warp_reduce_sum(d0);
                    if (lane_id == 0) {
                        w_scores[n] = d0;
                    }
                    m_tile = fmaxf(m_tile, d0);
                }
                __syncwarp();

                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    o_acc[i] *= alpha;
                }
                float l_tile = 0.0f;
                for (int n = 0; n < valid_n; ++n) {
                    const float p = exp2f(w_scores[n] - m_new);
                    l_tile += p;
                    fma_packed<T, ELEMS_PER_LANE>(p, &sV(n, col_base), o_acc);
                }
                m_i = m_new;
                l_i = l_i * alpha + l_tile;
            }
        }

        __syncthreads();
        cur_stage = next_stage;
    }

    if (warp_active) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        if (num_splits == 1) {
            T* out_head = direct_out + (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;
            #pragma unroll
            for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                out_head[col_base + i] = from_float<T>(o_acc[i] * inv_l);
            }
        } else {
            const int64_t lse_offset =
                (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
            const int64_t po_offset = lse_offset * HEAD_DIM;
            if constexpr (ELEMS_PER_LANE == 8) {
                float4 out0 = make_float4(
                    o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l);
                float4 out1 = make_float4(
                    o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l);
                *reinterpret_cast<float4*>(partial_o + po_offset + col_base) = out0;
                *reinterpret_cast<float4*>(partial_o + po_offset + col_base + 4) = out1;
            } else {
                float4 out0 = make_float4(
                    o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l);
                *reinterpret_cast<float4*>(partial_o + po_offset + col_base) = out0;
            }
            if (lane_id == 0) {
                partial_lse[lse_offset] = (l_i > 0.0f) ? (m_i + log2f(l_i)) : -INFINITY;
            }
        }
    }
}

// ============================================================================
// E05a Stage-1: HEAD_DIM=128 Compile-Time Specialization (BLOCK_N=32, 8 KiB/tile)
//   - 16-lane half-warp per token (2 tokens/warp in parallel, full 128-bit uint4 loads)
//   - 4-step half-warp SHFL reduction + 2x fewer __syncthreads / cp.async fences
//   - Dual-page lookup for page_size=16, single-page for page_size=64, hardware cp.async zero-fill on tail rows
//   - CuTe Tensor + local_tile + TiledCopy (SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>) + Swizzle<3,3,3>
// ============================================================================
template <typename T, int BLOCK_N = 32, int STAGES = 2>
// [导读] D128 行宽等于十六个 16 B 向量。两个半 warp 同时读两条 K，分别处理偶数行与奇数行。
__global__ void __launch_bounds__(256, 3)
flash_decoding_stage1_d128_v2_kernel(
    const T* __restrict__ q_ptr,            // [B, H_q, 128]
    const T* __restrict__ k_cache_ptr,      // [num_pages, page_size, H_kv, 128] (NHD)
    const T* __restrict__ v_cache_ptr,      // [num_pages, page_size, H_kv, 128] (NHD)
    const int32_t* __restrict__ block_table,// [B, max_blocks]
    const int32_t* __restrict__ kv_lens,    // [B]
    float* __restrict__ partial_o,          // [B, H_q, num_splits, 128]
    float* __restrict__ partial_lse,        // [B, H_q, num_splits]
    T* __restrict__ direct_out,             // [B, H_q, 128]
    int H_q,
    int H_kv,
    int page_size,
    int max_blocks,
    int num_splits,
    float sm_scale_log2
) {
    constexpr int HEAD_DIM = 128;
    constexpr int SUB_N = 16;
    constexpr int NUM_THREADS = 256;
    constexpr int ELEMS_PER_LANE = 8; // 16 lanes * 8 elems = 128 dims (full 128-bit uint4!)

    const int split_idx = blockIdx.x;
    const int hkv = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int half_id = lane_id >> 4;   // 0 or 1 (2 tokens processed concurrently per warp)
    const int sub_lane = lane_id & 15;  // 0..15 across HEAD_DIM=128

    const int gqa_group = H_q / H_kv;
    const int hq = hkv * gqa_group + warp_id;
    const bool warp_active = (warp_id < gqa_group);

    const int kv_len = kv_lens[b];
    const int total_tiles = (kv_len + BLOCK_N - 1) / BLOCK_N;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int tile_start = split_idx * tiles_per_split;
    const int tile_end = min(tile_start + tiles_per_split, total_tiles);

    if (tile_start >= tile_end) {
        if (warp_active && lane_id == 0 && num_splits > 1) {
            const int64_t lse_offset =
                (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
            partial_lse[lse_offset] = -INFINITY;
        }
        return;
    }

    __shared__ alignas(128) T sK_raw[STAGES][BLOCK_N * HEAD_DIM];
    __shared__ alignas(128) T sV_raw[STAGES][BLOCK_N * HEAD_DIM];

    // [导读] 共享布局先覆盖 32 行，再由 local_tile 切出两个 16 行视图。切视图不会再复制数据。
    auto smem_layout = composition(
        Swizzle<3, 3, 3>{},
        make_layout(
            make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
            make_stride(Int<HEAD_DIM>{}, Int<1>{})
        )
    );

    // 256 threads = 16 rows x 16 cols (each thread copies 8 elems = 16 bytes = uint128_t)
    // One tiled_copy invocation copies one 16-row sub-tile cleanly (fits both page_size=16 and 64).
    constexpr int THR_D = HEAD_DIM / 8; // 16
    constexpr int THR_N = NUM_THREADS / THR_D; // 16
    // [导读] 每个 16×128 子块的每行有 16 个向量，恰好给 256 个线程各一份。
    auto tiled_copy = make_tiled_copy(
        Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, T>{},
        make_layout(make_shape(Int<THR_N>{}, Int<THR_D>{}), make_stride(Int<THR_D>{}, Int<1>{})),
        make_layout(make_shape(Int<1>{}, Int<8>{}))
    );
    auto thr_copy = tiled_copy.get_slice(tid);
    const int copy_row = tid / THR_D;       // 0..15
    const int copy_col = (tid % THR_D) * 8; // 0, 8, ..., 120

    float q_reg[ELEMS_PER_LANE];
    float o_acc[ELEMS_PER_LANE];
    float m_i = -INFINITY;
    float l_i = 0.0f;
    const int col_base = sub_lane * ELEMS_PER_LANE;

    if (warp_active) {
        const T* q_head = q_ptr + (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;
        load_q_scaled<T, ELEMS_PER_LANE>(q_head + col_base, sm_scale_log2, q_reg);
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            o_acc[i] = 0.0f;
        }
    }

    const int64_t page_stride = static_cast<int64_t>(page_size) * H_kv * HEAD_DIM;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * HEAD_DIM;
    auto gmem_sub_layout = make_layout(
        make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}),
        make_stride(tok_stride, Int<1>{})
    );

    auto issue_tile_copy = [&](int tile_idx, int stage) {
        const int tok_start = tile_idx * BLOCK_N;
        auto sK_full = make_tensor(make_smem_ptr(sK_raw[stage]), smem_layout);
        auto sV_full = make_tensor(make_smem_ptr(sV_raw[stage]), smem_layout);
        // [导读] local_tile 的坐标 (1,0) 指第二组 16 行，列方向仍覆盖整个 D。每组都要独立查物理页。
        auto sK0 = local_tile(sK_full, make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}), make_coord(0, 0));
        auto sV0 = local_tile(sV_full, make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}), make_coord(0, 0));
        auto sK1 = local_tile(sK_full, make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}), make_coord(1, 0));
        auto sV1 = local_tile(sV_full, make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}), make_coord(1, 0));

        const int page_logical_0 = tok_start / page_size;
        const int page_offset_0 = tok_start % page_size;
        const int phys_page_0 = block_table[b * max_blocks + page_logical_0];
        const int64_t base_kv_0 = static_cast<int64_t>(phys_page_0) * page_stride
                                + static_cast<int64_t>(page_offset_0) * tok_stride
                                + static_cast<int64_t>(hkv) * HEAD_DIM;

        if (tok_start + BLOCK_N <= kv_len) {
            // Fast path: both 16-row sub-tiles are 100% valid
            auto gK0 = make_tensor(make_gmem_ptr(k_cache_ptr + base_kv_0), gmem_sub_layout);
            auto gV0 = make_tensor(make_gmem_ptr(v_cache_ptr + base_kv_0), gmem_sub_layout);
            copy(tiled_copy, thr_copy.partition_S(gK0), thr_copy.partition_D(sK0));
            copy(tiled_copy, thr_copy.partition_S(gV0), thr_copy.partition_D(sV0));

            const int tok_mid = tok_start + SUB_N;
            const int page_logical_1 = tok_mid / page_size;
            const int page_offset_1 = tok_mid % page_size;
            const int phys_page_1 = (page_logical_1 == page_logical_0)
                                    ? phys_page_0
                                    : block_table[b * max_blocks + page_logical_1];
            const int64_t base_kv_1 = static_cast<int64_t>(phys_page_1) * page_stride
                                    + static_cast<int64_t>(page_offset_1) * tok_stride
                                    + static_cast<int64_t>(hkv) * HEAD_DIM;
            auto gK1 = make_tensor(make_gmem_ptr(k_cache_ptr + base_kv_1), gmem_sub_layout);
            auto gV1 = make_tensor(make_gmem_ptr(v_cache_ptr + base_kv_1), gmem_sub_layout);
            copy(tiled_copy, thr_copy.partition_S(gK1), thr_copy.partition_D(sK1));
            copy(tiled_copy, thr_copy.partition_S(gV1), thr_copy.partition_D(sV1));
        } else {
            // Tail tile: hardware cp.async zero-fill (src_bytes=0) on OOB rows prevents NaN contamination
            // [导读] 尾块要分别处理页号是否合法、源字节数是否为零、分数是否进入分母。零向量仍可能产生非零概率。
            const int valid0 = (tok_start + copy_row < kv_len) ? 16 : 0;
            const int64_t off0 = base_kv_0 + static_cast<int64_t>(copy_row) * tok_stride + copy_col;
            cp_async_cg_16_zfill(&sK0(copy_row, copy_col), k_cache_ptr + off0, valid0);
            cp_async_cg_16_zfill(&sV0(copy_row, copy_col), v_cache_ptr + off0, valid0);

            const int tok_mid = tok_start + SUB_N;
            if (tok_mid < kv_len) {
                const int page_logical_1 = tok_mid / page_size;
                const int page_offset_1 = tok_mid % page_size;
                const int phys_page_1 = (page_logical_1 == page_logical_0)
                                        ? phys_page_0
                                        : block_table[b * max_blocks + page_logical_1];
                const int64_t base_kv_1 = static_cast<int64_t>(phys_page_1) * page_stride
                                        + static_cast<int64_t>(page_offset_1) * tok_stride
                                        + static_cast<int64_t>(hkv) * HEAD_DIM;
                const int valid1 = (tok_mid + copy_row < kv_len) ? 16 : 0;
                const int64_t off1 = base_kv_1 + static_cast<int64_t>(copy_row) * tok_stride + copy_col;
                cp_async_cg_16_zfill(&sK1(copy_row, copy_col), k_cache_ptr + off1, valid1);
                cp_async_cg_16_zfill(&sV1(copy_row, copy_col), v_cache_ptr + off1, valid1);
            } else {
                // Entire second sub-tile is OOB: zero-fill via cp.async with src_bytes=0
                cp_async_cg_16_zfill(&sK1(copy_row, copy_col), k_cache_ptr + base_kv_0, 0);
                cp_async_cg_16_zfill(&sV1(copy_row, copy_col), v_cache_ptr + base_kv_0, 0);
            }
        }
        cp_async_fence();
    };

    issue_tile_copy(tile_start, 0);

    int cur_stage = 0;
    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
        const int next_tile = tile_idx + 1;
        const int next_stage = cur_stage ^ 1;
        if (next_tile < tile_end) {
            issue_tile_copy(next_tile, next_stage);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (warp_active) {
            const int tok_start = tile_idx * BLOCK_N;
            const int valid_n = min(BLOCK_N, kv_len - tok_start);
            auto sK = make_tensor(make_smem_ptr(sK_raw[cur_stage]), smem_layout);
            auto sV = make_tensor(make_smem_ptr(sV_raw[cur_stage]), smem_layout);

            // [导读] 设 lane=16h+t。它在每次点积里负责列 8t..8t+7，最终只保管第 2t+h 行的分数。
            // Each of the 32 warp lanes stores 1 of the 32 token scores in a register `s_reg`:
            // lane (half_id * 16 + k) owns token (2 * k + half_id).
            // Eliminates sScore smem (drops smem to 32 KiB -> 3 CTAs/SM) and cuts exp2f SFU calls by 16x!
            float s_reg = -INFINITY;
            if (valid_n == BLOCK_N) {
                #pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const int n0 = 2 * k + half_id;
                    const int n1 = 2 * (k + 1) + half_id;
                    float d0 = dot_packed<T, ELEMS_PER_LANE>(q_reg, &sK(n0, col_base));
                    float d1 = dot_packed<T, ELEMS_PER_LANE>(q_reg, &sK(n1, col_base));
                    half_warp_reduce_sum2(d0, d1);
                    if (sub_lane == k)     s_reg = d0;
                    if (sub_lane == k + 1) s_reg = d1;
                }
                // [导读] 跨半 warp 求统一行最大值和分母。各半的分子此时已在相同尺度上。
                const float m_tile = warp_reduce_max(s_reg);
                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
                const float p_reg = exp2f(s_reg - m_new); // 1 SFU exp2f per lane instead of 16!
                const float l_tile = warp_reduce_sum(p_reg);
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    o_acc[i] *= alpha;
                }
                #pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    // [导读] width=16 的广播在各自半区内取 p，前半消费偶数行，后半消费奇数行。
                    const float p0 = __shfl_sync(0xffffffff, p_reg, k, 16);
                    const float p1 = __shfl_sync(0xffffffff, p_reg, k + 1, 16);
                    fma_packed<T, ELEMS_PER_LANE>(p0, &sV(2 * k + half_id, col_base), o_acc);
                    fma_packed<T, ELEMS_PER_LANE>(p1, &sV(2 * (k + 1) + half_id, col_base), o_acc);
                }
                m_i = m_new;
                l_i = l_i * alpha + l_tile;
            } else {
                const int my_tok = 2 * sub_lane + half_id;
                for (int k = 0; 2 * k < valid_n; ++k) {
                    const int n = 2 * k + half_id;
                    const bool active_tok = (n < valid_n);
                    float d0 = active_tok ? dot_packed<T, ELEMS_PER_LANE>(q_reg, &sK(n, col_base)) : 0.0f;
                    d0 = half_warp_reduce_sum(d0);
                    if (active_tok && sub_lane == k) {
                        s_reg = d0;
                    }
                }
                const float m_tile = warp_reduce_max(s_reg);
                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
                const float p_reg = (my_tok < valid_n) ? exp2f(s_reg - m_new) : 0.0f;
                const float l_tile = warp_reduce_sum(p_reg);
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    o_acc[i] *= alpha;
                }
                for (int k = 0; 2 * k < valid_n; ++k) {
                    const float p0 = __shfl_sync(0xffffffff, p_reg, k, 16);
                    const int n = 2 * k + half_id;
                    if (n < valid_n) {
                        fma_packed<T, ELEMS_PER_LANE>(p0, &sV(n, col_base), o_acc);
                    }
                }
                m_i = m_new;
                l_i = l_i * alpha + l_tile;
            }
        }

        __syncthreads();
        cur_stage = next_stage;
    }

    if (warp_active) {
        // Merge even-token (half_id=0) and odd-token (half_id=1) partial outputs
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            // [导读] xor 16 让相同列的两名持有者相遇。两份分子先加，仅前半写出，不能在这里再做一次局部 softmax。
            o_acc[i] += __shfl_xor_sync(0xffffffff, o_acc[i], 16);
        }
        if (half_id == 0) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            if (num_splits == 1) {
                T* out_head = direct_out + (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    out_head[col_base + i] = from_float<T>(o_acc[i] * inv_l);
                }
            } else {
                const int64_t lse_offset =
                    (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
                const int64_t po_offset = lse_offset * HEAD_DIM;
                float4 out0 = make_float4(
                    o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l);
                float4 out1 = make_float4(
                    o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l);
                *reinterpret_cast<float4*>(partial_o + po_offset + col_base) = out0;
                *reinterpret_cast<float4*>(partial_o + po_offset + col_base + 4) = out1;
                if (sub_lane == 0) {
                    partial_lse[lse_offset] = (l_i > 0.0f) ? (m_i + log2f(l_i)) : -INFINITY;
                }
            }
        }
    }
}

// ============================================================================
// E04 Stage-2: Warp-Parallel LSE + 64-CTA Coalesced Merge (~3-4 us!)
// ============================================================================
template <typename T, int HEAD_DIM>
__global__ void flash_decoding_stage2_v4_kernel(
    const float* __restrict__ partial_o,    // [B, H_q, num_splits, D]
    const float* __restrict__ partial_lse,  // [B, H_q, num_splits]
    T* __restrict__ out_ptr,                // [B, H_q, D]
    int H_q,
    int num_splits
) {
    constexpr int CHUNK_D = 64;
    constexpr int NUM_CHUNKS = HEAD_DIM / CHUNK_D;

    const int hq = blockIdx.x / NUM_CHUNKS;
    const int chunk = blockIdx.x % NUM_CHUNKS;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..63
    const int d = chunk * CHUNK_D + tid;

    const int64_t lse_base = (static_cast<int64_t>(b) * H_q + hq) * num_splits;
    const int64_t out_base = (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;

    __shared__ float sLse[256];
    __shared__ float sWarpMax[2];
    __shared__ float sWarpSum[2];
    __shared__ float sM;
    __shared__ float sInvL;

    // Parallel load + local max across 64 threads (2 warps)
    float local_max = -INFINITY;
    for (int s = tid; s < num_splits; s += CHUNK_D) {
        float v = partial_lse[lse_base + s];
        sLse[s] = v;
        local_max = fmaxf(local_max, v);
    }
    local_max = warp_reduce_max(local_max);
    if ((tid & 31) == 0) {
        sWarpMax[tid >> 5] = local_max;
    }
    __syncthreads();

    if (tid == 0) {
        sM = fmaxf(sWarpMax[0], sWarpMax[1]);
    }
    __syncthreads();

    const float m_max = sM;
    float local_sum = 0.0f;
    for (int s = tid; s < num_splits; s += CHUNK_D) {
        float lse = sLse[s];
        float w = (lse > -INFINITY) ? exp2f(lse - m_max) : 0.0f;
        sLse[s] = w;
        local_sum += w;
    }
    local_sum = warp_reduce_sum(local_sum);
    if ((tid & 31) == 0) {
        sWarpSum[tid >> 5] = local_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float l_sum = sWarpSum[0] + sWarpSum[1];
        sInvL = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    const float* po_base = partial_o + lse_base * HEAD_DIM + d;
    #pragma unroll 4
    for (int s = 0; s < num_splits; ++s) {
        const float w = sLse[s];
        if (w > 0.0f) {
            acc = fmaf(w, po_base[static_cast<int64_t>(s) * HEAD_DIM], acc);
        }
    }
    out_ptr[out_base + d] = from_float<T>(acc * sInvL);
}

template <typename T, int HEAD_DIM>
void launch_paged_decode_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& kv_lens,
    torch::Tensor& out,
    torch::Tensor& partial_o,
    torch::Tensor& partial_lse,
    float sm_scale,
    int num_splits
) {
    const int B = static_cast<int>(q.size(0));
    const int H_q = static_cast<int>(q.size(1));
    const int page_size = static_cast<int>(k_cache.size(1));
    const int H_kv = static_cast<int>(k_cache.size(2));
    const int max_blocks = static_cast<int>(block_table.size(1));
    TORCH_CHECK(H_q / H_kv <= 8, "Supports GQA group size <= 8");
    TORCH_CHECK(num_splits <= 256, "num_splits must be <= 256");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // [导读] 选择不同的计算几何。同一份逻辑页表下，D128 的一步扫 32 个位置，D256 仍扫 16 个。
    dim3 grid1(num_splits, H_kv, B);
    dim3 block1(256);
    if constexpr (HEAD_DIM == 128) {
        flash_decoding_stage1_d128_v2_kernel<T, 32, 2><<<grid1, block1, 0, stream>>>(
            reinterpret_cast<const T*>(q.data_ptr()),
            reinterpret_cast<const T*>(k_cache.data_ptr()),
            reinterpret_cast<const T*>(v_cache.data_ptr()),
            block_table.data_ptr<int32_t>(),
            kv_lens.data_ptr<int32_t>(),
            partial_o.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            reinterpret_cast<T*>(out.data_ptr()),
            H_q,
            H_kv,
            page_size,
            max_blocks,
            num_splits,
            sm_scale * kLog2e
        );
    } else {
        flash_decoding_stage1_v4_kernel<T, HEAD_DIM, 16, 2><<<grid1, block1, 0, stream>>>(
            reinterpret_cast<const T*>(q.data_ptr()),
            reinterpret_cast<const T*>(k_cache.data_ptr()),
            reinterpret_cast<const T*>(v_cache.data_ptr()),
            block_table.data_ptr<int32_t>(),
            kv_lens.data_ptr<int32_t>(),
            partial_o.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            reinterpret_cast<T*>(out.data_ptr()),
            H_q,
            H_kv,
            page_size,
            max_blocks,
            num_splits,
            sm_scale * kLog2e
        );
    }

    if (num_splits > 1) {
        constexpr int NUM_CHUNKS = HEAD_DIM / 64;
        dim3 grid2(H_q * NUM_CHUNKS, B);
        dim3 block2(64);
        flash_decoding_stage2_v4_kernel<T, HEAD_DIM><<<grid2, block2, 0, stream>>>(
            partial_o.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            reinterpret_cast<T*>(out.data_ptr()),
            H_q,
            num_splits
        );
    }
}

void paged_decode_fwd_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& kv_lens,
    torch::Tensor& out,
    torch::Tensor& partial_o,
    torch::Tensor& partial_lse,
    double sm_scale,
    int64_t num_splits
) {
    TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous(), "Tensors must be contiguous");
    const int D = static_cast<int>(q.size(2));
    const int page_size = static_cast<int>(k_cache.size(1));
    TORCH_CHECK(page_size == 16 || page_size == 64, "page_size must be 16 or 64");
    TORCH_CHECK(D == 128 || D == 256, "head_dim must be 128 or 256");

    if (q.scalar_type() == at::ScalarType::BFloat16) {
        if (D == 256) {
            launch_paged_decode_impl<__nv_bfloat16, 256>(
                q, k_cache, v_cache, block_table, kv_lens, out, partial_o, partial_lse,
                static_cast<float>(sm_scale), static_cast<int>(num_splits));
        } else {
            launch_paged_decode_impl<__nv_bfloat16, 128>(
                q, k_cache, v_cache, block_table, kv_lens, out, partial_o, partial_lse,
                static_cast<float>(sm_scale), static_cast<int>(num_splits));
        }
    } else if (q.scalar_type() == at::ScalarType::Half) {
        if (D == 256) {
            launch_paged_decode_impl<__half, 256>(
                q, k_cache, v_cache, block_table, kv_lens, out, partial_o, partial_lse,
                static_cast<float>(sm_scale), static_cast<int>(num_splits));
        } else {
            launch_paged_decode_impl<__half, 128>(
                q, k_cache, v_cache, block_table, kv_lens, out, partial_o, partial_lse,
                static_cast<float>(sm_scale), static_cast<int>(num_splits));
        }
    } else {
        TORCH_CHECK(false, "Unsupported dtype (expected bfloat16 or float16)");
    }
}

void paged_decode_fwd_meta(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& kv_lens,
    torch::Tensor& out,
    torch::Tensor& partial_o,
    torch::Tensor& partial_lse,
    double sm_scale,
    int64_t num_splits
) {
    TORCH_CHECK(q.dim() == 3, "q must be [B, H_q, D]");
    TORCH_CHECK(out.sizes() == q.sizes(), "out shape must match q");
}

} // namespace cute_fd

TORCH_LIBRARY(cute_flashdecoding, m) {
    m.def(
        "paged_decode_fwd(Tensor q, Tensor k_cache, Tensor v_cache, "
        "Tensor block_table, Tensor kv_lens, Tensor(a!) out, "
        "Tensor(b!) partial_o, Tensor(c!) partial_lse, "
        "float sm_scale, int num_splits) -> ()"
    );
}

TORCH_LIBRARY_IMPL(cute_flashdecoding, CUDA, m) {
    m.impl("paged_decode_fwd", &cute_fd::paged_decode_fwd_cuda);
}

TORCH_LIBRARY_IMPL(cute_flashdecoding, Meta, m) {
    m.impl("paged_decode_fwd", &cute_fd::paged_decode_fwd_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
