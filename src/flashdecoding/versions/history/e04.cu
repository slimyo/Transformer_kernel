// [导读] E04 · 将分数转到共享内存，缩短加载到 FMA 的寄存器生存期，再并行计算段权重。
// [导读] 旧提交 fc0cb14，正文保留原样。只新增带 [导读] 的行。对照和独立运行见本目录 README.md。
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
// [导读] 对照 E03 的四组 k 临时数组，沿 dot_packed 和 fma_packed 观察打包字何时解包、何时被消费。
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
    // [导读] 8×16×4=512 B。每个 warp 独占一行分数，换回每线程持有 16 个 FP32 的空间。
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
    // [导读] 仍然让八个 warp 搬同一份 16×D tile。修改分数的拥有者不要求更改全局页表。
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
            // [导读] 同一头的 lane 共享最大值。一对点积完成后，lane 0 写两个分数，随后同步这一整个 warp。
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
                // [导读] 只发布本 warp 的分数。跨 warp 交接的 K/V 仍由外层 CTA 屏障保护。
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
                    // [导读] 从 sScore 取回权重，接着解包 V 并累加。少用寄存器的代价是共享访问和广播。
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
// E04 Stage-2: Warp-Parallel LSE + 64-CTA Coalesced Merge (~3-4 us!)
// ============================================================================
template <typename T, int HEAD_DIM>
// [导读] 第二核 64 线程拆成两个 warp。先各自产生一个最大值，再由线程 0 合成整头最大值。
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
    // [导读] tid 负责 s=tid+64k。没有段的线程以负无穷参加最大值归约，不能提前退出。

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
    // [导读] 在同样的分工上把 z 覆写成权重，各 warp 先给出局部和，两个局部和合起来才是公共分母。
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
    // [导读] 读回公共的倒数后切换所有权。tid 负责一列，沿 split 轴扫所有有效向量。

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

    dim3 grid1(num_splits, H_kv, B);
    dim3 block1(256);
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
