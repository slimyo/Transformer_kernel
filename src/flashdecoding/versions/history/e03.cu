// [导读] E03 · 让不同点积交错执行，用 exp2 和按 64 列分块的合并核缩短依赖。
// [导读] 旧提交 71fdd01，正文保留原样。只新增带 [导读] 的行。对照和独立运行见本目录 README.md。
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

// [导读] 以 2 为底时先把 score 乘 log₂(e)。部分 LSE 和归并指数必须一起换底。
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

template <typename T>
__device__ __forceinline__ void load_vec_to_float(const T* ptr, float* dst, int count);

template <>
__device__ __forceinline__ void load_vec_to_float<__nv_bfloat16>(
    const __nv_bfloat16* ptr, float* dst, int count
) {
    if (count == 8) {
        uint4 v = *reinterpret_cast<const uint4*>(ptr);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p2[i]);
            dst[2 * i]     = f.x;
            dst[2 * i + 1] = f.y;
        }
    } else {
        uint2 v = *reinterpret_cast<const uint2*>(ptr);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float2 f = __bfloat1622float2(p2[i]);
            dst[2 * i]     = f.x;
            dst[2 * i + 1] = f.y;
        }
    }
}

template <>
__device__ __forceinline__ void load_vec_to_float<__half>(
    const __half* ptr, float* dst, int count
) {
    if (count == 8) {
        uint4 v = *reinterpret_cast<const uint4*>(ptr);
        const __half2* p2 = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(p2[i]);
            dst[2 * i]     = f.x;
            dst[2 * i + 1] = f.y;
        }
    } else {
        uint2 v = *reinterpret_cast<const uint2*>(ptr);
        const __half2* p2 = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float2 f = __half22float2(p2[i]);
            dst[2 * i]     = f.x;
            dst[2 * i + 1] = f.y;
        }
    }
}

// Fast 4-way interleaved warp sum reduction (4x ILP on SHFL, slashes wait stall)
__device__ __forceinline__ void warp_reduce_sum4(float& a, float& b, float& c, float& d) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffff, a, offset);
        b += __shfl_xor_sync(0xffffffff, b, offset);
        c += __shfl_xor_sync(0xffffffff, c, offset);
        d += __shfl_xor_sync(0xffffffff, d, offset);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// ============================================================================
// E03 Stage-1: 4-way ILP K/V Prefetch + Interleaved SHFL + exp2f Online Softmax
//              + 3-CTA/SM Occupancy (__launch_bounds__(256, 3)) + 70-SM Wave Splits
// ============================================================================
template <typename T, int HEAD_DIM, int BLOCK_N = 16, int STAGES = 2>
__global__ void __launch_bounds__(256, 3)
flash_decoding_stage1_v3_kernel(
    const T* __restrict__ q_ptr,            // [B, H_q, D]
    const T* __restrict__ k_cache_ptr,      // [num_pages, page_size, H_kv, D] (NHD)
    const T* __restrict__ v_cache_ptr,      // [num_pages, page_size, H_kv, D] (NHD)
    const int32_t* __restrict__ block_table,// [B, max_blocks]
    const int32_t* __restrict__ kv_lens,    // [B]
    float* __restrict__ partial_o,          // [B, H_q, num_splits, D]
    float* __restrict__ partial_lse,        // [B, H_q, num_splits]
    T* __restrict__ direct_out,             // [B, H_q, D] (used when num_splits == 1)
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

    // [导读] 分段单位仍为 16 行。S=1 时非空输入直接写最终 O，多段才需要第二个核。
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

    // CuTe Swizzle<3, 3, 3> for zero bank-conflict 128-bit/64-bit smem access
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
        load_vec_to_float<T>(q_head + col_base, q_reg, ELEMS_PER_LANE);
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            // [导读] 先缩放 Q，所有 K 共用。若调用方又在 sm_scale 里乘 log₂(e)，结果会被重复缩放。
            q_reg[i] *= sm_scale_log2; // pre-multiplied by log2(e) for single-inst exp2f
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

            // [导读] 16 个分数与四份 K、常驻 Q、O 的生命周期交叠。把每份临时值最后一次读取标在循环上。
            float scores[BLOCK_N];
            float m_tile = -INFINITY;

            if (valid_n == BLOCK_N) {
                // [导读] 四条独立点积交错，某条链在等数据时可以推进另一条。代价是同时存活的中间值增加。
                // Fast full-tile path: 4-way ILP K loads + 4-way interleaved warp_reduce_sum4
                #pragma unroll
                for (int g = 0; g < BLOCK_N; g += 4) {
                    float k0[ELEMS_PER_LANE], k1[ELEMS_PER_LANE];
                    float k2[ELEMS_PER_LANE], k3[ELEMS_PER_LANE];
                    load_vec_to_float<T>(&sK(g + 0, col_base), k0, ELEMS_PER_LANE);
                    load_vec_to_float<T>(&sK(g + 1, col_base), k1, ELEMS_PER_LANE);
                    load_vec_to_float<T>(&sK(g + 2, col_base), k2, ELEMS_PER_LANE);
                    load_vec_to_float<T>(&sK(g + 3, col_base), k3, ELEMS_PER_LANE);

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                        d0 = fmaf(q_reg[i], k0[i], d0);
                        d1 = fmaf(q_reg[i], k1[i], d1);
                        d2 = fmaf(q_reg[i], k2[i], d2);
                        d3 = fmaf(q_reg[i], k3[i], d3);
                    }
                    warp_reduce_sum4(d0, d1, d2, d3);
                    scores[g + 0] = d0;
                    scores[g + 1] = d1;
                    scores[g + 2] = d2;
                    scores[g + 3] = d3;
                    m_tile = fmaxf(m_tile, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                }

                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    o_acc[i] *= alpha;
                }
                float l_tile = 0.0f;
                // [导读] PV 每次读两行，仍共享同一个新最大值。边界路径只访问有效位置。
                // 2-way ILP V loads + single-instruction exp2f
                #pragma unroll
                for (int g = 0; g < BLOCK_N; g += 2) {
                    const float p0 = exp2f(scores[g + 0] - m_new);
                    const float p1 = exp2f(scores[g + 1] - m_new);
                    l_tile += p0 + p1;
                    float v0[ELEMS_PER_LANE], v1[ELEMS_PER_LANE];
                    load_vec_to_float<T>(&sV(g + 0, col_base), v0, ELEMS_PER_LANE);
                    load_vec_to_float<T>(&sV(g + 1, col_base), v1, ELEMS_PER_LANE);
                    #pragma unroll
                    for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                        o_acc[i] = fmaf(p0, v0[i], o_acc[i]);
                        o_acc[i] = fmaf(p1, v1[i], o_acc[i]);
                    }
                }
                m_i = m_new;
                l_i = l_i * alpha + l_tile;
            } else {
                // Tail partial-tile path (unaligned kv_len)
                for (int n = 0; n < valid_n; ++n) {
                    float k_val[ELEMS_PER_LANE];
                    load_vec_to_float<T>(&sK(n, col_base), k_val, ELEMS_PER_LANE);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                        dot = fmaf(q_reg[i], k_val[i], dot);
                    }
                    dot = warp_reduce_sum(dot);
                    scores[n] = dot;
                    m_tile = fmaxf(m_tile, dot);
                }
                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    o_acc[i] *= alpha;
                }
                float l_tile = 0.0f;
                for (int n = 0; n < valid_n; ++n) {
                    const float p = exp2f(scores[n] - m_new);
                    l_tile += p;
                    float v_val[ELEMS_PER_LANE];
                    load_vec_to_float<T>(&sV(n, col_base), v_val, ELEMS_PER_LANE);
                    #pragma unroll
                    for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                        o_acc[i] = fmaf(p, v_val[i], o_acc[i]);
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
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        // [导读] 同一个 kernel 有两种目的地址。调试 S=1 时直接看 out，不能要求临时工作区也被写满。
        if (num_splits == 1) {
            // Direct write bypass: skip Stage-2 merge completely!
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
                // Store LSE in log2 domain matching exp2f in Stage-2!
                partial_lse[lse_offset] = (l_i > 0.0f) ? (m_i + log2f(l_i)) : -INFINITY;
            }
        }
    }
}

// ============================================================================
// E03 Stage-2: High-Parallelism Vectorized Merge (D-chunked across 70 SMs!)
//   - Grid: (H_q * (HEAD_DIM / 64), B) -> e.g. 16*4 = 64 CTAs on 70 SMs!
//   - Block: 64 threads (2 warps), 1 float/thread, coalesced 64-wide reads
//   - Parallel warp-cached LSE in smem + exp2f rescaling
// ============================================================================
template <typename T, int HEAD_DIM>
// [导读] 每块只写同一头的 64 个连续输出列，D256 拆成四块。64 是列宽和线程数，块数还依赖 B、Hq。
__global__ void flash_decoding_stage2_v3_kernel(
    const float* __restrict__ partial_o,    // [B, H_q, num_splits, D]
    const float* __restrict__ partial_lse,  // [B, H_q, num_splits] (log2 domain)
    T* __restrict__ out_ptr,                // [B, H_q, D]
    int H_q,
    int num_splits
) {
    constexpr int CHUNK_D = 64;
    constexpr int NUM_CHUNKS = HEAD_DIM / CHUNK_D; // 4 for D=256, 2 for D=128

    const int hq = blockIdx.x / NUM_CHUNKS;
    const int chunk = blockIdx.x % NUM_CHUNKS;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..63
    const int d = chunk * CHUNK_D + tid;

    const int64_t lse_base = (static_cast<int64_t>(b) * H_q + hq) * num_splits;
    const int64_t out_base = (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;

    // Cache weights in smem (num_splits <= 256)
    // [导读] sLse 先收集每段 z，再原地覆盖为相对权重。最多 256 个槽，历史接口不会替调用者完整检查。
    __shared__ float sLse[256];
    __shared__ float sM;
    __shared__ float sInvL;

    for (int s = tid; s < num_splits; s += CHUNK_D) {
        sLse[s] = partial_lse[lse_base + s];
    }
    __syncthreads();
    // [导读] 这里仍由线程 0 串行做最大值和权重和，下一版用两个 warp 分担。

    if (tid == 0) {
        float m_max = -INFINITY;
        for (int s = 0; s < num_splits; ++s) {
            m_max = fmaxf(m_max, sLse[s]);
        }
        float l_sum = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float lse = sLse[s];
            float w = (lse > -INFINITY) ? exp2f(lse - m_max) : 0.0f;
            sLse[s] = w;
            l_sum += w;
        }
        sM = m_max;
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

    dim3 grid1(num_splits, H_kv, B);
    dim3 block1(256);
    flash_decoding_stage1_v3_kernel<T, HEAD_DIM, 16, 2><<<grid1, block1, 0, stream>>>(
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
        flash_decoding_stage2_v3_kernel<T, HEAD_DIM><<<grid2, block2, 0, stream>>>(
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
