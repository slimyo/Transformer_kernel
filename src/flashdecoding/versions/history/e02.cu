// [导读] E02 · 将块的第二维从 Q 头改为 KV 头。八个 warp 共用 K 和 V，各自累加一个头。
// [导读] 旧提交 1874005，正文保留原样。只新增带 [导读] 的行。对照和独立运行见本目录 README.md。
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

template <typename T>
__device__ __forceinline__ float to_float(T x);

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half x) {
    return __half2float(x);
}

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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// ============================================================================
// E02 Stage-1: GQA 8:1 Head-Group KV Reuse + 2-Stage cp.async CuTe TiledCopy
//              + CuTe Swizzle<3,3,3> Shared Memory
//   - Grid: (num_splits, H_kv, B), Block: 256 threads (8 warps = 1 warp/Q-head)
//   - Loads K/V ONCE per KV head group -> 8x DRAM traffic reduction vs E01
//   - 2-stage async pipeline overlaps GMEM->SMEM with warp-local FP32 compute
// ============================================================================
template <typename T, int HEAD_DIM, int BLOCK_N = 16, int STAGES = 2>
__global__ void __launch_bounds__(256, 2)
flash_decoding_stage1_v2_kernel(
    const T* __restrict__ q_ptr,            // [B, H_q, D]
    const T* __restrict__ k_cache_ptr,      // [num_pages, page_size, H_kv, D] (NHD)
    const T* __restrict__ v_cache_ptr,      // [num_pages, page_size, H_kv, D] (NHD)
    const int32_t* __restrict__ block_table,// [B, max_blocks]
    const int32_t* __restrict__ kv_lens,    // [B]
    float* __restrict__ partial_o,          // [B, H_q, num_splits, D]
    float* __restrict__ partial_lse,        // [B, H_q, num_splits]
    int H_q,
    int H_kv,
    int page_size,
    int max_blocks,
    int num_splits,
    float sm_scale
) {
    constexpr int NUM_THREADS = 256;
    constexpr int NUM_WARPS = 8;
    constexpr int ELEMS_PER_LANE = HEAD_DIM / 32; // 8 for D=256, 4 for D=128

    const int split_idx = blockIdx.x;
    const int hkv = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    // [导读] 先做整除。以头 13、G=8 为例，KV 头 1 的 warp 5 负责它。组小于 8 时其余 warp 仍要参加搬运与屏障。
    const int gqa_group = H_q / H_kv;
    const int hq_base = hkv * gqa_group;
    const int hq = hq_base + warp_id;
    const bool warp_active = (warp_id < gqa_group);

    const int kv_len = kv_lens[b];
    const int total_tiles = (kv_len + BLOCK_N - 1) / BLOCK_N;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int tile_start = split_idx * tiles_per_split;
    const int tile_end = min(tile_start + tiles_per_split, total_tiles);

    if (tile_start >= tile_end) {
        if (warp_active && lane_id == 0) {
            const int64_t lse_offset =
                (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
            partial_lse[lse_offset] = -INFINITY;
        }
        return;
    }

    // [导读] 这里首次出现两个槽位的流水。K、V 各两个槽，与 Split-KV 算法的两次发射是两个独立概念。
    // 2-stage Swizzled Shared Memory: 2 * 2 * 16 * 256 * 2B = 32 KiB for D=256
    __shared__ alignas(16) T sK_raw[STAGES][BLOCK_N * HEAD_DIM];
    __shared__ alignas(16) T sV_raw[STAGES][BLOCK_N * HEAD_DIM];

    // CuTe Swizzle<3, 3, 3> eliminates smem bank conflicts on 128-bit/64-bit loads
    // [导读] composition(f,g) 先算 g，再算 f。令 x=r·D+c，Swizzle<3,3,3> 得 x xor ((x>>3)&56)。
    // [导读] 保持最低三位不动，八个 BF16 仍连续。是否减少 bank 冲突需对照具体指令和计数器。
    auto smem_layout = composition(
        Swizzle<3, 3, 3>{},
        make_layout(
            make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
            make_stride(Int<HEAD_DIM>{}, Int<1>{})
        )
    );

    // CuTe 128-bit async copy atom (GMEM -> SMEM bypassing registers)
    constexpr int THR_D = HEAD_DIM / 8;         // 32 for D=256, 16 for D=128
    constexpr int THR_N = NUM_THREADS / THR_D;  // 8 for D=256, 16 for D=128
    // [导读] D256 时线程布局 (8,32):(32,1)，值布局 (1,8)。同一 tid 读 r 和 r+8，覆盖 16 行。
    auto tiled_copy = make_tiled_copy(
        Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, T>{},
        make_layout(make_shape(Int<THR_N>{}, Int<THR_D>{}), make_stride(Int<THR_D>{}, Int<1>{})),
        make_layout(make_shape(Int<1>{}, Int<8>{}))
    );
    auto thr_copy = tiled_copy.get_slice(tid);

    // Preload Q into registers (warp_id owns Q head hq)
    float q_reg[ELEMS_PER_LANE];
    float o_acc[ELEMS_PER_LANE];
    float m_i = -INFINITY;
    float l_i = 0.0f;

    if (warp_active) {
        const T* q_head = q_ptr + (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;
        load_vec_to_float<T>(q_head + lane_id * ELEMS_PER_LANE, q_reg, ELEMS_PER_LANE);
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            q_reg[i] *= sm_scale;
            o_acc[i] = 0.0f;
        }
    }

    const int64_t page_stride = static_cast<int64_t>(page_size) * H_kv * HEAD_DIM;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * HEAD_DIM;
    auto gmem_layout = make_layout(
        make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
        make_stride(tok_stride, Int<1>{})
    );

    // [导读] 页表只决定源指针。partition_S 读带头距的池，partition_D 把逻辑列写入异或后的共享槽。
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

    // Prologue: prefetch first tile into stage 0
    issue_tile_copy(tile_start, 0);

    // [导读] 序言已提交首块。若又提交下一块，wait<1> 允许最新组在途。最后一轮没有新组，必须等到 0。
    // [导读] 等待只管本线程提交的组，CTA 屏障才允许不同 warp 跨线程消费。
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

            // 1. Compute all valid_n <= 16 QK dot products in FP32
            // [导读] 一个 warp 独占完整头。xor 归约后每条 lane 都持有完整点积，16 个分数也因此被重复保留。
            float scores[BLOCK_N];
            float m_tile = -INFINITY;
            const int col_base = lane_id * ELEMS_PER_LANE;

            #pragma unroll
            for (int n = 0; n < BLOCK_N; ++n) {
                if (n < valid_n) {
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
                } else {
                    scores[n] = -INFINITY;
                }
            }

            // [导读] 此版使用自然指数。各头的 m、l 和分子互相独立，共享的是 KV 输入。
            // 2. Tile-level Online Softmax rescaling (1 rescale per tile!)
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            #pragma unroll
            for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                o_acc[i] *= alpha;
            }
            float l_tile = 0.0f;
            #pragma unroll
            for (int n = 0; n < BLOCK_N; ++n) {
                if (n < valid_n) {
                    const float p = expf(scores[n] - m_new);
                    l_tile += p;
                    float v_val[ELEMS_PER_LANE];
                    load_vec_to_float<T>(&sV(n, col_base), v_val, ELEMS_PER_LANE);
                    #pragma unroll
                    for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                        o_acc[i] = fmaf(p, v_val[i], o_acc[i]);
                    }
                }
            }
            m_i = m_new;
            l_i = l_i * alpha + l_tile;
        }

        __syncthreads();
        cur_stage = next_stage;
    }

    // Epilogue: vectorized float4 stores of normalized partial_o and exact partial_lse
    if (warp_active) {
        const int64_t lse_offset =
            (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
        const int64_t po_offset = lse_offset * HEAD_DIM;
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const int col_base = lane_id * ELEMS_PER_LANE;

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
            partial_lse[lse_offset] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
        }
    }
}

// ============================================================================
// Stage-2: Online Softmax Reduction Merge (V1 baseline kept for E02 isolation)
// ============================================================================
// [导读] 仍保留 E01 的逐列扫描。此处观察新增的组内共享，先别把归并的后续改进算进来。
template <typename T, int HEAD_DIM>
__global__ void flash_decoding_stage2_v1_kernel(
    const float* __restrict__ partial_o,    // [B, H_q, num_splits, D]
    const float* __restrict__ partial_lse,  // [B, H_q, num_splits]
    T* __restrict__ out_ptr,                // [B, H_q, D]
    int H_q,
    int num_splits
) {
    constexpr int NUM_THREADS = 128;
    constexpr int ELEMS_PER_THREAD_D = HEAD_DIM / NUM_THREADS;

    const int hq = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t lse_base = (static_cast<int64_t>(b) * H_q + hq) * num_splits;
    const int64_t out_base = (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;

    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, partial_lse[lse_base + s]);
    }

    float l_sum = 0.0f;
    float o_acc[ELEMS_PER_THREAD_D];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD_D; ++i) {
        o_acc[i] = 0.0f;
    }

    for (int s = 0; s < num_splits; ++s) {
        const float lse = partial_lse[lse_base + s];
        if (lse > -INFINITY) {
            const float w = expf(lse - m_max);
            l_sum += w;
            const float* po = partial_o + (lse_base + s) * HEAD_DIM;
            #pragma unroll
            for (int i = 0; i < ELEMS_PER_THREAD_D; ++i) {
                const int d = tid + i * NUM_THREADS;
                o_acc[i] += w * po[d];
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD_D; ++i) {
        const int d = tid + i * NUM_THREADS;
        out_ptr[out_base + d] = from_float<T>(o_acc[i] * inv_l);
    }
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
    TORCH_CHECK(H_q / H_kv <= 8, "E02 supports GQA group size <= 8");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // [导读] 网格第二维已缩小到 H_kv。同 S 下 CTA 少了 G 倍，下一步必须重新评估切分数。
    dim3 grid1(num_splits, H_kv, B);
    dim3 block1(256);
    flash_decoding_stage1_v2_kernel<T, HEAD_DIM, 16, 2><<<grid1, block1, 0, stream>>>(
        reinterpret_cast<const T*>(q.data_ptr()),
        reinterpret_cast<const T*>(k_cache.data_ptr()),
        reinterpret_cast<const T*>(v_cache.data_ptr()),
        block_table.data_ptr<int32_t>(),
        kv_lens.data_ptr<int32_t>(),
        partial_o.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        H_q,
        H_kv,
        page_size,
        max_blocks,
        num_splits,
        sm_scale
    );

    dim3 grid2(H_q, B);
    dim3 block2(128);
    flash_decoding_stage2_v1_kernel<T, HEAD_DIM><<<grid2, block2, 0, stream>>>(
        partial_o.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        reinterpret_cast<T*>(out.data_ptr()),
        H_q,
        num_splits
    );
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
