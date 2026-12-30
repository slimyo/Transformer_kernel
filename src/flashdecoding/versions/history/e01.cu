// [导读] E01 · 原始 Split-KV。沿历史切段，第一核算局部均值与自然对数分母，第二核重建全行。
// [导读] 旧提交 238d405，正文保留原样。只新增带 [导读] 的行。对照和独立运行见本目录 README.md。
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>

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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// ============================================================================
// E01 Stage-1: Split-KV Paged GQA Decode Attention (CuTe V1, 1 Q-head / CTA)
//   - Genuine CuTe Tensor views + 128-bit UniversalCopy TiledCopy into Smem
//   - Grid: (num_splits, H_q, B), Block: 128 threads (4 warps)
//   - Supports D=128/256, BF16/FP16, page_size=16/64, arbitrary varlen kv_lens
// ============================================================================
// [导读] 先看 launch，再读循环。一个块只算 (请求、Q 头、段)。同组八个头各自查表并读 KV。
template <typename T, int HEAD_DIM, int BLOCK_N = 16>
__global__ void flash_decoding_stage1_v1_kernel(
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
    constexpr int NUM_THREADS = 128;
    constexpr int ELEMS_PER_THREAD_D = HEAD_DIM / NUM_THREADS; // 2 for D=256, 1 for D=128
    constexpr int ELEMS_PER_LANE = HEAD_DIM / 32;              // 8 for D=256, 4 for D=128

    const int split_idx = blockIdx.x;
    const int hq = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    // [导读] 切分单位是 16 行的 tile。先把长度向上取整为 tile 数，再对每段宽度向上取整。
    // [导读] 例如 L=65、S=3 得五块，各段分别读 2、2、1 块。S 更大时会有空段。

    const int kv_len = kv_lens[b];
    const int total_tiles = (kv_len + BLOCK_N - 1) / BLOCK_N;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int tile_start = split_idx * tiles_per_split;
    const int tile_end = min(tile_start + tiles_per_split, total_tiles);

    const int64_t lse_offset = (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
    const int64_t po_offset = lse_offset * HEAD_DIM;
    // [导读] 工作区按 (b,hq,s,d) 紧排。空段只写 z，Stage 2 必须先判断 z，再读局部 O。

    if (tile_start >= tile_end) {
        if (tid == 0) {
            partial_lse[lse_offset] = -INFINITY;
        }
        return;
    }

    const int gqa_group = H_q / H_kv;
    const int hkv = hq / gqa_group;

    // Shared memory layout: sK [BLOCK_N, HEAD_DIM], sV [BLOCK_N, HEAD_DIM], sScore [BLOCK_N], sAlpha
    __shared__ alignas(16) T sK_raw[BLOCK_N * HEAD_DIM];
    __shared__ alignas(16) T sV_raw[BLOCK_N * HEAD_DIM];
    __shared__ float sScore[BLOCK_N];
    __shared__ float sAlpha;
    __shared__ float sM;
    __shared__ float sL;
    // [导读] 这里的 layout 是 (行,列) → 元素偏移。shape 只给范围，stride=(D,1) 才决定行主序。

    // CuTe shared-memory tensor views (Row-Major [BLOCK_N, HEAD_DIM])
    auto smem_layout = make_layout(
        make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
        make_stride(Int<HEAD_DIM>{}, Int<1>{})
    );
    auto sK = make_tensor(make_smem_ptr(sK_raw), smem_layout);
    auto sV = make_tensor(make_smem_ptr(sV_raw), smem_layout);
    // [导读] 线程坐标 (r,c) 的编号是 r·THR_D+c，值布局 (1,8) 让一条线程取同一行的八个相邻数。
    // [导读] D256 时 128 条线程只覆盖四行，分区会沿 16 行重复四次，每次跳四行。

    // CuTe 128-bit TiledCopy: 8 BF16/FP16 elements per thread
    // Thread layout: (128 / (HEAD_DIM/8), HEAD_DIM/8) = (4, 32) for D=256, (8, 16) for D=128
    constexpr int THR_D = HEAD_DIM / 8;
    constexpr int THR_N = NUM_THREADS / THR_D;
    auto tiled_copy = make_tiled_copy(
        Copy_Atom<UniversalCopy<uint128_t>, T>{},
        make_layout(make_shape(Int<THR_N>{}, Int<THR_D>{}), make_stride(Int<THR_D>{}, Int<1>{})),
        make_layout(make_shape(Int<1>{}, Int<8>{}))
    );
    auto thr_copy = tiled_copy.get_slice(tid);
    // [导读] 点积换成 (lane,i) → lane·(D/32)+i。四个 warp 都需要同一份 Q，故这里按 lane 取列。

    // Load Q into registers for warp QK dot product (ELEMS_PER_LANE floats/lane)
    const T* q_head = q_ptr + (static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM;
    float q_reg[ELEMS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_LANE; ++i) {
        q_reg[i] = to_float(q_head[lane_id * ELEMS_PER_LANE + i]) * sm_scale;
    }

    // Running output accumulator: ELEMS_PER_THREAD_D floats per thread across D
    float o_acc[ELEMS_PER_THREAD_D];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD_D; ++i) {
        o_acc[i] = 0.0f;
    }

    if (tid == 0) {
        sM = -INFINITY;
        sL = 0.0f;
    }
    __syncthreads();

    // [导读] 先查页表再做仿射寻址。NHD 的同头相邻 token 跨过全部 KV 头，行距是 H_kv·D。
    const int64_t page_stride = static_cast<int64_t>(page_size) * H_kv * HEAD_DIM;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * HEAD_DIM;

    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
        const int tok_start = tile_idx * BLOCK_N;
        const int valid_n = min(BLOCK_N, kv_len - tok_start);
        const int page_logical = tok_start / page_size;
        const int page_offset = tok_start % page_size; // always aligned because page_size in {16, 64} and BLOCK_N=16
        const int phys_page = block_table[b * max_blocks + page_logical];

        const int64_t base_kv = static_cast<int64_t>(phys_page) * page_stride
                              + static_cast<int64_t>(page_offset) * tok_stride
                              + static_cast<int64_t>(hkv) * HEAD_DIM;

        // CuTe global-memory tensor views for this [BLOCK_N, HEAD_DIM] slice inside the physical page
        auto gmem_layout = make_layout(
            make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
            make_stride(tok_stride, Int<1>{})
        );
        auto gK = make_tensor(make_gmem_ptr(k_cache_ptr + base_kv), gmem_layout);
        auto gV = make_tensor(make_gmem_ptr(v_cache_ptr + base_kv), gmem_layout);

        // [导读] partition_S/D 把同一份线程分工施加到不同步长的源与目标，结果按向量槽和重复次数索引。
        auto tKgK = thr_copy.partition_S(gK);
        auto tKsK = thr_copy.partition_D(sK);
        auto tVgV = thr_copy.partition_S(gV);
        auto tVsV = thr_copy.partition_D(sV);

        // Vectorized 128-bit CuTe copy (all BLOCK_N rows are in-bounds of physical page)
        copy(tiled_copy, tKgK, tKsK);
        copy(tiled_copy, tVgV, tVsV);
        __syncthreads();

        // [导读] warp w 算行 4w 到 4w+3，lane 0 发布每行分数。D256 下第 9 行第 44 列由 warp 2、lane 5 参与。
        // Each of the 4 warps computes 4 tokens' QK dot products in FP32
        constexpr int TOK_PER_WARP = BLOCK_N / 4; // 4
        #pragma unroll
        for (int j = 0; j < TOK_PER_WARP; ++j) {
            const int n = warp_id * TOK_PER_WARP + j;
            if (n < valid_n) {
                float dot = 0.0f;
                const T* k_row = sK_raw + n * HEAD_DIM + lane_id * ELEMS_PER_LANE;
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    dot += q_reg[i] * to_float(k_row[i]);
                }
                dot = warp_reduce_sum(dot);
                if (lane_id == 0) {
                    sScore[n] = dot;
                }
            }
        }
        // [导读] 先把所有分数发布给 tid 0，再由它统一换尺度。sAlpha 同时作用于旧分母和每列的旧分子。
        __syncthreads();

        // Online softmax update in FP32 (thread 0 over valid_n <= 16 scores)
        if (tid == 0) {
            float m_tile = -INFINITY;
            for (int n = 0; n < valid_n; ++n) {
                m_tile = fmaxf(m_tile, sScore[n]);
            }
            float m_old = sM;
            float m_new = fmaxf(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float l_tile = 0.0f;
            for (int n = 0; n < valid_n; ++n) {
                float p = expf(sScore[n] - m_new);
                sScore[n] = p;
                l_tile += p;
            }
            sM = m_new;
            sL = sL * alpha + l_tile;
            sAlpha = alpha;
        }
        __syncthreads();

        // [导读] PV 换成按输出列分工。每人写 d=tid+128i，因而第 44 列交给 tid 44，点积分工已经结束。
        // Rescale o_acc and accumulate P * V cooperatively across all 128 threads
        const float alpha = sAlpha;
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD_D; ++i) {
            o_acc[i] *= alpha;
        }
        for (int n = 0; n < valid_n; ++n) {
            const float p = sScore[n];
            const T* v_row = sV_raw + n * HEAD_DIM;
            #pragma unroll
            for (int i = 0; i < ELEMS_PER_THREAD_D; ++i) {
                const int d = tid + i * NUM_THREADS;
                o_acc[i] += p * to_float(v_row[d]);
            }
        }
        __syncthreads();
    }

    // Write normalized partial output O_s and exact log-sum-exp LSE_s = m + log(l)
    // [导读] 每段归一化一次。z=ln(sum(exp(score))) 足以恢复段间的相对质量，不需要存整张分数矩阵。
    const float inv_l = (sL > 0.0f) ? (1.0f / sL) : 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD_D; ++i) {
        const int d = tid + i * NUM_THREADS;
        partial_o[po_offset + d] = o_acc[i] * inv_l;
    }
    if (tid == 0) {
        partial_lse[lse_offset] = (sL > 0.0f) ? (sM + logf(sL)) : -INFINITY;
    }
}

// ============================================================================
// [导读] Stage 2 用同一 CUDA 流上的下一次发射建立全网格依赖。这里没有双槽异步流水。
// E01 Stage-2: Online Softmax Reduction Merge
//   - Grid: (H_q, B), Block: 128 threads
// ============================================================================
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

    // [导读] 所有输出列都重复查找最大 z。E03 会让同一块协作，E04 再并行归约这些权重。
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
        // [导读] z 为负无穷时跳过，避免零权重乘未写过的 NaN。全为空则 inv_l=0。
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

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    dim3 grid1(num_splits, H_q, B);
    dim3 block1(128);
    flash_decoding_stage1_v1_kernel<T, HEAD_DIM, 16><<<grid1, block1, 0, stream>>>(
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
    // Pure shape/dtype validation for Meta / FakeTensor (torch.compile fullgraph=True)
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
