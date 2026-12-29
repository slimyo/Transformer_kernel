// Paged GQA FlashDecoding  ·  从输出所有权读这份代码
// 输入 Q[B,Hq,D]，每个头只有一行查询。K、V 在物理池 [page,page_size,Hkv,D]。
// 调用方保证整组头共享同一段有效历史，页表已准备好，kv_lens[b] 只包含可见位置。
// 读法与 FlashAttention DSL 前向相同：先定 tile 与分区，再追踪预取、QK、在线更新、PV 和收尾。
// 这里沿历史切分。Stage 1 的一个 CTA 负责 (split,hkv,b)，全组共读一份 KV。
//   同型 D256 → stage1_v4：一个 warp 一个头，32 个 lane 合作一条点积。
//   同型 D128 → stage1_d128_v2：一个 warp 一个头，两个半 warp 分算偶数、奇数 token。
//   E4M3 缓存 → fp8_stage1_mma：一个 warp 算一组头的 16 个 token，需要先在 CTA 内合并。
// 跨 CTA 接口统一为 (partial_o, partial_lse) = (u/l, m+log2(l))，均为 FP32。
// S=1 直接写最终输出。S>1 再由 Stage 2 合并。流水中的 stage 是共享内存槽号，与 S 无关。
// 建议手算 B=4,Hq/Hkv=32/4,D=128,L=131072,page_size=16；见 doc/study/S04 至 S06。
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/atom/mma_atom.hpp>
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

// ==================== 元素类型与寄存器打包 ====================
// 一条转换消费相邻的两个 E4M3 字节，产生一个装着两个 half 的 32 位操作数。
// 有限 E4M3 值能精确扩到 FP16；原始 KV 量化时的舍入、Q/P 转 half 的舍入仍然存在。
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t fp8x2) {
    uint32_t f16x2;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(fp8x2));
    return f16x2;
}

__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <typename QOutT>
__device__ __forceinline__ uint32_t load_q_f16x2(const QOutT* ptr);

template <>
__device__ __forceinline__ uint32_t load_q_f16x2<__half>(const __half* ptr) {
    return __ldg(reinterpret_cast<const uint32_t*>(ptr));
}

template <>
__device__ __forceinline__ uint32_t load_q_f16x2<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(ptr));
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
    __half2 h = __float22half2_rn(f);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// 同型路径把每个 lane 的 Q 留在 FP32 寄存器中。K/V 按 uint4 或 uint2 取入，
// 拆成两元素一组就立即使用，缩短中间值从定义到最后一次使用的距离。
// 检查是否真的没有 spill，要看具体编译的 ptxas 输出与 local 访存。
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

// PV 复用相同的列分工。p 是当前参考最大值下的权重，先累加分子，最后只除一次。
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

// 把 sm_scale × log2(e) 乘在跨 tile 复用的 Q 上。D128 两个半 warp 各需完整的 Q。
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

// ==================== 三种通信范围 ====================
// offset=8,4,2,1 不改变 lane 的第 4 位，故两半的点积互不混合；全 warp 求和还要 offset=16。
// sum2 在同一次循环交错两条独立加法链。所有被 0xffffffff 选中的 lane 都要执行 shuffle。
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

// src_bytes 只取 16 或 0。后一种仍然写完整 16 B 的零，避免下一轮读到旧槽内容。
// 填零保护 V 的乘法；K 对应的无效分数还得另行屏蔽，因为 exp2(0)=1。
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
// E04 · Stage 1 同型通用路径，当前 launcher 在 D=256 时走这里
// 读完一块的 16 个分数留在每 warp 独占的 sScore 行，避免 32 个 lane 各留整套分数。
// __launch_bounds__ 给编译器资源约束，实际驻留 CTA 数还受寄存器、共享内存等限制。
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

    // (0) 拆分所有权。warp_id 是组内 Q 头；组不足 8 时，闲置 warp 仍参与协作搬运。
    const int split_idx = blockIdx.x;
    const int hkv = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int gqa_group = H_q / H_kv;
    const int hq = hkv * gqa_group + warp_id;
    const bool warp_active = (warp_id < gqa_group);

    // plan 给整个 batch 同一分段数，具体起止按本请求的真实长度重算。边界单位是 tile。
    const int kv_len = kv_lens[b];
    const int total_tiles = (kv_len + BLOCK_N - 1) / BLOCK_N;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int tile_start = split_idx * tiles_per_split;
    const int tile_end = min(tile_start + tiles_per_split, total_tiles);

    // 空段全 CTA 一起退出。只写 LSE=-∞，partial_o 可能仍是旧数据，合并时必须跳过它。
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
    __shared__ float sScore[8][BLOCK_N];  // 8 × 16 × 4 B

    // (1) 同一逻辑坐标有两个布局。共享内存紧排后再 swizzle，全局相邻行相隔 Hkv×D。
    // D256 时一行 32 个 16 B 向量，256 人每趟搬 8 行，两趟搬完整个 tile。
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

    // (2) 查一次页表即够：16 行 tile 对齐到 16，允许的页长 16/64 都整除成若干块。
    // 末页在物理池中整页分配，通用路径仍搬完整 tile，下面只对 valid_n 个位置做点积和 PV。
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

    // (3) 序言填槽 0。稳态先提交下一槽，再 wait<1> 留最新一组在途；末轮没有预取，须排空。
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
            // (4) 满块两行并行。归约后各 lane 拿到相同分数，lane 0 写一次；__syncwarp
            // 让其余 lane 随后能读本 warp 的 sScore。不同 warp 的分数行互不重叠。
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

                // (5) 令 u=o_acc。先做 u←alpha·u，再做 u←u+ΣpV。l_i 的旧值也按同一比例缩放。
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
                // 尾块禁止读取无效的 V。即便令 p=0，0×NaN 也可能污染结果。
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

        // 入口屏障保证当前数据可读，这里的出口屏障保证慢 warp 已经读完，旧槽可以复用。
        __syncthreads();
        cur_stage = next_stage;
    }

    // (6) 每个 lane 独占一段输出列。单段转回 T；多段保留 FP32，让后续合并只舍入一次。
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
// E05a · Stage 1 同型 D128 特化
// 推导分工：16 B / 2 B = 8 维，128 / 8 = 16 个 lane。一个 warp 并行两条点积。
// 保持 K 或 V 每槽 8 KiB，可将块高从 16 增到 32，恰好每个 lane 保存一个分数。
// ============================================================================
template <typename T, int BLOCK_N = 32, int STAGES = 2>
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

    // (0) 用 block=(1,2,1)、tid=179 跟一遍：warp=5，lane=19，half=1，sub_lane=3。
    // 组大小为 8 时它算头 21 的列 24..31。它负责搬哪些行由另一个布局决定。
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

    // 多段时，一个请求可能只有首段非空。退出条件对整个 CTA 一致，不会漏掉后面的屏障。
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

    // (1) 逻辑行有 128 个半精度数。swizzle 以元素偏移的 bit[6:9) 异或 bit[3:6)，
    // 保持低 3 位不动。此处每行 256 B，不能照抄 D64 中“组号 xor 行号”的简化式。
    auto smem_layout = composition(
        Swizzle<3, 3, 3>{},
        make_layout(
            make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
            make_stride(Int<HEAD_DIM>{}, Int<1>{})
        )
    );

    // 线程布局 (16,16):(16,1)，值布局 (1,8)。tid=179 的搬运坐标是行 11、列 24..31，
    // 第二趟行号加 16。搬运和消费分开排，其他 warp 可以复用同一份 KV。
    constexpr int THR_D = HEAD_DIM / 8; // 16
    constexpr int THR_N = NUM_THREADS / THR_D; // 16
    auto tiled_copy = make_tiled_copy(
        Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, T>{},
        make_layout(make_shape(Int<THR_N>{}, Int<THR_D>{}), make_stride(Int<THR_D>{}, Int<1>{})),
        make_layout(make_shape(Int<1>{}, Int<8>{}))
    );
    auto thr_copy = tiled_copy.get_slice(tid);
    const int copy_row = tid / THR_D;       // 0..15
    const int copy_col = (tid % THR_D) * 8; // 0, 8, ..., 120

    // 两个半 warp 的 q_reg 相同。o_acc 各自只算一半 token，m_i、l_i 始终覆盖两半。
    // 只数源码中最大的常驻向量，每线程有 8 个 Q 和 8 个输出标量；实际分配还包含地址与临时量。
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

    // (2) 先在连续的 smem tile 上切出两个 16×128 视图，再各自找 gmem 来源。
    // 页长 16 时相邻逻辑页可映射到任意物理页，不能让第二趟直接用第一趟地址加固定偏移。
    // 页长 64 时两趟在同一页，用不同 page_offset；tok_stride 跨过同一位置的所有 KV 头。
    auto issue_tile_copy = [&](int tile_idx, int stage) {
        const int tok_start = tile_idx * BLOCK_N;
        auto sK_full = make_tensor(make_smem_ptr(sK_raw[stage]), smem_layout);
        auto sV_full = make_tensor(make_smem_ptr(sV_raw[stage]), smem_layout);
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
            // 只剩 17 行时，第二趟仅 copy_row=0 有效；若只剩 16 行，连下一页页号都不能查。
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

    // (3) 序言与双缓冲。K0、V0、K1、V1 四个子块在一次 fence 前发出，合成一个组。
    // wait 管本线程的拷贝，barrier 让所有 warp 能消费别人的搬运结果。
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

            // (4) 点积的参与者与保管者不同。half=1 的 16 人合作算 1,3,…,31。
            // 其中 token 7 由 k=3 保管，其 K[7,24:32] 来自 tid=7×16+3=115。
            // 两条点积经半 warp 归约得到 d0,d1，最终各只在一个 lane 的 s_reg 中存活。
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
                // (5) 到这里改用整个 warp 做 max 与 sum。每个 lane 只算自己的 p_reg，
                // 32 个分数共同确定 alpha；若各半独立归一化，收尾就不能直接加分子。
                const float m_tile = warp_reduce_max(s_reg);
                const float m_new = fmaxf(m_i, m_tile);
                const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
                const float p_reg = exp2f(s_reg - m_new); // 1 SFU exp2f per lane instead of 16!
                const float l_tile = warp_reduce_sum(p_reg);
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                    o_acc[i] *= alpha;
                }
                // (6) width=16，广播源 k 是半 warp 内编号。lane 19 的 p_reg 发给 16..31，
                // 自己也接收其他奇数行权重，按列累加，不需要每个 lane 都保存整个 P。
                #pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const float p0 = __shfl_sync(0xffffffff, p_reg, k, 16);
                    const float p1 = __shfl_sync(0xffffffff, p_reg, k + 1, 16);
                    fma_packed<T, ELEMS_PER_LANE>(p0, &sV(2 * k + half_id, col_base), o_acc);
                    fma_packed<T, ELEMS_PER_LANE>(p1, &sV(2 * (k + 1) + half_id, col_base), o_acc);
                }
                m_i = m_new;
                l_i = l_i * alpha + l_tile;
            } else {
                // 例：valid_n=7 时 lane 19 没有自己的分数，但仍要给 1、3、5 号 token 算列 24..31。
                // 保留 s_reg=-∞，令 p_reg=0，仍参加所有 shuffle 与 CTA 屏障。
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

        // 所有消费者都离开 cur_stage，下一轮才可向它预取。warp_active 不能包住这道屏障。
        __syncthreads();
        cur_stage = next_stage;
    }

    if (warp_active) {
        // (7) xor 16 交换同列的两份分子。tid=179 与 163 配对，只有 163 最终写列 24..31。
        // 两半已经有完整且相同的 l_i，分母再加一次会把结果缩小一半。
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_LANE; ++i) {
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
// E05b · Stage 1 的 E4M3 路径，缓存用 FP8，MMA 输入为 FP16，累加为 FP32
// 换分工：把一组最多 8 个 Q 头填进矩阵的行。warp 划分 16 个历史位置而非单独的头。
// 于是每个 warp 都产生各个头的局部 (O,LSE2)。先在 CTA 内合并，再按需跨 split 合并。
// ============================================================================
template <typename QOutT, int HEAD_DIM, int BLOCK_N, int NUM_WARPS, int STAGES = 2>
__global__ void __launch_bounds__(NUM_WARPS * 32, 3)
flash_decoding_fp8_stage1_mma_kernel(
    const QOutT* __restrict__ q_ptr,          // [B, H_q, HEAD_DIM]
    const uint8_t* __restrict__ k_cache_ptr,  // [num_pages, page_size, H_kv, HEAD_DIM] (NHD, FP8 E4M3)
    const uint8_t* __restrict__ v_cache_ptr,  // [num_pages, page_size, H_kv, HEAD_DIM] (NHD, FP8 E4M3)
    const int32_t* __restrict__ block_table,  // [B, max_blocks]
    const int32_t* __restrict__ kv_lens,      // [B]
    float* __restrict__ partial_o,            // [B, H_q, num_splits, HEAD_DIM]
    float* __restrict__ partial_lse,          // [B, H_q, num_splits]
    QOutT* __restrict__ direct_out,           // [B, H_q, HEAD_DIM]
    int H_q,
    int H_kv,
    int page_size,
    int max_blocks,
    int num_splits,
    float sm_k_scale_log2,                    // sm_scale * k_scale * log2(e)
    float v_scale
) {
    static_assert(BLOCK_N == NUM_WARPS * 16, "Each warp owns 16 KV tokens per tile");
    static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 128 or 256");

    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int SUB_N = 16;
    constexpr int NUM_SUBS = BLOCK_N / SUB_N;
    constexpr int K_STEPS = HEAD_DIM / 16;   // 8 for D=128, 16 for D=256
    constexpr int D_GROUPS = HEAD_DIM / 32;  // 4 for D=128, 8 for D=256
    constexpr int SWIZZLE_S = (HEAD_DIM == 128) ? 3 : 4;

    // (0) lane=4g+t。g 选输出行（组内 Q 头），t 选该行的列对。
    // 作为 B 的供数者，同一个 g 则选择 K 的 token 行或 V 的列组。
    const int split_idx = blockIdx.x;
    const int hkv = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int g = lane_id >> 2;  // 0..7 (Q head index in A/C, N-row in B)
    const int t = lane_id & 3;   // 0..3 (2-elem pair index)

    const int gqa_group = H_q / H_kv;
    const int kv_len = kv_lens[b];
    const int total_tiles = (kv_len + BLOCK_N - 1) / BLOCK_N;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int tile_start = split_idx * tiles_per_split;
    const int tile_end = min(tile_start + tiles_per_split, total_tiles);

    if (tile_start >= tile_end) {
        if (tid < gqa_group && num_splits > 1) {
            const int hq = hkv * gqa_group + tid;
            const int64_t lse_offset =
                (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
            partial_lse[lse_offset] = -INFINITY;
        }
        return;
    }

    // (1) 每槽 KV 各 BLOCK_N×D 个字节，D128 用 64 行，D256 用 32 行，两槽共 32 KiB。
    // 每线程搬 16 个字节，swizzle 保留低 4 位。行长不同，异或源的起始位也随之改变。
    __shared__ alignas(128) uint8_t sK_raw[STAGES][BLOCK_N * HEAD_DIM];
    __shared__ alignas(128) uint8_t sV_raw[STAGES][BLOCK_N * HEAD_DIM];

    auto smem_layout = composition(
        Swizzle<3, 4, SWIZZLE_S>{},
        make_layout(
            make_shape(Int<BLOCK_N>{}, Int<HEAD_DIM>{}),
            make_stride(Int<HEAD_DIM>{}, Int<1>{})
        )
    );

    // CuTe TiledCopy: 128-bit cp.async (16 FP8 bytes/thread) covering 16-row sub-tiles
    constexpr int THR_D = HEAD_DIM / 16;          // 8 for D=128, 16 for D=256
    constexpr int THR_N = NUM_THREADS / THR_D;    // 16 for D=128 (4 warps), 4 for D=256 (2 warps)
    constexpr int SUB_ITERS = SUB_N / THR_N;      // 1 for D=128, 4 for D=256
    auto tiled_copy = make_tiled_copy(
        Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, uint8_t>{},
        make_layout(make_shape(Int<THR_N>{}, Int<THR_D>{}), make_stride(Int<THR_D>{}, Int<1>{})),
        make_layout(make_shape(Int<1>{}, Int<16>{}))
    );
    auto thr_copy = tiled_copy.get_slice(tid);
    const int copy_row_base = tid / THR_D;
    const int copy_col = (tid % THR_D) * 16;

    // 这里实际调用下方 MmaOp::fma，按指令的 A/B/C 寄存器顺序手工供数。
    using MmaOp = SM80_16x8x16_F32F16F16F32_TN;
    [[maybe_unused]] auto tiled_mma = make_tiled_mma(MMA_Atom<MmaOp>{});

    // Q 按当前 k16 步加载，避免长时间保留整行的所有片段，代价是重复读取。
    // 能否命中缓存取决于实际访问。组不足 8 时，多出的行给 MMA 补零并跳过写回。
    const bool head_valid = (g < gqa_group);
    const QOutT* q_row = q_ptr + (static_cast<int64_t>(b) * H_q + (hkv * gqa_group + g)) * HEAD_DIM;

    // o_acc[dg][j][e] 每线程常驻 (D/32)×4×2 个 FP32，D128 为 32，D256 为 64。
    // MMA 的另 8 行输入补零、输出丢弃，不为它们跨步保留累加器。
    float o_acc[D_GROUPS][4][2];
    #pragma unroll
    for (int dg = 0; dg < D_GROUPS; ++dg) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o_acc[dg][j][0] = 0.0f;
            o_acc[dg][j][1] = 0.0f;
        }
    }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    const int64_t page_stride = static_cast<int64_t>(page_size) * H_kv * HEAD_DIM;
    const int64_t tok_stride = static_cast<int64_t>(H_kv) * HEAD_DIM;
    auto gmem_sub_layout = make_layout(
        make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}),
        make_stride(tok_stride, Int<1>{})
    );

    // (2) 页表最小单位 16 行。逐子块翻译全局地址，落到同一份 swizzle 布局。
    // 若一整个子块无效，使用已知合法的 safe_base 发零字节源拷贝，不去读无效的页表项。
    auto issue_tile_copy = [&](int tile_idx, int stage) {
        const int tok_start = tile_idx * BLOCK_N;
        auto sK_full = make_tensor(make_smem_ptr(sK_raw[stage]), smem_layout);
        auto sV_full = make_tensor(make_smem_ptr(sV_raw[stage]), smem_layout);

        const int page_logical_0 = tok_start / page_size;
        const int phys_page_0 = block_table[b * max_blocks + page_logical_0];
        const int64_t safe_base = static_cast<int64_t>(phys_page_0) * page_stride
                                + static_cast<int64_t>(hkv) * HEAD_DIM;

        if (tok_start + BLOCK_N <= kv_len) {
            // Fast path: all NUM_SUBS 16-row sub-tiles are 100% valid
            #pragma unroll
            for (int sub = 0; sub < NUM_SUBS; ++sub) {
                const int tok_sub = tok_start + sub * SUB_N;
                const int page_log = tok_sub / page_size;
                const int page_off = tok_sub % page_size;
                const int phys_page = (page_log == page_logical_0)
                                      ? phys_page_0
                                      : block_table[b * max_blocks + page_log];
                const int64_t base_kv = static_cast<int64_t>(phys_page) * page_stride
                                      + static_cast<int64_t>(page_off) * tok_stride
                                      + static_cast<int64_t>(hkv) * HEAD_DIM;
                auto gK = make_tensor(make_gmem_ptr(k_cache_ptr + base_kv), gmem_sub_layout);
                auto gV = make_tensor(make_gmem_ptr(v_cache_ptr + base_kv), gmem_sub_layout);
                auto sK_sub = local_tile(sK_full, make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}), make_coord(sub, 0));
                auto sV_sub = local_tile(sV_full, make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}), make_coord(sub, 0));
                copy(tiled_copy, thr_copy.partition_S(gK), thr_copy.partition_D(sK_sub));
                copy(tiled_copy, thr_copy.partition_S(gV), thr_copy.partition_D(sV_sub));
            }
        } else {
            // Boundary tail tile: hardware cp.async zero-fill (src_bytes=0) prevents FP8 0x7F/0xFF NaN pollution
            #pragma unroll
            for (int sub = 0; sub < NUM_SUBS; ++sub) {
                const int tok_sub = tok_start + sub * SUB_N;
                auto sK_sub = local_tile(sK_full, make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}), make_coord(sub, 0));
                auto sV_sub = local_tile(sV_full, make_shape(Int<SUB_N>{}, Int<HEAD_DIM>{}), make_coord(sub, 0));
                if (tok_sub < kv_len) {
                    const int page_log = tok_sub / page_size;
                    const int page_off = tok_sub % page_size;
                    const int phys_page = (page_log == page_logical_0)
                                          ? phys_page_0
                                          : block_table[b * max_blocks + page_log];
                    const int64_t base_kv = static_cast<int64_t>(phys_page) * page_stride
                                          + static_cast<int64_t>(page_off) * tok_stride
                                          + static_cast<int64_t>(hkv) * HEAD_DIM;
                    #pragma unroll
                    for (int it = 0; it < SUB_ITERS; ++it) {
                        const int r = copy_row_base + it * THR_N;
                        const int valid_bytes = (tok_sub + r < kv_len) ? 16 : 0;
                        const int64_t off = base_kv + static_cast<int64_t>(r) * tok_stride + copy_col;
                        cp_async_cg_16_zfill(&sK_sub(r, copy_col), k_cache_ptr + off, valid_bytes);
                        cp_async_cg_16_zfill(&sV_sub(r, copy_col), v_cache_ptr + off, valid_bytes);
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < SUB_ITERS; ++it) {
                        const int r = copy_row_base + it * THR_N;
                        cp_async_cg_16_zfill(&sK_sub(r, copy_col), k_cache_ptr + safe_base, 0);
                        cp_async_cg_16_zfill(&sV_sub(r, copy_col), v_cache_ptr + safe_base, 0);
                    }
                }
            }
        }
        cp_async_fence();
    };

    // (3) 双缓冲沿整个 CTA 推进。每个 warp 只消费其中偏移 warp_id×16 的 16 行。
    // 末块某些 warp 可能没有一行有效；仍须经过循环末尾的屏障并参与最终合并。
    issue_tile_copy(tile_start, 0);

    const int n_warp_off = warp_id * 16;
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

        const int tok_warp_start = tile_idx * BLOCK_N + n_warp_off;
        const int valid_n = max(0, min(16, kv_len - tok_warp_start));

        if (valid_n > 0) {
            auto sK = make_tensor(make_smem_ptr(sK_raw[cur_stage]), smem_layout);
            auto sV = make_tensor(make_smem_ptr(sV_raw[cur_stage]), smem_layout);

            // (4) QKᵀ 由两次 n8 拼出 16 个位置，每次沿 D 累加 K_STEPS 个 k16。
            // 输入端按 g 和 g+8 取两个 K 行，输出端四个分数属于头 g 的列 2t、2t+1、8+2t、9+2t。
            // 限制展开度是为缩短 K 临时量的生存期，寄存器与 local 流量需在目标卡复查。
            float s00 = 0.0f, s01 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f;
            const int k_row0 = n_warp_off + g;
            const int k_row1 = n_warp_off + 8 + g;

            #pragma unroll 2
            for (int ks = 0; ks < K_STEPS; ++ks) {
                const int c0 = ks * 16 + 2 * t;
                const int c1 = ks * 16 + 8 + 2 * t;

                const uint32_t qa0 = head_valid ? load_q_f16x2(q_row + c0) : 0u;
                const uint32_t qa2 = head_valid ? load_q_f16x2(q_row + c1) : 0u;

                const uint16_t k0_lo = *reinterpret_cast<const uint16_t*>(&sK(k_row0, c0));
                const uint16_t k0_hi = *reinterpret_cast<const uint16_t*>(&sK(k_row0, c1));
                const uint16_t k1_lo = *reinterpret_cast<const uint16_t*>(&sK(k_row1, c0));
                const uint16_t k1_hi = *reinterpret_cast<const uint16_t*>(&sK(k_row1, c1));

                const uint32_t b00 = cvt_e4m3x2_to_f16x2(k0_lo);
                const uint32_t b01 = cvt_e4m3x2_to_f16x2(k0_hi);
                const uint32_t b10 = cvt_e4m3x2_to_f16x2(k1_lo);
                const uint32_t b11 = cvt_e4m3x2_to_f16x2(k1_hi);

                float dummy2, dummy3;
                MmaOp::fma(s00, s01, dummy2, dummy3,
                           qa0, 0u, qa2, 0u,
                           b00, b01,
                           s00, s01, 0.0f, 0.0f);
                MmaOp::fma(s10, s11, dummy2, dummy3,
                           qa0, 0u, qa2, 0u,
                           b10, b11,
                           s10, s11, 0.0f, 0.0f);
            }

            // (5) 同头只有四个 lane。掩掉无效列后，max 和 sum 各用 xor 2、1 两次，
            // 不可沿 32 个 lane 混合不同头。k_scale 影响 softmax 权重，必须在 exp2 之前乘。
            s00 *= sm_k_scale_log2;
            s01 *= sm_k_scale_log2;
            s10 *= sm_k_scale_log2;
            s11 *= sm_k_scale_log2;

            if (valid_n < 16) {
                if (2 * t + 0 >= valid_n) s00 = -INFINITY;
                if (2 * t + 1 >= valid_n) s01 = -INFINITY;
                if (8 + 2 * t + 0 >= valid_n) s10 = -INFINITY;
                if (8 + 2 * t + 1 >= valid_n) s11 = -INFINITY;
            }

            float m_tile = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1));

            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);

            const float p00 = (s00 > -INFINITY) ? exp2f(s00 - m_new) : 0.0f;
            const float p01 = (s01 > -INFINITY) ? exp2f(s01 - m_new) : 0.0f;
            const float p10 = (s10 > -INFINITY) ? exp2f(s10 - m_new) : 0.0f;
            const float p11 = (s11 > -INFINITY) ? exp2f(s11 - m_new) : 0.0f;

            float l_tile = (p00 + p01) + (p10 + p11);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1);

            #pragma unroll
            for (int dg = 0; dg < D_GROUPS; ++dg) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o_acc[dg][j][0] *= alpha;
                    o_acc[dg][j][1] *= alpha;
                }
            }
            m_i = m_new;
            l_i = l_i * alpha + l_tile;

            // (6) 两组 n8 输出恰好是下一次 k16 输入的低、高半。原 lane 内打包成 A，
            // 对应未用的后 8 个 query 行依然传零。
            const uint32_t pa0 = pack_f32x2_to_f16x2(p00, p01);
            const uint32_t pa2 = pack_f32x2_to_f16x2(p10, p11);

            // (7) PV 按 d=32·dg+4·n+j 交错。固定 dg，一次从每个 token 行读连续 4 B。
            // n 在供给 B 时取 g，在 C 的输出槽中取 2t+e。四次 MMA 分别算 j=0..3。
            const int v_r0 = n_warp_off + 2 * t + 0;
            const int v_r1 = n_warp_off + 2 * t + 1;
            const int v_r8 = n_warp_off + 8 + 2 * t + 0;
            const int v_r9 = n_warp_off + 8 + 2 * t + 1;

            #pragma unroll
            for (int dg = 0; dg < D_GROUPS; ++dg) {
                const int d_col = dg * 32 + 4 * g;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&sV(v_r0, d_col));
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&sV(v_r1, d_col));
                const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&sV(v_r8, d_col));
                const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&sV(v_r9, d_col));

                // 0x5140 按低位在前挑字节 0,4,1,5，把两行同列配成一对。0x7362 处理另两列。
                // 这样进入 FP16 转换的两个字节来自相邻 token，最终同一输出槽却能按连续四列写回。
                const uint32_t p01_lo = __byte_perm(u0, u1, 0x5140u); // {u0[0],u1[0], u0[1],u1[1]}
                const uint32_t p01_hi = __byte_perm(u0, u1, 0x7362u); // {u0[2],u1[2], u0[3],u1[3]}
                const uint32_t p89_lo = __byte_perm(u2, u3, 0x5140u);
                const uint32_t p89_hi = __byte_perm(u2, u3, 0x7362u);

                float dummy2, dummy3;
                MmaOp::fma(o_acc[dg][0][0], o_acc[dg][0][1], dummy2, dummy3,
                           pa0, 0u, pa2, 0u,
                           cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(p01_lo & 0xFFFFu)),
                           cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(p89_lo & 0xFFFFu)),
                           o_acc[dg][0][0], o_acc[dg][0][1], 0.0f, 0.0f);
                MmaOp::fma(o_acc[dg][1][0], o_acc[dg][1][1], dummy2, dummy3,
                           pa0, 0u, pa2, 0u,
                           cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(p01_lo >> 16)),
                           cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(p89_lo >> 16)),
                           o_acc[dg][1][0], o_acc[dg][1][1], 0.0f, 0.0f);
                MmaOp::fma(o_acc[dg][2][0], o_acc[dg][2][1], dummy2, dummy3,
                           pa0, 0u, pa2, 0u,
                           cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(p01_hi & 0xFFFFu)),
                           cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(p89_hi & 0xFFFFu)),
                           o_acc[dg][2][0], o_acc[dg][2][1], 0.0f, 0.0f);
                MmaOp::fma(o_acc[dg][3][0], o_acc[dg][3][1], dummy2, dummy3,
                           pa0, 0u, pa2, 0u,
                           cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(p01_hi >> 16)),
                           cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(p89_hi >> 16)),
                           o_acc[dg][3][0], o_acc[dg][3][1], 0.0f, 0.0f);
            }
        }

        __syncthreads();
        cur_stage = next_stage;
    }

    // (8) 最后一轮已经 wait<0> 并跨 CTA 内所有线程同步，K/V 槽不再被读，现借作合并空间。
    // sWarpO 需要 NUM_WARPS×8×D×4 B，两种头宽都恰好等于两槽 K 的 16 KiB。
    float* sWarpO = reinterpret_cast<float*>(sK_raw);   // [NUM_WARPS][8][HEAD_DIM] (16,384 B)
    float* sWarpLse = reinterpret_cast<float*>(sV_raw); // [NUM_WARPS][8] (<= 128 B)

    if (head_valid) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* my_o = sWarpO + (warp_id * 8 + g) * HEAD_DIM;
        #pragma unroll
        for (int dg = 0; dg < D_GROUPS; ++dg) {
            const int d0 = dg * 32 + 4 * (2 * t + 0);
            const int d1 = dg * 32 + 4 * (2 * t + 1);
            *reinterpret_cast<float4*>(my_o + d0) = make_float4(
                o_acc[dg][0][0] * inv_l, o_acc[dg][1][0] * inv_l,
                o_acc[dg][2][0] * inv_l, o_acc[dg][3][0] * inv_l);
            *reinterpret_cast<float4*>(my_o + d1) = make_float4(
                o_acc[dg][0][1] * inv_l, o_acc[dg][1][1] * inv_l,
                o_acc[dg][2][1] * inv_l, o_acc[dg][3][1] * inv_l);
        }
        if (t == 0) {
            sWarpLse[warp_id * 8 + g] = (l_i > 0.0f) ? (m_i + log2f(l_i)) : -INFINITY;
        }
    }
    __syncthreads();

    // (9) 换成每线程一个 (头,列) 去读所有 warp 的局部输出。各 warp 的 m、l 不同，
    // 按 w=2^(LSE2_w-max LSE2) 加权；空 warp 的 LSE2=-∞，跳过其输出。
    // 单段现在乘 v_scale，多段暂时保留未缩放的 partial_o，Stage 2 只在最终写回乘一次。
    const int total_elems = gqa_group * HEAD_DIM;
    for (int idx = tid; idx < total_elems; idx += NUM_THREADS) {
        const int h_local = idx / HEAD_DIM;
        const int d = idx % HEAD_DIM;
        const int hq = hkv * gqa_group + h_local;

        float m_final = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            m_final = fmaxf(m_final, sWarpLse[w * 8 + h_local]);
        }

        float acc = 0.0f;
        float l_final = 0.0f;
        if (m_final > -INFINITY) {
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                const float lse_w = sWarpLse[w * 8 + h_local];
                if (lse_w > -INFINITY) {
                    const float wf = exp2f(lse_w - m_final);
                    l_final += wf;
                    acc = fmaf(wf, sWarpO[(w * 8 + h_local) * HEAD_DIM + d], acc);
                }
            }
        }

        const float o_norm = (l_final > 0.0f) ? (acc / l_final) : 0.0f;
        if (num_splits == 1) {
            direct_out[(static_cast<int64_t>(b) * H_q + hq) * HEAD_DIM + d] =
                from_float<QOutT>(o_norm * v_scale);
        } else {
            const int64_t lse_offset =
                (static_cast<int64_t>(b) * H_q + hq) * num_splits + split_idx;
            partial_o[lse_offset * HEAD_DIM + d] = o_norm;
            if (d == 0) {
                partial_lse[lse_offset] = (l_final > 0.0f) ? (m_final + log2f(l_final)) : -INFINITY;
            }
        }
    }
}

// ============================================================================
// Stage 2 · 一个 CTA 合并一个 (batch, Q 头, 64 列块)，每线程最终写一列。
// D128 有两个列块，同一头的两块各算一次分段权重，换取更多独立 CTA 和连续的列访问。
// ============================================================================
template <typename T, int HEAD_DIM>
__global__ void flash_decoding_stage2_v4_kernel(
    const float* __restrict__ partial_o,    // [B, H_q, num_splits, D]
    const float* __restrict__ partial_lse,  // [B, H_q, num_splits]
    T* __restrict__ out_ptr,                // [B, H_q, D]
    int H_q,
    int num_splits,
    float out_scale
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

    // (1) 先按 split 分工。64 个线程分摊最多 256 个 LSE2，先在 warp 内归约，
    // 再由 tid=0 合并两份最大值。写 sM 后的屏障让两个 warp 都看到统一的参考值。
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

    // (2) sLse 原位从对数分母改作未归一化权重。局部 O 已经除过自己的 l，不能再除一次。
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

    // (3) 现在按输出列分工。固定 s，相邻线程沿 d 连读，单个线程跨段的步长为 D。
    // 空段可能从未写过 partial_o，必须先判权重再取值。直接乘零挡不住 NaN。
    // 一次展开四段，最后补余数。例如 S=13 时处理三组四段，再单独处理第 12 段。
    float acc = 0.0f;
    const float* po_base = partial_o + lse_base * HEAD_DIM + d;
    int s = 0;
    for (; s + 3 < num_splits; s += 4) {
        const float w0 = sLse[s + 0];
        const float w1 = sLse[s + 1];
        const float w2 = sLse[s + 2];
        const float w3 = sLse[s + 3];
        const float v0 = (w0 > 0.0f) ? po_base[static_cast<int64_t>(s + 0) * HEAD_DIM] : 0.0f;
        const float v1 = (w1 > 0.0f) ? po_base[static_cast<int64_t>(s + 1) * HEAD_DIM] : 0.0f;
        const float v2 = (w2 > 0.0f) ? po_base[static_cast<int64_t>(s + 2) * HEAD_DIM] : 0.0f;
        const float v3 = (w3 > 0.0f) ? po_base[static_cast<int64_t>(s + 3) * HEAD_DIM] : 0.0f;
        acc = fmaf(w0, v0, acc);
        acc = fmaf(w1, v1, acc);
        acc = fmaf(w2, v2, acc);
        acc = fmaf(w3, v3, acc);
    }
    for (; s < num_splits; ++s) {
        const float w = sLse[s];
        if (w > 0.0f) {
            acc = fmaf(w, po_base[static_cast<int64_t>(s) * HEAD_DIM], acc);
        }
    }
    out_ptr[out_base + d] = from_float<T>(acc * (sInvL * out_scale));
}

// ==================== 发射与 PyTorch 注册 ====================
// plan 提供 num_splits 和预分配工作区。当前流上的先后顺序保证 Stage 2 看到已完成的所有段。
// 主例 grid1=(13,4,4)，grid2=(32×2,4)。S=1 时没有第二次发射。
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
            num_splits,
            1.0f
        );
    }
}

// 每张量比例满足 K≈k_scale·Kc、V≈v_scale·Vc。K 的比例并入打分系数；
// V 的比例可从线性求和中提出，若将来改成逐页比例就要重新推导。
template <typename QOutT, int HEAD_DIM>
void launch_paged_decode_fp8_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& kv_lens,
    torch::Tensor& out,
    torch::Tensor& partial_o,
    torch::Tensor& partial_lse,
    float sm_scale,
    float k_scale,
    float v_scale,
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
    const float sm_k_scale_log2 = sm_scale * k_scale * kLog2e;

    if constexpr (HEAD_DIM == 128) {
        dim3 block1(128); // 4 warps x 16 tokens = BLOCK_N=64 (32 KiB static smem)
        flash_decoding_fp8_stage1_mma_kernel<QOutT, 128, 64, 4, 2><<<grid1, block1, 0, stream>>>(
            reinterpret_cast<const QOutT*>(q.data_ptr()),
            reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
            reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
            block_table.data_ptr<int32_t>(),
            kv_lens.data_ptr<int32_t>(),
            partial_o.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            reinterpret_cast<QOutT*>(out.data_ptr()),
            H_q,
            H_kv,
            page_size,
            max_blocks,
            num_splits,
            sm_k_scale_log2,
            v_scale
        );
    } else {
        dim3 block1(64); // 2 warps x 16 tokens = BLOCK_N=32 (32 KiB static smem)
        flash_decoding_fp8_stage1_mma_kernel<QOutT, 256, 32, 2, 2><<<grid1, block1, 0, stream>>>(
            reinterpret_cast<const QOutT*>(q.data_ptr()),
            reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
            reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
            block_table.data_ptr<int32_t>(),
            kv_lens.data_ptr<int32_t>(),
            partial_o.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            reinterpret_cast<QOutT*>(out.data_ptr()),
            H_q,
            H_kv,
            page_size,
            max_blocks,
            num_splits,
            sm_k_scale_log2,
            v_scale
        );
    }

    if (num_splits > 1) {
        constexpr int NUM_CHUNKS = HEAD_DIM / 64;
        dim3 grid2(H_q * NUM_CHUNKS, B);
        dim3 block2(64);
        flash_decoding_stage2_v4_kernel<QOutT, HEAD_DIM><<<grid2, block2, 0, stream>>>(
            partial_o.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            reinterpret_cast<QOutT*>(out.data_ptr()),
            H_q,
            num_splits,
            v_scale
        );
    }
}

// 调用方还须保证设备一致、页号合法、组大小 1..8 且整除、S 在 1..256、长度为正、
// 输出与两份 FP32 工作区容量足够。这里的 TORCH_CHECK 只验证部分条件。
void paged_decode_fp8_fwd_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& kv_lens,
    torch::Tensor& out,
    torch::Tensor& partial_o,
    torch::Tensor& partial_lse,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t num_splits
) {
    TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous(), "Tensors must be contiguous");
    TORCH_CHECK(
        k_cache.scalar_type() == at::ScalarType::Float8_e4m3fn &&
        v_cache.scalar_type() == at::ScalarType::Float8_e4m3fn,
        "k_cache and v_cache must be float8_e4m3fn"
    );
    const int D = static_cast<int>(q.size(2));
    const int page_size = static_cast<int>(k_cache.size(1));
    TORCH_CHECK(page_size == 16 || page_size == 64, "page_size must be 16 or 64");
    TORCH_CHECK(D == 128 || D == 256, "head_dim must be 128 or 256");

    if (q.scalar_type() == at::ScalarType::BFloat16) {
        if (D == 256) {
            launch_paged_decode_fp8_impl<__nv_bfloat16, 256>(
                q, k_cache, v_cache, block_table, kv_lens, out, partial_o, partial_lse,
                static_cast<float>(sm_scale), static_cast<float>(k_scale), static_cast<float>(v_scale),
                static_cast<int>(num_splits));
        } else {
            launch_paged_decode_fp8_impl<__nv_bfloat16, 128>(
                q, k_cache, v_cache, block_table, kv_lens, out, partial_o, partial_lse,
                static_cast<float>(sm_scale), static_cast<float>(k_scale), static_cast<float>(v_scale),
                static_cast<int>(num_splits));
        }
    } else if (q.scalar_type() == at::ScalarType::Half) {
        if (D == 256) {
            launch_paged_decode_fp8_impl<__half, 256>(
                q, k_cache, v_cache, block_table, kv_lens, out, partial_o, partial_lse,
                static_cast<float>(sm_scale), static_cast<float>(k_scale), static_cast<float>(v_scale),
                static_cast<int>(num_splits));
        } else {
            launch_paged_decode_fp8_impl<__half, 128>(
                q, k_cache, v_cache, block_table, kv_lens, out, partial_o, partial_lse,
                static_cast<float>(sm_scale), static_cast<float>(k_scale), static_cast<float>(v_scale),
                static_cast<int>(num_splits));
        }
    } else {
        TORCH_CHECK(false, "Unsupported Q/O dtype (expected bfloat16 or float16)");
    }
}

void paged_decode_fp8_fwd_meta(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& kv_lens,
    torch::Tensor& out,
    torch::Tensor& partial_o,
    torch::Tensor& partial_lse,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t num_splits
) {
    TORCH_CHECK(q.dim() == 3, "q must be [B, H_q, D]");
    TORCH_CHECK(out.sizes() == q.sizes(), "out shape must match q");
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

// schema 中 a!、b!、c! 表示三个可写缓冲。Meta 供图追踪推断接口，实际访存走 CUDA。
TORCH_LIBRARY(cute_flashdecoding, m) {
    m.def(
        "paged_decode_fwd(Tensor q, Tensor k_cache, Tensor v_cache, "
        "Tensor block_table, Tensor kv_lens, Tensor(a!) out, "
        "Tensor(b!) partial_o, Tensor(c!) partial_lse, "
        "float sm_scale, int num_splits) -> ()"
    );
    m.def(
        "paged_decode_fp8_fwd(Tensor q, Tensor k_cache, Tensor v_cache, "
        "Tensor block_table, Tensor kv_lens, Tensor(a!) out, "
        "Tensor(b!) partial_o, Tensor(c!) partial_lse, "
        "float sm_scale, float k_scale, float v_scale, int num_splits) -> ()"
    );
}

TORCH_LIBRARY_IMPL(cute_flashdecoding, CUDA, m) {
    m.impl("paged_decode_fwd", &cute_fd::paged_decode_fwd_cuda);
    m.impl("paged_decode_fp8_fwd", &cute_fd::paged_decode_fp8_fwd_cuda);
}

TORCH_LIBRARY_IMPL(cute_flashdecoding, Meta, m) {
    m.impl("paged_decode_fwd", &cute_fd::paged_decode_fwd_meta);
    m.impl("paged_decode_fp8_fwd", &cute_fd::paged_decode_fp8_fwd_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
