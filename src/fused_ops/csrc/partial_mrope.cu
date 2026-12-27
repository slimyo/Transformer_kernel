#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace qwen4_ops {

namespace {

template <typename T>
struct RopeVecTraits;

template <>
struct RopeVecTraits<__nv_bfloat16> {
    using Pair = __nv_bfloat162;
    static __device__ __forceinline__ float to_f(const __nv_bfloat16 v) {
        return __bfloat162float(v);
    }
    static __device__ __forceinline__ __nv_bfloat16 from_f(const float v) {
        return __float2bfloat16_rn(v);
    }
    static __device__ __forceinline__ float2 to_f2(const Pair v) {
        return __bfloat1622float2(v);
    }
    static __device__ __forceinline__ Pair from_f2(const float2 v) {
        return __float22bfloat162_rn(v);
    }
};

template <>
struct RopeVecTraits<__half> {
    using Pair = __half2;
    static __device__ __forceinline__ float to_f(const __half v) {
        return __half2float(v);
    }
    static __device__ __forceinline__ __half from_f(const float v) {
        return __float2half_rn(v);
    }
    static __device__ __forceinline__ float2 to_f2(const Pair v) {
        return __half22float2(v);
    }
    static __device__ __forceinline__ Pair from_f2(const float2 v) {
        return __float22half2_rn(v);
    }
};

template <typename CacheT>
__device__ __forceinline__ float load_cache_val(const CacheT* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_cache_val<float>(const float* ptr, int64_t idx) {
    return __ldg(ptr + idx);
}

template <>
__device__ __forceinline__ float load_cache_val<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
    return __bfloat162float(__ldg(ptr + idx));
}

template <>
__device__ __forceinline__ float load_cache_val<__half>(const __half* ptr, int64_t idx) {
    return __half2float(__ldg(ptr + idx));
}

template <typename T>
__device__ __forceinline__ void rotate_uint4_inplace(
    uint4& v1,
    uint4& v2,
    const float c_vals[8],
    const float s_vals[8]) {
    using Pair = typename RopeVecTraits<T>::Pair;
    Pair* p1 = reinterpret_cast<Pair*>(&v1);
    Pair* p2 = reinterpret_cast<Pair*>(&v2);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 x1 = RopeVecTraits<T>::to_f2(p1[p]);
        float2 x2 = RopeVecTraits<T>::to_f2(p2[p]);
        const float c0 = c_vals[2 * p];
        const float c1 = c_vals[2 * p + 1];
        const float s0 = s_vals[2 * p];
        const float s1 = s_vals[2 * p + 1];
        p1[p] = RopeVecTraits<T>::from_f2(float2{x1.x * c0 - x2.x * s0, x1.y * c1 - x2.y * s1});
        p2[p] = RopeVecTraits<T>::from_f2(float2{x2.x * c0 + x1.x * s0, x2.y * c1 + x1.y * s1});
    }
}

// E5: Zero-shared-memory, zero-__syncthreads() multi-warp kernel (WARPS_PER_CTA tokens per CTA, 1 warp = 1 token).
// - Cuts CTA launch/retirement overhead by 8x on large N (grid=512 instead of 4096).
// - Specializes Qwen4 TP=2 (H_q=8, H_kv=1) to prefetch BOTH Q (all 8 heads) and K (1 head) simultaneously BEFORE cos/sin lookup.
// - Broadcasts cos/sin purely via register warp shuffles (__shfl_sync), eliminating all shared memory and barriers.
template <typename T, typename PosT, typename CacheT, int WARPS_PER_CTA, bool IS_2D, int SPEC_MODE>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void partial_mrope_rot64_reg_kernel(
    const PosT* __restrict__ positions,
    T* __restrict__ q,
    T* __restrict__ k,
    const CacheT* __restrict__ cos_sin_cache,
    const int64_t pos_stride0,
    const int64_t pos_stride1,
    const int64_t q_stride0,
    const int64_t k_stride0,
    const int num_tokens,
    const int num_q_heads,
    const int total_heads,
    const int head_size,
    const uint64_t axis_mask) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token_idx = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (token_idx >= num_tokens) return;

    const int h_slot = lane >> 2;  // 0..7
    const int c = lane & 3;        // 0..3 -> 8 elements (16B uint4)

    T* q_tok = q + static_cast<int64_t>(token_idx) * q_stride0;
    T* k_tok = k + static_cast<int64_t>(token_idx) * k_stride0;

    if constexpr (SPEC_MODE == 1) {
        // Qwen4 TP=2 (H_q=8, H_kv=1): issue ALL 8 Q heads AND 1 K head 128-bit loads upfront simultaneously!
        T* q_head = q_tok + h_slot * head_size;
        uint4 q1 = *reinterpret_cast<const uint4*>(q_head + c * 8);
        uint4 q2 = *reinterpret_cast<const uint4*>(q_head + 32 + c * 8);

        uint4 k1{0, 0, 0, 0}, k2{0, 0, 0, 0};
        if (h_slot == 0) {
            k1 = *reinterpret_cast<const uint4*>(k_tok + c * 8);
            k2 = *reinterpret_cast<const uint4*>(k_tok + 32 + c * 8);
        }

        int64_t pos;
        if constexpr (IS_2D) {
            int64_t p_reg = 0;
            if (lane < 3) {
                p_reg = static_cast<int64_t>(__ldg(positions + lane * pos_stride0 + token_idx * pos_stride1));
            }
            const int ax = static_cast<int>((axis_mask >> (lane * 2)) & 3ULL);
            pos = __shfl_sync(0xffffffff, p_reg, ax);
        } else {
            int64_t p0 = 0;
            if (lane == 0) {
                p0 = static_cast<int64_t>(__ldg(positions + token_idx * pos_stride1));
            }
            pos = __shfl_sync(0xffffffff, p0, 0);
        }
        const int64_t cache_base = pos * 64;
        const float my_cos = load_cache_val<CacheT>(cos_sin_cache, cache_base + lane);
        const float my_sin = load_cache_val<CacheT>(cos_sin_cache, cache_base + 32 + lane);

        float c_vals[8], s_vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_vals[i] = __shfl_sync(0xffffffff, my_cos, c * 8 + i);
            s_vals[i] = __shfl_sync(0xffffffff, my_sin, c * 8 + i);
        }

        rotate_uint4_inplace<T>(q1, q2, c_vals, s_vals);
        *reinterpret_cast<uint4*>(q_head + c * 8) = q1;
        *reinterpret_cast<uint4*>(q_head + 32 + c * 8) = q2;

        if (h_slot == 0) {
            rotate_uint4_inplace<T>(k1, k2, c_vals, s_vals);
            *reinterpret_cast<uint4*>(k_tok + c * 8) = k1;
            *reinterpret_cast<uint4*>(k_tok + 32 + c * 8) = k2;
        }
    } else if constexpr (SPEC_MODE == 2) {
        // Qwen4 TP=1 (H_q=16, H_kv=2): issue ALL 16 Q heads AND 2 K heads upfront simultaneously!
        T* q_head0 = q_tok + h_slot * head_size;
        T* q_head1 = q_tok + (8 + h_slot) * head_size;
        uint4 q1_0 = *reinterpret_cast<const uint4*>(q_head0 + c * 8);
        uint4 q2_0 = *reinterpret_cast<const uint4*>(q_head0 + 32 + c * 8);
        uint4 q1_1 = *reinterpret_cast<const uint4*>(q_head1 + c * 8);
        uint4 q2_1 = *reinterpret_cast<const uint4*>(q_head1 + 32 + c * 8);

        T* k_head = k_tok + h_slot * head_size;
        uint4 k1{0, 0, 0, 0}, k2{0, 0, 0, 0};
        if (h_slot < 2) {
            k1 = *reinterpret_cast<const uint4*>(k_head + c * 8);
            k2 = *reinterpret_cast<const uint4*>(k_head + 32 + c * 8);
        }

        int64_t pos;
        if constexpr (IS_2D) {
            int64_t p_reg = 0;
            if (lane < 3) {
                p_reg = static_cast<int64_t>(__ldg(positions + lane * pos_stride0 + token_idx * pos_stride1));
            }
            const int ax = static_cast<int>((axis_mask >> (lane * 2)) & 3ULL);
            pos = __shfl_sync(0xffffffff, p_reg, ax);
        } else {
            int64_t p0 = 0;
            if (lane == 0) {
                p0 = static_cast<int64_t>(__ldg(positions + token_idx * pos_stride1));
            }
            pos = __shfl_sync(0xffffffff, p0, 0);
        }
        const int64_t cache_base = pos * 64;
        const float my_cos = load_cache_val<CacheT>(cos_sin_cache, cache_base + lane);
        const float my_sin = load_cache_val<CacheT>(cos_sin_cache, cache_base + 32 + lane);

        float c_vals[8], s_vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_vals[i] = __shfl_sync(0xffffffff, my_cos, c * 8 + i);
            s_vals[i] = __shfl_sync(0xffffffff, my_sin, c * 8 + i);
        }

        rotate_uint4_inplace<T>(q1_0, q2_0, c_vals, s_vals);
        *reinterpret_cast<uint4*>(q_head0 + c * 8) = q1_0;
        *reinterpret_cast<uint4*>(q_head0 + 32 + c * 8) = q2_0;

        rotate_uint4_inplace<T>(q1_1, q2_1, c_vals, s_vals);
        *reinterpret_cast<uint4*>(q_head1 + c * 8) = q1_1;
        *reinterpret_cast<uint4*>(q_head1 + 32 + c * 8) = q2_1;

        if (h_slot < 2) {
            rotate_uint4_inplace<T>(k1, k2, c_vals, s_vals);
            *reinterpret_cast<uint4*>(k_head + c * 8) = k1;
            *reinterpret_cast<uint4*>(k_head + 32 + c * 8) = k2;
        }
    } else {
        // General head count (e.g. TP=1 H_q=16, H_kv=2) with zero-smem __shfl_sync cos/sin
        int64_t pos;
        if constexpr (IS_2D) {
            int64_t p_reg = 0;
            if (lane < 3) {
                p_reg = static_cast<int64_t>(__ldg(positions + lane * pos_stride0 + token_idx * pos_stride1));
            }
            const int ax = static_cast<int>((axis_mask >> (lane * 2)) & 3ULL);
            pos = __shfl_sync(0xffffffff, p_reg, ax);
        } else {
            int64_t p0 = 0;
            if (lane == 0) {
                p0 = static_cast<int64_t>(__ldg(positions + token_idx * pos_stride1));
            }
            pos = __shfl_sync(0xffffffff, p0, 0);
        }
        const int64_t cache_base = pos * 64;
        const float my_cos = load_cache_val<CacheT>(cos_sin_cache, cache_base + lane);
        const float my_sin = load_cache_val<CacheT>(cos_sin_cache, cache_base + 32 + lane);

        float c_vals[8], s_vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_vals[i] = __shfl_sync(0xffffffff, my_cos, c * 8 + i);
            s_vals[i] = __shfl_sync(0xffffffff, my_sin, c * 8 + i);
        }

        for (int h_base = 0; h_base < total_heads; h_base += 8) {
            const int h = h_base + h_slot;
            if (h < total_heads) {
                T* head_ptr = (h < num_q_heads)
                    ? (q_tok + h * head_size)
                    : (k_tok + (h - num_q_heads) * head_size);
                uint4 v1 = *reinterpret_cast<const uint4*>(head_ptr + c * 8);
                uint4 v2 = *reinterpret_cast<const uint4*>(head_ptr + 32 + c * 8);
                rotate_uint4_inplace<T>(v1, v2, c_vals, s_vals);
                *reinterpret_cast<uint4*>(head_ptr + c * 8) = v1;
                *reinterpret_cast<uint4*>(head_ptr + 32 + c * 8) = v2;
            }
        }
    }
}

// Generic fallback for arbitrary even rotary_dim / GPT-J style
template <typename T, typename PosT, typename CacheT>
__global__ void partial_mrope_generic_kernel(
    const PosT* __restrict__ positions,
    T* __restrict__ q,
    T* __restrict__ k,
    const CacheT* __restrict__ cos_sin_cache,
    const int64_t pos_stride0,
    const int64_t pos_stride1,
    const int64_t q_stride0,
    const int64_t k_stride0,
    const int num_tokens,
    const int num_q_heads,
    const int total_heads,
    const int head_size,
    const int rotary_dim,
    const int sec_t,
    const int sec_h,
    const int sec_w,
    const bool is_2d,
    const bool mrope_interleaved,
    const bool is_neox_style) {
    const int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) return;
    const int half_rd = rotary_dim >> 1;

    for (int idx = threadIdx.x; idx < total_heads * half_rd; idx += blockDim.x) {
        const int h = idx / half_rd;
        const int pair = idx % half_rd;
        int ax = 0;
        if (is_2d) {
            if (mrope_interleaved) {
                if ((pair % 3 == 1) && (pair < sec_h * 3)) ax = 1;
                else if ((pair % 3 == 2) && (pair < sec_w * 3)) ax = 2;
            } else {
                ax = (pair < sec_t) ? 0 : ((pair < sec_t + sec_h) ? 1 : 2);
            }
        }
        const int64_t pos = static_cast<int64_t>(positions[ax * pos_stride0 + token_idx * pos_stride1]);
        const float c_val = load_cache_val<CacheT>(cos_sin_cache, pos * rotary_dim + pair);
        const float s_val = load_cache_val<CacheT>(cos_sin_cache, pos * rotary_dim + half_rd + pair);

        T* head_ptr = (h < num_q_heads)
            ? (q + static_cast<int64_t>(token_idx) * q_stride0 + static_cast<int64_t>(h) * head_size)
            : (k + static_cast<int64_t>(token_idx) * k_stride0 + static_cast<int64_t>(h - num_q_heads) * head_size);

        const int i1 = is_neox_style ? pair : (2 * pair);
        const int i2 = is_neox_style ? (pair + half_rd) : (2 * pair + 1);
        const float x1 = RopeVecTraits<T>::to_f(head_ptr[i1]);
        const float x2 = RopeVecTraits<T>::to_f(head_ptr[i2]);
        head_ptr[i1] = RopeVecTraits<T>::from_f(x1 * c_val - x2 * s_val);
        head_ptr[i2] = RopeVecTraits<T>::from_f(x2 * c_val + x1 * s_val);
    }
}

template <typename T, typename PosT, typename CacheT>
void dispatch_kernel(
    const PosT* positions,
    T* q,
    T* k,
    const CacheT* cache,
    int64_t pos_stride0,
    int64_t pos_stride1,
    int64_t q_stride0,
    int64_t k_stride0,
    int num_tokens,
    int num_q_heads,
    int total_heads,
    int head_size,
    int rotary_dim,
    int sec_t,
    int sec_h,
    int sec_w,
    bool is_2d,
    bool mrope_interleaved,
    bool is_neox_style,
    uint64_t axis_mask,
    cudaStream_t stream) {
    if (rotary_dim == 64 && is_neox_style && (head_size % 8 == 0) && (q_stride0 % 8 == 0) && (k_stride0 % 8 == 0)) {
        const int spec_mode = (num_q_heads == 8 && total_heads == 9) ? 1
                            : ((num_q_heads == 16 && total_heads == 18) ? 2 : 0);
        auto launch_warps = [&]<int WARPS>(int grid) {
            if (spec_mode == 1) {
                if (is_2d) {
                    partial_mrope_rot64_reg_kernel<T, PosT, CacheT, WARPS, true, 1><<<grid, WARPS * 32, 0, stream>>>(
                        positions, q, k, cache, pos_stride0, pos_stride1, q_stride0, k_stride0,
                        num_tokens, num_q_heads, total_heads, head_size, axis_mask);
                } else {
                    partial_mrope_rot64_reg_kernel<T, PosT, CacheT, WARPS, false, 1><<<grid, WARPS * 32, 0, stream>>>(
                        positions, q, k, cache, pos_stride0, pos_stride1, q_stride0, k_stride0,
                        num_tokens, num_q_heads, total_heads, head_size, axis_mask);
                }
            } else if (spec_mode == 2) {
                if (is_2d) {
                    partial_mrope_rot64_reg_kernel<T, PosT, CacheT, WARPS, true, 2><<<grid, WARPS * 32, 0, stream>>>(
                        positions, q, k, cache, pos_stride0, pos_stride1, q_stride0, k_stride0,
                        num_tokens, num_q_heads, total_heads, head_size, axis_mask);
                } else {
                    partial_mrope_rot64_reg_kernel<T, PosT, CacheT, WARPS, false, 2><<<grid, WARPS * 32, 0, stream>>>(
                        positions, q, k, cache, pos_stride0, pos_stride1, q_stride0, k_stride0,
                        num_tokens, num_q_heads, total_heads, head_size, axis_mask);
                }
            } else {
                if (is_2d) {
                    partial_mrope_rot64_reg_kernel<T, PosT, CacheT, WARPS, true, 0><<<grid, WARPS * 32, 0, stream>>>(
                        positions, q, k, cache, pos_stride0, pos_stride1, q_stride0, k_stride0,
                        num_tokens, num_q_heads, total_heads, head_size, axis_mask);
                } else {
                    partial_mrope_rot64_reg_kernel<T, PosT, CacheT, WARPS, false, 0><<<grid, WARPS * 32, 0, stream>>>(
                        positions, q, k, cache, pos_stride0, pos_stride1, q_stride0, k_stride0,
                        num_tokens, num_q_heads, total_heads, head_size, axis_mask);
                }
            }
        };
        if (num_tokens < 64) {
            launch_warps.template operator()<1>(num_tokens);
        } else {
            launch_warps.template operator()<8>((num_tokens + 7) / 8);
        }
    } else {
        partial_mrope_generic_kernel<T, PosT, CacheT><<<num_tokens, 256, 0, stream>>>(
            positions, q, k, cache, pos_stride0, pos_stride1, q_stride0, k_stride0,
            num_tokens, num_q_heads, total_heads, head_size, rotary_dim,
            sec_t, sec_h, sec_w, is_2d, mrope_interleaved, is_neox_style);
    }
}

}  // namespace

void fused_partial_mrope_inplace(
    const at::Tensor& positions,
    at::Tensor& query,
    at::Tensor& key,
    const at::Tensor& cos_sin_cache,
    int64_t sec_t,
    int64_t sec_h,
    int64_t sec_w,
    int64_t head_size,
    int64_t rotary_dim,
    bool mrope_interleaved,
    bool is_neox_style) {
    TORCH_CHECK(positions.is_cuda() && query.is_cuda() && key.is_cuda() && cos_sin_cache.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(positions.dim() == 1 || positions.dim() == 2, "positions must be 1D or 2D");
    TORCH_CHECK(query.stride(-1) == 1 && key.stride(-1) == 1 && cos_sin_cache.is_contiguous(), "Last dim of q/k and cos_sin_cache must be contiguous");
    TORCH_CHECK(query.dtype() == key.dtype(), "query and key dtypes must match");

    const int64_t num_tokens = query.size(0);
    if (num_tokens == 0) return;

    const int64_t q_last = query.numel() / num_tokens;
    const int64_t k_last = key.numel() / num_tokens;
    const int num_q_heads = static_cast<int>(q_last / head_size);
    const int num_kv_heads = static_cast<int>(k_last / head_size);
    const int total_heads = num_q_heads + num_kv_heads;

    const bool is_2d = (positions.dim() == 2);
    const int64_t pos_stride0 = is_2d ? positions.stride(0) : 0;
    const int64_t pos_stride1 = positions.stride(-1);
    const int64_t q_stride0 = query.stride(0);
    const int64_t k_stride0 = key.stride(0);

    uint64_t axis_mask = 0ULL;
    if (is_2d && rotary_dim == 64) {
        if (mrope_interleaved && sec_t == 11 && sec_h == 11 && sec_w == 10) {
            constexpr uint64_t kQwen4Mask =
                (0x24ULL << 0) | (0x24ULL << 6) | (0x24ULL << 12) | (0x24ULL << 18) | (0x24ULL << 24) |
                (0x24ULL << 30) | (0x24ULL << 36) | (0x24ULL << 42) | (0x24ULL << 48) | (0x24ULL << 54) |
                (0ULL << 60) | (1ULL << 62);
            axis_mask = kQwen4Mask;
        } else {
            for (int p = 0; p < 32; ++p) {
                uint64_t ax = 0;
                if (mrope_interleaved) {
                    if ((p % 3 == 1) && (p < sec_h * 3)) ax = 1;
                    else if ((p % 3 == 2) && (p < sec_w * 3)) ax = 2;
                } else {
                    ax = (p < sec_t) ? 0 : ((p < sec_t + sec_h) ? 1 : 2);
                }
                axis_mask |= (ax << (p * 2));
            }
        }
    }

    const c10::cuda::OptionalCUDAGuard device_guard(query.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch_by_pos_and_cache = [&](auto* q_ptr, auto* k_ptr) {
        using T = std::remove_pointer_t<decltype(q_ptr)>;
        auto launch_by_cache = [&](const auto* pos_ptr) {
            using PosT = std::remove_pointer_t<std::remove_const_t<decltype(pos_ptr)>>;
            if (cos_sin_cache.scalar_type() == at::ScalarType::Float) {
                dispatch_kernel<T, PosT, float>(
                    pos_ptr, q_ptr, k_ptr, cos_sin_cache.data_ptr<float>(),
                    pos_stride0, pos_stride1, q_stride0, k_stride0,
                    static_cast<int>(num_tokens), num_q_heads, total_heads,
                    static_cast<int>(head_size), static_cast<int>(rotary_dim),
                    static_cast<int>(sec_t), static_cast<int>(sec_h), static_cast<int>(sec_w),
                    is_2d, mrope_interleaved, is_neox_style, axis_mask, stream);
            } else if (cos_sin_cache.scalar_type() == at::ScalarType::BFloat16) {
                dispatch_kernel<T, PosT, __nv_bfloat16>(
                    pos_ptr, q_ptr, k_ptr, reinterpret_cast<const __nv_bfloat16*>(cos_sin_cache.data_ptr<at::BFloat16>()),
                    pos_stride0, pos_stride1, q_stride0, k_stride0,
                    static_cast<int>(num_tokens), num_q_heads, total_heads,
                    static_cast<int>(head_size), static_cast<int>(rotary_dim),
                    static_cast<int>(sec_t), static_cast<int>(sec_h), static_cast<int>(sec_w),
                    is_2d, mrope_interleaved, is_neox_style, axis_mask, stream);
            } else if (cos_sin_cache.scalar_type() == at::ScalarType::Half) {
                dispatch_kernel<T, PosT, __half>(
                    pos_ptr, q_ptr, k_ptr, reinterpret_cast<const __half*>(cos_sin_cache.data_ptr<at::Half>()),
                    pos_stride0, pos_stride1, q_stride0, k_stride0,
                    static_cast<int>(num_tokens), num_q_heads, total_heads,
                    static_cast<int>(head_size), static_cast<int>(rotary_dim),
                    static_cast<int>(sec_t), static_cast<int>(sec_h), static_cast<int>(sec_w),
                    is_2d, mrope_interleaved, is_neox_style, axis_mask, stream);
            } else {
                TORCH_CHECK(false, "Unsupported cos_sin_cache dtype");
            }
        };

        if (positions.scalar_type() == at::ScalarType::Long) {
            launch_by_cache(positions.data_ptr<int64_t>());
        } else if (positions.scalar_type() == at::ScalarType::Int) {
            launch_by_cache(positions.data_ptr<int32_t>());
        } else {
            TORCH_CHECK(false, "positions must be int64 or int32");
        }
    };

    if (query.scalar_type() == at::ScalarType::BFloat16) {
        launch_by_pos_and_cache(
            reinterpret_cast<__nv_bfloat16*>(query.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(key.data_ptr<at::BFloat16>()));
    } else if (query.scalar_type() == at::ScalarType::Half) {
        launch_by_pos_and_cache(
            reinterpret_cast<__half*>(query.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(key.data_ptr<at::Half>()));
    } else {
        TORCH_CHECK(false, "query/key must be bfloat16 or float16");
    }

    C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwen4_ops

TORCH_LIBRARY_FRAGMENT(qwen4_ops, m) {
    m.def(
        "fused_partial_mrope_inplace(Tensor positions, Tensor(a!) query, Tensor(b!) key, "
        "Tensor cos_sin_cache, int sec_t, int sec_h, int sec_w, int head_size, int rotary_dim, "
        "bool mrope_interleaved=True, bool is_neox_style=True) -> ()");
}

TORCH_LIBRARY_IMPL(qwen4_ops, CUDA, m) {
    m.impl("fused_partial_mrope_inplace", &qwen4_ops::fused_partial_mrope_inplace);
}
