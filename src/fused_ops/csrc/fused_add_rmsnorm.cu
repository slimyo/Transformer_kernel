#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace qwen4_ops {

template <typename T>
struct VecTraits;

template <>
struct VecTraits<__nv_bfloat16> {
    using Pair = __nv_bfloat162;
    static __device__ __forceinline__ float2 to_float2(Pair v) {
        return __bfloat1622float2(v);
    }
    static __device__ __forceinline__ Pair from_float2(float2 v) {
        return __float22bfloat162_rn(v);
    }
};

template <>
struct VecTraits<__half> {
    using Pair = __half2;
    static __device__ __forceinline__ float2 to_float2(Pair v) {
        return __half22float2(v);
    }
    static __device__ __forceinline__ Pair from_float2(float2 v) {
        return __float22half2_rn(v);
    }
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

template <typename T, int THREADS>
__global__ __launch_bounds__(THREADS) void fused_add_rmsnorm_kernel(
    T* __restrict__ input,
    T* __restrict__ residual,
    const T* __restrict__ weight,
    const int hidden_size,
    const float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_vec = hidden_size >> 3;  // 8 elements (16 bytes) per uint4

    using Pair = typename VecTraits<T>::Pair;
    uint4* x_vec = reinterpret_cast<uint4*>(input + static_cast<int64_t>(row) * hidden_size);
    uint4* r_vec = reinterpret_cast<uint4*>(residual + static_cast<int64_t>(row) * hidden_size);
    const uint4* w_vec = reinterpret_cast<const uint4*>(weight);

    float sum_sq = 0.0f;

    // Fast path for K == 2048 with THREADS == 256 (1 uint4 = 8 elems/thread) + packed bf16x2
    if (num_vec == THREADS) {
        uint4 xv = x_vec[tid];
        uint4 rv = r_vec[tid];
        uint4 wv = __ldg(w_vec + tid);

        Pair* xp = reinterpret_cast<Pair*>(&xv);
        Pair* rp = reinterpret_cast<Pair*>(&rv);
        const Pair* wp = reinterpret_cast<const Pair*>(&wv);

        float2 r_f[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = VecTraits<T>::to_float2(xp[p]);
            float2 rf = VecTraits<T>::to_float2(rp[p]);
            float2 sf{xf.x + rf.x, xf.y + rf.y};
            r_f[p] = sf;
            rp[p] = VecTraits<T>::from_float2(sf);
            sum_sq += sf.x * sf.x + sf.y * sf.y;
        }
        r_vec[tid] = rv;

        constexpr int NUM_WARPS = THREADS / 32;
        __shared__ float smem_reduce[NUM_WARPS];
        sum_sq = warp_reduce_sum(sum_sq);
        if ((tid & 31) == 0) smem_reduce[tid >> 5] = sum_sq;
        __syncthreads();

        float total_sq = (tid < NUM_WARPS) ? smem_reduce[tid] : 0.0f;
        if (tid < 32) {
#pragma unroll
            for (int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
                total_sq += __shfl_xor_sync(0xffffffff, total_sq, offset);
            }
            if (tid == 0) smem_reduce[0] = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();
        const float inv_rms = smem_reduce[0];

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 wf = VecTraits<T>::to_float2(wp[p]);
            xp[p] = VecTraits<T>::from_float2(float2{r_f[p].x * inv_rms * wf.x, r_f[p].y * inv_rms * wf.y});
        }
        x_vec[tid] = xv;
        return;
    }

    // Generic path
    for (int i = tid; i < num_vec; i += THREADS) {
        uint4 xv = x_vec[i];
        uint4 rv = r_vec[i];
        Pair* xp = reinterpret_cast<Pair*>(&xv);
        Pair* rp = reinterpret_cast<Pair*>(&rv);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = VecTraits<T>::to_float2(xp[p]);
            float2 rf = VecTraits<T>::to_float2(rp[p]);
            float2 sf{xf.x + rf.x, xf.y + rf.y};
            rp[p] = VecTraits<T>::from_float2(sf);
            sum_sq += sf.x * sf.x + sf.y * sf.y;
        }
        r_vec[i] = rv;
    }

    constexpr int NUM_WARPS = THREADS / 32;
    __shared__ float smem_reduce[NUM_WARPS];
    sum_sq = warp_reduce_sum(sum_sq);
    if ((tid & 31) == 0) smem_reduce[tid >> 5] = sum_sq;
    __syncthreads();

    float total_sq = (tid < NUM_WARPS) ? smem_reduce[tid] : 0.0f;
    if (tid < 32) {
#pragma unroll
        for (int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
            total_sq += __shfl_xor_sync(0xffffffff, total_sq, offset);
        }
        if (tid == 0) smem_reduce[0] = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = smem_reduce[0];

    for (int i = tid; i < num_vec; i += THREADS) {
        uint4 rv = r_vec[i];
        uint4 wv = __ldg(w_vec + i);
        uint4 out_v;
        const Pair* rp = reinterpret_cast<const Pair*>(&rv);
        const Pair* wp = reinterpret_cast<const Pair*>(&wv);
        Pair* op = reinterpret_cast<Pair*>(&out_v);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 rf = VecTraits<T>::to_float2(rp[p]);
            float2 wf = VecTraits<T>::to_float2(wp[p]);
            op[p] = VecTraits<T>::from_float2(float2{rf.x * inv_rms * wf.x, rf.y * inv_rms * wf.y});
        }
        x_vec[i] = out_v;
    }
}

void fused_add_rmsnorm(
    at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps) {
    TORCH_CHECK(input.is_cuda() && residual.is_cuda() && weight.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(input.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(), "All tensors must be contiguous");
    TORCH_CHECK(input.sizes() == residual.sizes(), "input and residual shapes must match");
    TORCH_CHECK(input.dtype() == residual.dtype() && input.dtype() == weight.dtype(), "dtypes must match");

    const int64_t hidden_size = input.size(-1);
    TORCH_CHECK(hidden_size % 8 == 0, "hidden_size must be divisible by 8");
    const int64_t num_rows = input.numel() / hidden_size;
    if (num_rows == 0) return;

    const c10::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int THREADS = 256;
    if (input.scalar_type() == at::ScalarType::BFloat16) {
        fused_add_rmsnorm_kernel<__nv_bfloat16, THREADS><<<num_rows, THREADS, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            static_cast<int>(hidden_size), static_cast<float>(eps));
    } else if (input.scalar_type() == at::ScalarType::Half) {
        fused_add_rmsnorm_kernel<__half, THREADS><<<num_rows, THREADS, 0, stream>>>(
            reinterpret_cast<__half*>(input.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(residual.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            static_cast<int>(hidden_size), static_cast<float>(eps));
    } else {
        TORCH_CHECK(false, "Unsupported dtype; only bfloat16 and float16 are supported");
    }
    C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwen4_ops

TORCH_LIBRARY_FRAGMENT(qwen4_ops, m) {
    m.def("fused_add_rmsnorm(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps=1e-6) -> ()");
}

TORCH_LIBRARY_IMPL(qwen4_ops, CUDA, m) {
    m.impl("fused_add_rmsnorm", &qwen4_ops::fused_add_rmsnorm);
}
