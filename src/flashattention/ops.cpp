// E06 v0 的 torch.ops 入口。Q,K,V,O,dO 为 [B,N,64] BF16，L2 为 [B,Nq] FP32。
// causal 是左上对齐 j<=i。此层只把张量和流交给封存的 C ABI，保留分离与融合两种反向。
// 5070 Ti 的 v0 资源、4K 采样与反例见 EVOLUTION.md。该封装没有引入新的内核优化。
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/bfloat16.h>
#include <torch/library.h>

// ================= 与封存的 forward.cu、backward.cu 对齐 =================
namespace fa {
using BF = cutlass::bfloat16_t;
struct Config {
    int bq, bk, stages, reverse_blocks, ilp_reduce, lazy_rescale, alias_q, smem_slack, use_swizzle;
};
}
extern "C" int flash_fwd_cute(const fa::BF*, const fa::BF*, const fa::BF*, fa::BF*, float*,
                              int, int, int, int, const fa::Config*, cudaStream_t);
extern "C" int flash_bwd_cute(const fa::BF*, const fa::BF*, const fa::BF*, const fa::BF*,
                              const float*, const fa::BF*, fa::BF*, fa::BF*, fa::BF*, float*,
                              float*, int, int, int, int, cudaStream_t);
namespace {
using T = at::Tensor;

void check(const T& q, const T& k, const T& v) {
    TORCH_CHECK(q.dim()==3 && k.dim()==3 && k.sizes()==v.sizes() && q.size(0)==k.size(0)
                && q.size(2)==64 && k.size(2)==64, "expected [B,Nq,64] and matching K,V [B,Nk,64]");
    TORCH_CHECK(q.size(0)>0 && q.size(0)<=65535 && q.size(1)>0 && k.size(1)>0
                && q.size(1)<INT32_MAX-128 && k.size(1)<INT32_MAX-128, "invalid CTA grid");
    for (const auto& x : {q,k,v}) {
        TORCH_CHECK(x.device()==q.device() && x.scalar_type()==at::kBFloat16, "expected same-device BF16");
    }
}

// 一次 cp.async 读 16 B。窄切片即使 contiguous 也可能从奇数元素开始。
T aligned(const T& x) {
    if (!x.is_contiguous() || reinterpret_cast<uintptr_t>(x.data_ptr())%16)
        return x.clone(at::MemoryFormat::Contiguous);
    return x;
}
fa::BF* ptr(const T& x) { return static_cast<fa::BF*>(x.data_ptr()); }

// ================= 1. 分配 O、以 2 为底的 LSE，再走 E06 默认配置 =================
template<bool Meta>
std::tuple<T,T> forward(const T& q, const T& k, const T& v, bool causal) {
    check(q,k,v);
    auto out = at::empty(q.sizes(),q.options());
    auto l2 = at::empty({q.size(0),q.size(1)},q.options().dtype(at::kFloat));
    if constexpr (!Meta) {
        const c10::cuda::CUDAGuard guard(q.device());
        fa::Config cfg{64,64,2,1,0,0,0,1024,1};
        int rc = flash_fwd_cute(ptr(aligned(q)),ptr(aligned(k)),ptr(aligned(v)),ptr(out),
                                l2.data_ptr<float>(),q.size(0),q.size(1),k.size(1),causal,&cfg,
                                c10::cuda::getCurrentCUDAStream());
        C10_CUDA_CHECK(static_cast<cudaError_t>(rc));
    }
    return {out,l2};
}

// ================= 2. dKV 独写；融合时用 FP32 接收多个 key CTA 的 dQ =================
template<bool Meta>
std::tuple<T,T,T> backward(const T& q, const T& k, const T& v, const T& o, const T& l2,
                           const T& go, bool causal, bool fused) {
    check(q,k,v);
    check(q,o,go);
    TORCH_CHECK(o.sizes()==q.sizes() && l2.device()==q.device() && l2.scalar_type()==at::kFloat
                && l2.sizes()==q.sizes().slice(0,2), "O, L2 or dO mismatch");
    auto dk = at::empty(k.sizes(),k.options()), dv = at::empty(v.sizes(),v.options());
    if constexpr (Meta) return {at::empty(q.sizes(),q.options()),dk,dv};
    const c10::cuda::CUDAGuard guard(q.device());
    auto delta = at::empty(l2.sizes(),l2.options());
    auto dq = fused ? at::zeros(q.sizes(),q.options().dtype(at::kFloat)) : at::empty(q.sizes(),q.options());
    // (1) 空指针决定是单个融合梯度核，还是 dKV、dQ 各一条发射。
    int rc = flash_bwd_cute(ptr(aligned(q)),ptr(aligned(k)),ptr(aligned(v)),ptr(aligned(o)),
                            aligned(l2).data_ptr<float>(),ptr(aligned(go)),fused ? nullptr : ptr(dq),
                            ptr(dk),ptr(dv),delta.data_ptr<float>(),fused ? dq.data_ptr<float>() : nullptr,
                            q.size(0),q.size(1),k.size(1),causal,c10::cuda::getCurrentCUDAStream());
    C10_CUDA_CHECK(static_cast<cudaError_t>(rc));
    // (2) 流上所有原子累加完成后再做 dQ / sqrt(64)，保持与 Python 路由相同的舍入点。
    if (fused) dq = dq.mul_(0.125).to(at::kBFloat16);
    return {dq,dk,dv};
}
}

TORCH_LIBRARY_FRAGMENT(transformer_kernel, m) {
    m.def("flash_fwd(Tensor q, Tensor k, Tensor v, bool causal=False) -> (Tensor, Tensor)");
    m.def("flash_bwd(Tensor q, Tensor k, Tensor v, Tensor o, Tensor l2, Tensor do, bool causal=False, bool fused=False) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(transformer_kernel, CUDA, m) {
    m.impl("flash_fwd", &forward<false>);
    m.impl("flash_bwd", &backward<false>);
}
TORCH_LIBRARY_IMPL(transformer_kernel, Meta, m) {
    m.impl("flash_fwd", &forward<true>);
    m.impl("flash_bwd", &backward<true>);
}
