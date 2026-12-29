// 训练 ABI 与 v0 一致，3D BF16 D64 左上对齐。扩展前向见 prefill()。
// 注册独立 v1/v2 schema，同一进程可同时持有三套路由。版本基准见 EVOLUTION.md。
// [M2 5070 Ti] B1 4K 因果 BF16 D64，v0 → v1 → v2 融合前反向 387.440 → 273.952 → 205.344 μs。
// dQ 长等待 7.70% → 1.70% → 0.86%。TMA 单线程等待降低此比例，但核时间略升，详见 EVOLUTION.md。
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include "versions/v2_causal_sched_gqa_d256/schedule.cuh"
#include "versions/v2_causal_sched_gqa_d256/wide.cuh"

namespace {
using T=at::Tensor;
using Opt=std::optional<T>;
using fa_v1::BF;
using Pair=std::tuple<T,T>;
using Triple=std::tuple<T,T,T>;

BF* ptr(const T& x) { return static_cast<BF*>(x.data_ptr()); }
bool aligned(const T& x) { return reinterpret_cast<uintptr_t>(x.data_ptr())%16==0; }
// 只有 3D 训练入口允许整理。连续视图也可能带非零 storage_offset，须再检查首地址。
T prepare(const T& x) {
    if (x.is_contiguous() && aligned(x)) return x;
    return x.clone(at::MemoryFormat::Contiguous);
}
int sms() { return at::cuda::getCurrentDeviceProperties()->multiProcessorCount; }
void validate(const T& q,const T& k,const T& v) {
    TORCH_CHECK(q.dim()==k.dim() && (q.dim()==3 || q.dim()==4) && k.sizes()==v.sizes()
                && q.size(-1)==k.size(-1), "inconsistent Q/K/V dimensions");
    for (const auto& x : {q,k,v}) {
        TORCH_CHECK(x.device()==q.device() && x.scalar_type()==q.scalar_type(),"mixed devices or types");
        for (auto n:x.sizes()) TORCH_CHECK(n>0 && n<INT32_MAX/2,"invalid dimension");
    }
}
void train(const T& q,const T& k,const T& v) {
    validate(q,k,v);
    TORCH_CHECK(q.dim()==3 && q.size(2)==64 && q.scalar_type()==at::kBFloat16
                && q.size(0)==k.size(0) && q.size(0)<=65535,"expected [B,N,64] BF16");
}
Pair allocate(const T& q) {
    return {at::empty(q.sizes(),q.options()),
            at::empty(q.sizes().slice(0,q.dim()-1),q.options().dtype(at::kFloat))};
}
fa_v1::Inputs inputs(const T& q,const T& k,const T& v,const T& o,const T& l) {
    return {ptr(q),ptr(k),ptr(v),ptr(o),l.data_ptr<float>(),int(q.size(0)),int(q.size(1)),int(k.size(1))};
}

// ================= D64。小网格才分配 FP32 分段暂存，长序列按 v1 单次扫描 =================
template<bool V2>
void run(const T& q,const T& k,const T& v,const T& o,const T& l,bool causal) {
    const c10::cuda::CUDAGuard guard(q.device());
    auto stream=c10::cuda::getCurrentCUDAStream();
    auto x=prepare(q), y=prepare(k), z=prepare(v);
    auto a=inputs(x,y,z,o,l);
    if (V2 && fa_v2::paired(a,causal,sms())) {
        auto work=at::empty({fa_v2::FwdParts-1,a.b,a.nq,65},l.options());
        C10_CUDA_CHECK(fa_v2::forward(a,work.data_ptr<float>(),stream));
    } else C10_CUDA_CHECK(fa_v1::forward(a,causal,stream));
}
template<bool V2,bool Meta>
void out(const T& q,const T& k,const T& v,bool causal,const T& o,const T& l) {
    train(q,k,v);
    TORCH_CHECK(o.sizes()==q.sizes() && o.scalar_type()==q.scalar_type() && o.device()==q.device()
                && l.sizes()==q.sizes().slice(0,2) && l.scalar_type()==at::kFloat && l.device()==q.device()
                && o.is_contiguous() && l.is_contiguous(),"invalid output buffers");
    if constexpr (!Meta) {
        TORCH_CHECK(aligned(o) && aligned(l),"unaligned output");
        for (auto& x:{q,k,v}) {
            at::assert_no_overlap(x,o);
            at::assert_no_overlap(x,l);
        }
        at::assert_no_overlap(o,l);
        run<V2>(q,k,v,o,l,causal);
    }
}
template<bool Meta>
Pair basic(const T& q,const T& k,const T& v,bool causal) {
    train(q,k,v);
    auto [o,l]=allocate(q);
    if constexpr (!Meta) run<false>(q,k,v,o,l,causal);
    return {o,l};
}

// ================= v2。3D 的 H=1 与 packed 的 T 维由是否传前缀和区分 =================
template<bool Meta>
Pair prefill(const T& q,const T& k,const T& v,bool causal,const Opt& cuq,const Opt& cuk,
             int64_t maxq,int64_t maxk,std::optional<bool> bottom_right) {
    validate(q,k,v);
    bool packed=cuq.has_value(), flat=!packed && q.dim()==3;
    TORCH_CHECK(packed==cuk.has_value(),"provide both prefix arrays");
    bool right=bottom_right.value_or(!flat);
    if (!packed) TORCH_CHECK(q.size(0)==k.size(0) && !maxq && !maxk,"invalid dense batch or maxima");
    if (flat && !right && q.size(2)==64 && q.scalar_type()==at::kBFloat16) {
        train(q,k,v);
        auto [o,l]=allocate(q);
        if constexpr (!Meta) run<true>(q,k,v,o,l,causal);
        return {o,l};
    }
    if (packed) {
        TORCH_CHECK(q.dim()==3 && cuq->dim()==1 && cuq->sizes()==cuk->sizes() && cuq->numel()>1,
                    "packed tensors require cu_seqlens[B+1]");
        for (const auto& t:{*cuq,*cuk})
            TORCH_CHECK(t.device()==q.device() && t.is_contiguous() && t.scalar_type()==at::kInt,
                        "prefix arrays must be contiguous int32 on the input device");
        TORCH_CHECK(maxq>0 && maxq<INT32_MAX/2 && maxk>0 && maxk<INT32_MAX/2,"invalid packed maxima");
    }
    int64_t b=packed ? cuq->numel()-1 : q.size(0);
    int hq=flat ? 1 : q.size(-2), hk=flat ? 1 : k.size(-2), d=q.size(-1);
    TORCH_CHECK(b<=65535 && hq<=65535 && hq%hk==0,"invalid grid or GQA head ratio");
    TORCH_CHECK((d==64 || d==128 || d==256) && (q.scalar_type()==at::kHalf ||
                q.scalar_type()==at::kBFloat16),"expected D64/128/256 BF16 or FP16");
    // (1) 不整理 4D/packed 视图。任一实际参与寻址的外维步长都必须保持 16 B 对齐。
    for (const auto& x:{q,k,v}) {
        TORCH_CHECK(x.stride(-1)==1,"last dimension must be contiguous");
        for (int i=0;i<x.dim()-1;++i)
            TORCH_CHECK(x.size(i)==1 || x.stride(i)%8==0,"unaligned row stride");
        if constexpr (!Meta) TORCH_CHECK(aligned(x),"unaligned storage offset");
    }
    auto [o,l]=allocate(q);
    if constexpr (!Meta) {
        const c10::cuda::CUDAGuard guard(q.device());
        auto view=[&](const T& x)->fa_v2::View {
            return {x.data_ptr(),packed?0:x.stride(0),x.stride(packed?0:1),flat?0:x.stride(-2)};
        };
        // (2) 物理总长和单样本上界分别传入。不在 host 读 GPU 前缀和，支持流内重放。
        fa_v2::Wide a{view(q),view(k),view(v),o.data_ptr(),l.data_ptr<float>(),
            packed?cuq->data_ptr<int>():nullptr,packed?cuk->data_ptr<int>():nullptr,
            int(b),int(packed?maxq:q.size(1)),int(packed?maxk:k.size(1)),
            int(q.size(packed?0:1)),int(k.size(packed?0:1)),hq,hk,d,causal,right,
            q.scalar_type()==at::kHalf};
        C10_CUDA_CHECK(fa_v2::prefill(a,c10::cuda::getCurrentCUDAStream()));
    }
    return {o,l};
}

// ================= 反向。dQacc 只需 empty，preprocess 在同一条流上完成清零 =================
template<bool V2,bool Meta>
Triple backward(const T& q,const T& k,const T& v,const T& o,const T& l,const T& go,
                bool causal,bool fused) {
    train(q,k,v);
    train(q,o,go);
    TORCH_CHECK(o.sizes()==q.sizes() && l.sizes()==q.sizes().slice(0,2)
                && l.device()==q.device() && l.scalar_type()==at::kFloat,"invalid O or L2");
    auto dq=at::empty(q.sizes(),q.options()),dk=at::empty(k.sizes(),k.options()),dv=at::empty(v.sizes(),v.options());
    if constexpr (!Meta) {
        const c10::cuda::CUDAGuard guard(q.device());
        auto s=c10::cuda::getCurrentCUDAStream();
        auto x=prepare(q),y=prepare(k),z=prepare(v),r=prepare(o),e=prepare(l),d=prepare(go);
        auto delta=at::empty_like(e), acc=fused ? at::empty(q.sizes(),l.options()) : T();
        auto a=inputs(x,y,z,r,e);
        fa_v1::Grad g{ptr(d),ptr(dq),ptr(dk),ptr(dv),delta.data_ptr<float>(),fused?acc.data_ptr<float>():nullptr};
        if (V2 && fa_v2::paired(a,causal,sms())) {
            auto work=at::empty({fused?2:3,fa_v2::BwdParts-1,a.b,a.nq,64},l.options());
            C10_CUDA_CHECK(fa_v2::backward(a,g,work.data_ptr<float>(),s));
        } else C10_CUDA_CHECK(fa_v1::backward(a,g,causal,s));
    }
    return {dq,dk,dv};
}
}

TORCH_LIBRARY_FRAGMENT(transformer_kernel,m) {
    m.def("fa_v1_fwd(Tensor q, Tensor k, Tensor v, bool causal=False) -> (Tensor, Tensor)");
    m.def("fa_v2_fwd(Tensor q, Tensor k, Tensor v, bool causal=False, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, int max_seqlen_q=0, int max_seqlen_k=0, bool? bottom_right=None) -> (Tensor, Tensor)");
    for (std::string version:{"fa_v1","fa_v2"}) {
        m.def((version+"_out(Tensor q, Tensor k, Tensor v, bool causal, Tensor(a!) o, Tensor(b!) l2) -> ()").c_str());
        m.def((version+"_bwd(Tensor q, Tensor k, Tensor v, Tensor o, Tensor l2, Tensor do, bool causal=False, bool fused=False) -> (Tensor, Tensor, Tensor)").c_str());
    }
}
template<bool Meta>
void register_ops(torch::Library& m) {
    m.impl("fa_v1_fwd",&basic<Meta>);
    m.impl("fa_v2_fwd",&prefill<Meta>);
    m.impl("fa_v1_out",&out<false,Meta>);
    m.impl("fa_v2_out",&out<true,Meta>);
    m.impl("fa_v1_bwd",&backward<false,Meta>);
    m.impl("fa_v2_bwd",&backward<true,Meta>);
}
TORCH_LIBRARY_IMPL(transformer_kernel, CUDA, m) { register_ops<false>(m); }
TORCH_LIBRARY_IMPL(transformer_kernel, Meta, m) { register_ops<true>(m); }
