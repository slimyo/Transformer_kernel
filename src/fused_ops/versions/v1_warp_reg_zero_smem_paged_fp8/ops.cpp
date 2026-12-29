// v1 注册层。_out 与普通接口共用校验和发射。append_cache 只给基线做独立追加。
// 两种投影视图共享同一个 ABI，扁平 slot 与物理页大小无关。对照见 ../../EVOLUTION.md。
// sm_120 Qwen4 对齐路径实测，BF16 / FP8 池各用 32 / 36 个寄存器，静态和动态共享内存均为 0 B。 详见 doc/M3.md。
#include "params.cuh"
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cmath>

namespace prep_v1 {
using T=at::Tensor;
using Opt=std::optional<T>;
using Mask=std::optional<int64_t>;
constexpr auto BF=at::kBFloat16, Half=at::kHalf;

// ================= (1) 页池共有的地址不变式。行可不连续，向量写回的首元素须对齐 =================
void row(const T& a,const T& x,int64_t width) {
    TORCH_CHECK(a.dim()==2 && a.size(0)==x.size(0) && a.size(1)==width &&
                a.stride(1)==1 && a.stride(0)>=width && a.scalar_type()==x.scalar_type() &&
                a.device()==x.device(),"expected row-strided [T,W]");
}
void index(const T& i) {
    TORCH_CHECK(i.scalar_type()==at::kLong || i.scalar_type()==at::kInt,"indices must be int32 or int64");
}
void pools(const T& x,const T& loc,const T& k,const T& v,double ks,double vs) {
    TORCH_CHECK(x.dim()==2 && (x.scalar_type()==BF || x.scalar_type()==Half),"expected BF16/FP16 [T,W]");
    TORCH_CHECK((k.dim()==3 || k.dim()==4) && k.sizes()==v.sizes() && k.numel()>0
        && k.scalar_type()==v.scalar_type() && (k.scalar_type()==x.scalar_type() ||
        k.scalar_type()==at::kFloat8_e4m3fn),"invalid paged KV tensors");
    int64_t d=k.size(-1), hk=k.size(-2);
    TORCH_CHECK((d==128 || d==256) && hk<=65535 && x.size(0)<=INT32_MAX/(2*hk),"invalid KV geometry");
    TORCH_CHECK(loc.dim()==1 && loc.size(0)==x.size(0),"invalid slots");
    index(loc);
    for (auto& a:{k,v,loc}) TORCH_CHECK(a.device()==x.device() && a.is_contiguous(),"invalid device or strides");
    for (double scale:{ks,vs}) TORCH_CHECK(float(scale)>0 && std::isfinite(float(scale)),"invalid scale");
}
void distinct(const T& dst,std::initializer_list<T> tensors) {
    TORCH_CHECK(!dst.numel() || uintptr_t(dst.data_ptr())%16==0,"unaligned destination");
    for (auto& a:tensors) at::assert_no_overlap(dst,a);
}
Index idx(const T& a) { return {a.data_ptr(),a.scalar_type()==at::kLong}; }
void common(Params& p,const T& k,const T& v,const T& loc,double ks,double vs) {
    p.hk=k.size(-2);
    p.kp=k.data_ptr();
    p.vp=v.data_ptr();
    p.n=loc.numel();
    p.capacity=k.numel()/p.hk/k.size(-1);
    p.fp8=k.scalar_type()==at::kFloat8_e4m3fn;
    p.ks=ks;
    p.vs=vs;
    p.loc=idx(loc);
}
uint64_t axis_mask(Mask mask) {
    uint64_t result=0;
    if (mask) result=uint64_t(*mask);
    else for (int i=0;i<32;++i) result|=uint64_t(i%3)<<(2*i);
    // 同一对 bit 同为 1 表示非法轴 3。最高位也可用，dispatcher int 按二补码传输。
    TORCH_CHECK(!(result & (result>>1) & 0x5555555555555555ULL),"invalid M-RoPE axis 3");
    return result;
}

// ================= (2) 预分配路径。所有地址来自参数，无设备分配或主机读取 CUDA 值 =================
template<bool Meta,bool Learn=false>
void out(const T& x,const T& wq,const T& wk,const T& pos,const T& table,const T& loc,
         T k,T v,T q,T gate,int64_t hq,bool has_gate,double eps,double shift,bool rounding,
         double ks,double vs,Mask mask,const Opt& kin,const Opt& vin) {
    pools(x,loc,k,v,ks,vs);
    int64_t n=x.size(0),hk=k.size(-2),d=k.size(-1);
    TORCH_CHECK(hq>0 && hq<=65535 && hq%hk==0 && n<=INT32_MAX/(hq+2*hk),"invalid Q heads");
    TORCH_CHECK(kin.has_value()==vin.has_value(),"provide both K and V sources");
    int64_t width=hq*(1+int(has_gate))*d;
    row(x,x,width+(kin ? 0 : 2*hk*d));
    if (kin) { row(*kin,x,hk*d); row(*vin,x,hk*d); }
    TORCH_CHECK(wq.dim()==1 && wq.numel()==d && wk.sizes()==wq.sizes() &&
                wq.scalar_type()==wk.scalar_type() && (wq.scalar_type()==x.scalar_type() ||
                wq.scalar_type()==at::kFloat),"invalid weights");
    TORCH_CHECK((pos.dim()==1 || (pos.dim()==2 && pos.size(0)==3)) && pos.size(-1)==n,"invalid positions");
    index(pos);
    TORCH_CHECK(table.dim()==2 && table.size(0)>0 && table.size(1)==64 &&
        (table.scalar_type()==at::kFloat || table.scalar_type()==BF || table.scalar_type()==Half),
        "expected [L,64] floating point table");
    TORCH_CHECK(q.sizes()==at::IntArrayRef({n,hq,d}) && gate.sizes()==at::IntArrayRef({n,has_gate?hq:0,d})
        && q.scalar_type()==x.scalar_type() && gate.scalar_type()==x.scalar_type(),"invalid outputs");
    for (auto& a:{q,gate,wq,wk,pos,table})
        TORCH_CHECK(a.device()==x.device() && a.is_contiguous(),"noncontiguous or mixed devices");
    TORCH_CHECK(float(eps)>0 && std::isfinite(float(eps)) && std::isfinite(float(shift)),"invalid norm");
    auto axes=axis_mask(mask);
    if constexpr (!Meta) {
        const c10::cuda::OptionalCUDAGuard guard(x.device());
        for (auto& dest:{q,gate,k,v}) {
            distinct(dest,{x,wq,wk,pos,table,loc});
            if (kin) distinct(dest,{*kin,*vin});
        }
        distinct(q,{gate,k,v}); distinct(gate,{k,v}); distinct(k,{v});
        if (!n) return;
        Params p{};
        common(p,k,v,loc,ks,vs);
        p.x={x.data_ptr(),x.stride(0)};
        // 打包视图的首元素和步长分别处理，避免在 _out 调用中 split 或生成临时张量。
        auto* start=static_cast<const uint16_t*>(x.data_ptr());
        p.k=kin ? Row{kin->data_ptr(),kin->stride(0)} : Row{start+width,x.stride(0)};
        p.v=vin ? Row{vin->data_ptr(),vin->stride(0)} : Row{start+width+hk*d,x.stride(0)};
        p.wq=wq.data_ptr(); p.wk=wk.data_ptr(); p.table=table.data_ptr();
        p.pos=idx(pos); p.q=q.data_ptr(); p.gate=gate.data_ptr(); p.max_pos=table.size(0);
        p.axes=axes; p.hq=hq; p.table_kind=table.scalar_type()==at::kFloat?0:(table.scalar_type()==BF?1:2);
        p.eps=eps; p.shift=shift; p.gate_in=has_gate; p.multi=pos.dim()==2;
        p.round_norm=rounding; p.fp32_weight=wq.scalar_type()==at::kFloat;
        if constexpr (Learn) {
            // 仅教学版本显式保存拆头、归一化、旋转与量化结果。中间张量的分配和发射在同一流。
            auto mid=[&](){return at::empty({n,hk,d},x.options());};
            auto qr=at::empty_like(q),kr=mid(),vr=mid(),rot=mid();
            auto nq=at::empty_like(q,x.options().dtype(at::kFloat));
            auto nk=at::empty_like(kr,x.options().dtype(at::kFloat));
            auto k8=at::empty({p.fp8?n:0,hk,d},x.options().dtype(at::kByte));
            auto v8=at::empty_like(k8);
            Steps tmp{qr.data_ptr(),kr.data_ptr(),vr.data_ptr(),rot.data_ptr(),nq.template data_ptr<float>(),
                      nk.template data_ptr<float>(),k8.template data_ptr<uint8_t>(),v8.template data_ptr<uint8_t>()};
            naive(p,tmp,x.scalar_type()==Half,d,c10::cuda::getCurrentCUDAStream());
        } else launch(p,x.scalar_type()==Half,d,c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
template<bool Meta,bool Learn=false>
std::tuple<T,T> alloc(const T& x,const T& wq,const T& wk,const T& pos,const T& table,const T& loc,
    T k,T v,int64_t hq,bool g,double eps,double shift,bool rounding,double ks,double vs,
    Mask mask,const Opt& kin,const Opt& vin) {
    pools(x,loc,k,v,ks,vs);
    TORCH_CHECK(hq>0 && hq<=65535 && x.size(1)>=(1+int(g))*hq*k.size(-1),"invalid Q width");
    auto q=at::empty({x.size(0),hq,k.size(-1)},x.options());
    auto gate=at::empty({x.size(0),g?hq:0,k.size(-1)},x.options());
    out<Meta,Learn>(x,wq,wk,pos,table,loc,k,v,q,gate,hq,g,eps,shift,rounding,ks,vs,mask,kin,vin);
    return {q,gate};
}

// ================= (3) 对照的第二个核接受同行跨度 K/V，仍使用相同舍入点和 slot =================
template<bool Meta>
void cache(const T& kin,const T& vin,const T& loc,T k,T v,double ks,double vs) {
    pools(kin,loc,k,v,ks,vs);
    for (auto& a:{kin,vin}) row(a,kin,k.size(-2)*k.size(-1));
    if constexpr (!Meta) {
        const c10::cuda::OptionalCUDAGuard guard(kin.device());
        distinct(k,{kin,vin,loc,v}); distinct(v,{kin,vin,loc});
        Params p{};
        common(p,k,v,loc,ks,vs);
        p.k={kin.data_ptr(),kin.stride(0)};
        p.v={vin.data_ptr(),vin.stride(0)};
        write_cache(p,kin.scalar_type()==Half,k.size(-1),c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
TORCH_LIBRARY_FRAGMENT(transformer_kernel,m) {
    std::string inputs="Tensor x, Tensor q_weight, Tensor k_weight, Tensor positions, Tensor cos_sin, "
        "Tensor out_cache_loc, Tensor(a!) k_cache, Tensor(b!) v_cache, ";
    std::string suffix="int hq, bool has_gate=True, float eps=1e-6, float weight_shift=1., bool round_norm=True, "
        "float k_scale=1., float v_scale=1., int? axis_mask=None, Tensor? k_src=None, Tensor? v_src=None)";
    m.def(("naive_append("+inputs+suffix+" -> (Tensor, Tensor)").c_str());
    m.def(("append_v1("+inputs+suffix+" -> (Tensor, Tensor)").c_str());
    m.def(("fused_qk_rmsnorm_mrope_paged_kv_quant_append_out("+inputs+
            "Tensor(c!) q_out, Tensor(d!) gate_out, "+suffix+" -> ()").c_str());
    m.def("append_cache(Tensor k_src, Tensor v_src, Tensor loc, Tensor(a!) k_cache, Tensor(b!) v_cache, "
          "float k_scale, float v_scale) -> ()");
}
template<bool Meta>
void bind(torch::Library& m) {
    m.impl("naive_append",&alloc<Meta,true>);
    m.impl("append_v1",&alloc<Meta,false>);
    m.impl("fused_qk_rmsnorm_mrope_paged_kv_quant_append_out",&out<Meta,false>);
    m.impl("append_cache",&cache<Meta>);
}
TORCH_LIBRARY_IMPL(transformer_kernel,CUDA,m) { bind<false>(m); }
TORCH_LIBRARY_IMPL(transformer_kernel,Meta,m) { bind<true>(m); }
} // namespace prep_v1
