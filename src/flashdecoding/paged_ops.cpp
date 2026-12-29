// 分页解码的版本边界。调用者提供输出与 FP32 工作区，所有版本在当前流发射。
// 3D [B,Hq,D] 保持原 ABI。4D [B,M,Hq,D] 每条请求含 M 个因果查询，见 EVOLUTION.md。
// 四架构编译实测，优化版各有 26 个入口，全部 0 B spill。Meta 检查同时覆盖 3D 与 4D 查询。 详见 doc/M3.md。
#include "versions/v1_conflict_free_bf16_tc/api.cuh"
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <cmath>

namespace fd {
using T=at::Tensor;
cudaError_t naive(Params,cudaStream_t);
template<int V,bool Meta,bool Byte>
void checked(const T& q,const T& k,const T& v,const T& table,const T& lengths,
             T o,T po,T z,double sm,double ks,double vs,int64_t splits,int64_t policy) {
    // ================= (1) 在计算除法、偏移和 grid 前校验所有维度及类型 =================
    TORCH_CHECK(q.dim()==3 || (V==2 && q.dim()==4),"expected Q[B,H,D] or v2 Q[B,M,H,D]");
    TORCH_CHECK(q.scalar_type()==at::kHalf || q.scalar_type()==at::kBFloat16,"expected FP16 or BF16");
    TORCH_CHECK(k.dim()==4 && k.sizes()==v.sizes() && k.scalar_type()==v.scalar_type()
                && k.scalar_type()==(Byte?at::kFloat8_e4m3fn:q.scalar_type()),"invalid KV pages");
    int64_t b=q.size(0),m=q.dim()==4?q.size(1):1,h=q.size(-2),d=q.size(-1);
    int64_t hk=k.size(2),ps=k.size(1);
    TORCH_CHECK(b>0 && b<=65535 && (m==1 || m==2 || m==4 || m==8) && (d==128 || d==256)
                && h>0 && h*m<=65535 && hk>0 && h%hk==0 && h/hk<=16,"invalid B/M/GQA/D");
    TORCH_CHECK(k.size(0)>0 && k.size(0)<=INT32_MAX && k.size(3)==d &&
                (ps==1 || ps==16 || ps==64),"invalid page shape");
    if constexpr (V<0) TORCH_CHECK(ps==16 || ps==64,"E01 tiles require pages of 16 or 64");
    TORCH_CHECK(table.dim()==2 && table.size(0)==b && table.size(1)>0 &&
                table.size(1)<=INT32_MAX/ps/32 && table.scalar_type()==at::kInt &&
                lengths.dim()==1 && lengths.numel()==b && lengths.scalar_type()==at::kInt,
                "expected int32 block_table[B,P] and kv_lens[B]");
    TORCH_CHECK(o.sizes()==q.sizes() && o.scalar_type()==q.scalar_type(),"invalid output");
    TORCH_CHECK(splits>0 && splits<=1024 && po.scalar_type()==at::kFloat && z.scalar_type()==at::kFloat
                && po.numel()>=b*m*h*splits*d && z.numel()>=b*m*h*splits,"invalid partial capacity or dtype");
    for (auto& a:{q,k,v,o,table,lengths,po,z})
        TORCH_CHECK(a.device()==q.device() && a.is_contiguous(),"contiguous same-device buffers required");
    for (double scale:{sm,ks,vs}) TORCH_CHECK(float(scale)>0 && std::isfinite(float(scale)),"invalid scale");
    TORCH_CHECK(policy>=0 && policy<=2,"unknown precision experiment");
    if constexpr (!Meta) {
        // ================= (2) 保护设备、向量对齐和互斥写地址。图捕获不读取任何设备值 =================
        const c10::cuda::OptionalCUDAGuard guard(q.device());
        for (auto& a:{q,k,v,o,po})
            TORCH_CHECK(uintptr_t(a.data_ptr())%16==0,"misaligned vector buffer");
        for (auto& dst:{o,po,z}) for (auto& a:{q,k,v,table,lengths}) at::assert_no_overlap(dst,a);
        at::assert_no_overlap(o,po); at::assert_no_overlap(o,z); at::assert_no_overlap(po,z);
        Params p{q.data_ptr(),k.data_ptr(),v.data_ptr(),table.data_ptr<int>(),lengths.data_ptr<int>(),
            o.data_ptr(),po.data_ptr<float>(),z.data_ptr<float>(),int(b),int(m),int(h),int(hk),int(h/hk),
            int(d),int(ps),int(table.size(1)),int(k.size(0)),int(splits),float(sm),float(ks),float(vs),
            q.scalar_type()==at::kHalf,Byte,V==2};
        auto stream=c10::cuda::getCurrentCUDAStream();
        // (3) 原生 FP8 指令从 sm_89 开始。能力判断只读取主机上的设备属性。
        if (policy) {
            auto* prop=at::cuda::getCurrentDeviceProperties();
            if (prop->major*10+prop->minor<89) policy=0;
        }
        if constexpr (V<0) C10_CUDA_CHECK(naive(p,stream));
        else if constexpr (V==1) C10_CUDA_CHECK(run_v1(p,stream));
        else C10_CUDA_CHECK(run_v2(p,policy,stream));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
template<int V,bool Meta>
void same(const T& q,const T& k,const T& v,const T& bt,const T& l,T o,T po,T z,double sm,int64_t splits) {
    checked<V,Meta,false>(q,k,v,bt,l,o,po,z,sm,1.,1.,splits,0);
}
template<int V,bool Meta>
void fp8(const T& q,const T& k,const T& v,const T& bt,const T& l,T o,T po,T z,double sm,
         double ks,double vs,int64_t splits) {
    checked<V,Meta,true>(q,k,v,bt,l,o,po,z,sm,ks,vs,splits,0);
}

TORCH_LIBRARY_FRAGMENT(cute_flashdecoding,m) {
    const std::string args="(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_table, Tensor kv_lens, "
        "Tensor(a!) out, Tensor(b!) partial_o, Tensor(c!) partial_lse, float sm_scale, ";
    m.def(("naive_e01"+args+"int num_splits) -> ()").c_str());
    for (std::string prefix:{"v1_","v2_"}) {
        m.def((prefix+"paged_decode_fwd"+args+"int num_splits) -> ()").c_str());
        m.def((prefix+"paged_decode_fp8_fwd"+args+"float k_scale, float v_scale, int num_splits) -> ()").c_str());
    }
    m.def(("v2_fp8_experiment"+args+"float k_scale, float v_scale, int num_splits, int policy) -> ()").c_str());
}
template<bool Meta>
void bind(torch::Library& m) {
    m.impl("naive_e01",&same<-1,Meta>);
    m.impl("v1_paged_decode_fwd",&same<1,Meta>);
    m.impl("v1_paged_decode_fp8_fwd",&fp8<1,Meta>);
    m.impl("v2_paged_decode_fwd",&same<2,Meta>);
    m.impl("v2_paged_decode_fp8_fwd",&fp8<2,Meta>);
    m.impl("v2_fp8_experiment",&checked<2,Meta,true>);
}
TORCH_LIBRARY_IMPL(cute_flashdecoding,CUDA,m) { bind<false>(m); }
TORCH_LIBRARY_IMPL(cute_flashdecoding,Meta,m) { bind<true>(m); }
} // namespace fd
