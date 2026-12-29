// Qwen4 注意力前处理 v0。每 CTA 一头，D 个线程各处理一列。无上一版，未启用 warp 特化。
// X[T,W] 是有行跨度的投影视图，W = ((1+gate)*Hq+2*Hkv)*D，列连续，BF16/FP16。
// 输出 Q[T,Hq,D]、Gate[T,Hq 或 0,D]；原位追加 K/V[P,S,Hkv,D] 或 [P*S,Hkv,D]。
// 位置为 [T] 或 [3,T]，旋转表 [L,64] FP32。FP8 页池用独立标量 scale 还原。
// 5070 Ti 基线采用 D 个 FP32 共享槽（D=256 时 1 KiB）。资源与实测见 ../../EVOLUTION.md。
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp8.h>
#include <torch/library.h>
#include <cmath>

namespace prep_v0 {
using Tensor = at::Tensor;

// ================= 索引契约：位置和物理槽允许 int32 或 int64 =================
struct Index {
    const void* p;
    bool wide;
    __device__ int64_t operator()(int64_t i) const {
        return wide ? static_cast<const int64_t*>(p)[i] : static_cast<const int*>(p)[i];
    }
};

struct Params {
    const void *x, *wq, *wk;
    const float* table;
    Index pos, loc;
    void *q, *gate, *k_cache, *v_cache;
    int64_t tokens, row_stride, max_pos, capacity;
    int hq, hk;
    float eps, shift, k_scale, v_scale;
    bool has_gate, axes, round_norm, fp32_weight, fp8;
};

template<class Scalar, int D>
__global__ void append_kernel(Params p) {
    const int64_t t = blockIdx.x;
    const int h = blockIdx.y, d = threadIdx.x;
    const bool is_q = h < p.hq;
    const bool is_v = h >= p.hq + p.hk;
    const int kh = h - p.hq - (is_v ? p.hk : 0);

    // ================= 序言：从交错输入确定本 CTA 唯一的输出头 =================
    // (1) 先解出 [q0,gate0,q1,gate1,...,K 的所有头,V 的所有头] 的源列。
    //     t*row_stride 不假定等于 t*W，TP 分片及前后缀留白都无需先做 split 拷贝。
    const int q_width = p.has_gate ? 2 : 1;
    const int head = is_q ? h*q_width : p.hq*q_width + h-p.hq;
    const Scalar* src = static_cast<const Scalar*>(p.x) + t*p.row_stride + int64_t(head)*D;
    const int64_t oq = (t*p.hq+h)*D+d;
    const int64_t slot = is_q ? 0 : p.loc(t);
    // loc 是扁平物理 token 号，页号=slot/S，页内行=slot%S。跳过整个 K 或 V CTA，
    // 所有 lane 一致退出，后续屏障不会缺少线程。有效 slot 必须唯一，Q/Gate 仍要写。
    if (!is_q && (slot < 0 || slot >= p.capacity)) return;
    if (is_q && p.has_gate) static_cast<Scalar*>(p.gate)[oq] = src[D+d];

    float x = float(src[d]);
    if (!is_v) {
        // ================= 主循环：Gemma RMSNorm，一头一棵共享内存归约树 =================
        // (2) lane 只持有自己的 x_d。第 s 步线程 d 合并两组相距 s 列的平方和。
        //     D=128/256 且恰好 D 个线程，s 始终是 2 的幂，不需要补零或部分 warp。
        __shared__ float row[D];
        row[d] = x*x;
        __syncthreads();  // 初始 D 项对全块可见，首轮覆盖前每列都已经完成初始化。
        #pragma unroll
        for (int s = D/2; s > 0; s /= 2) {
            if (d < s) row[d] += row[d+s];
            __syncthreads();  // 本层的和全部就绪，下一层写入不会越过尚未完成的读取。
        }
        const float inv = rsqrtf(row[0]/D + p.eps);
        const void* w = is_q ? p.wq : p.wk;
        const float wd = p.fp32_weight ? static_cast<const float*>(w)[d]
                                       : float(static_cast<const Scalar*>(w)[d]);
        x = (x*inv)*(wd+p.shift);
        if (p.round_norm) x = float(Scalar(x));  // 与独立 GemmaRMSNorm 的输出舍入点对齐。
        __syncthreads();  // 各 warp 已读走 row[0]，现在才允许列 0 用归一化值覆盖它。

        // ================= 旋转：前 64 列使用 NeoX 两半配对，后缀不旋转 =================
        // (3) 共享槽从平方和改作旋转输入。列 d 与 d xor 32 共享一对 cos/sin。
        if (d < 64) row[d] = x;
        __syncthreads();  // 两个 warp 的输入都已写完，伙伴读取只读此快照，绝不读旋转结果。
        if (d < 64) {
            const int f = d & 31;
            // [11,11,10] 交错为 T,H,W,T,H,W,...,T,H，频率 f 的轴就是 f%3。
            const int axis = p.axes ? f%3 : 0;
            const int64_t pos = p.pos(axis*p.tokens+t);
            if (pos >= 0 && pos < p.max_pos) {
                const float* cs = p.table + pos*64 + f;
                // 使用两次独立的 FP32 乘法，避免 FMA 改变 BF16/FP8 舍入边界。
                const float mate = d < 32 ? -row[d+32] : row[d-32];
                x = __fadd_rn(__fmul_rn(x, cs[0]), __fmul_rn(mate, cs[32]));
            }
        }
    }

    // ================= 收尾：输出视图与页池共享本次 launch，无中间 QKV 写回 =================
    // (4) 先按激活精度舍入 K；V 直通。K/V 各除以自己的反量化比例再饱和到 ±448。
    const Scalar result(x);
    if (is_q) {
        static_cast<Scalar*>(p.q)[oq] = result;
    } else {
        void* pool = is_v ? p.v_cache : p.k_cache;
        const int64_t i = (slot*p.hk+kh)*D+d;
        if (p.fp8) {
            float scaled = float(result)/(is_v ? p.v_scale : p.k_scale);
            static_cast<uint8_t*>(pool)[i] = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
        } else {
            static_cast<Scalar*>(pool)[i] = result;
        }
    }
}

// ================= 主机：先校验元数据，CUDA 与 Meta 分支使用相同的输出契约 =================
template<bool Meta>
std::tuple<Tensor,Tensor> append(const Tensor& x, const Tensor& wq, const Tensor& wk,
    const Tensor& pos, const Tensor& table, const Tensor& loc, Tensor k, Tensor v,
    int64_t hq, bool has_gate, double eps, double weight_shift, bool round_norm,
    double k_scale, double v_scale) {
    TORCH_CHECK(x.dim()==2 && x.stride(1)==1 && x.stride(0)>=x.size(1), "expected row-strided [T,W]");
    TORCH_CHECK(x.scalar_type()==at::kBFloat16 || x.scalar_type()==at::kHalf, "X must be BF16 or FP16");
    TORCH_CHECK((k.dim()==3 || k.dim()==4) && k.sizes()==v.sizes()
                && k.scalar_type()==v.scalar_type(), "expected matching KV pools");
    const int64_t n = x.size(0), hk = k.size(-2), d = k.size(-1);
    TORCH_CHECK(n<=INT32_MAX && hq>0 && hk>0 && hq<=65535 && hk<=65535 && hq+2*hk<=65535
                && hq%hk==0 && (d==128 || d==256), "invalid heads or D");
    TORCH_CHECK(x.size(1)==((has_gate ? 2 : 1)*hq+2*hk)*d, "packed QKV width mismatch");
    TORCH_CHECK(wq.dim()==1 && wq.numel()==d && wk.sizes()==wq.sizes() &&
                wq.scalar_type()==wk.scalar_type() &&
                (wq.scalar_type()==at::kFloat || wq.scalar_type()==x.scalar_type()), "invalid RMS weights");
    TORCH_CHECK((pos.dim()==1 || (pos.dim()==2 && pos.size(0)==3)) && pos.size(-1)==n
                && loc.dim()==1 && loc.numel()==n, "expected positions [T] or [3,T] and slots [T]");
    TORCH_CHECK(table.dim()==2 && table.size(1)==64 && table.size(0)>0 && table.scalar_type()==at::kFloat,
                "expected FP32 [L,64] table");
    for (const auto& a : {wq,wk,pos,loc,table,k,v})
        TORCH_CHECK(a.device()==x.device() && a.is_contiguous(), "contiguous same-device auxiliary tensors required");
    for (const auto& i : {pos,loc})
        TORCH_CHECK(i.scalar_type()==at::kLong || i.scalar_type()==at::kInt, "indices must be int32 or int64");
    const bool fp8 = k.scalar_type()==at::kFloat8_e4m3fn;
    TORCH_CHECK(k.numel()>0 && (fp8 || k.scalar_type()==x.scalar_type()), "invalid KV storage");
    for (double s : {eps,k_scale,v_scale})
        TORCH_CHECK(float(s)>0 && std::isfinite(float(s)), "epsilon and scales must be finite and positive");
    TORCH_CHECK(std::isfinite(float(weight_shift)), "invalid weight_shift");
    auto q = at::empty({n,hq,d},x.options());
    auto gate = at::empty({n,has_gate ? hq : 0,d},x.options());
    if constexpr (!Meta) {
        const c10::cuda::CUDAGuard guard(x.device());
        at::assert_no_overlap(k,v);
        for (const auto& a : {x,wq,wk,pos,loc,table}) {
            at::assert_no_overlap(a,k);
            at::assert_no_overlap(a,v);
        }
        if (!n) return {q,gate};
        Params p{x.data_ptr(),wq.data_ptr(),wk.data_ptr(),table.data_ptr<float>(),
                 {pos.data_ptr(),pos.scalar_type()==at::kLong},{loc.data_ptr(),loc.scalar_type()==at::kLong},
                 q.data_ptr(),gate.data_ptr(),k.data_ptr(),v.data_ptr(),
                 n,x.stride(0),table.size(0),k.numel()/(hk*d),int(hq),int(hk),
                 float(eps),float(weight_shift),float(k_scale),float(v_scale),
                 has_gate,pos.dim()==2,round_norm,wq.scalar_type()==at::kFloat,fp8};
        const dim3 grid(n,hq+2*hk);
        const auto stream = c10::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "append_v0",
            AT_DISPATCH_CASE(at::ScalarType::Half, [&] {
                if (d==128) append_kernel<scalar_t,128><<<grid,128,0,stream>>>(p);
                else append_kernel<scalar_t,256><<<grid,256,0,stream>>>(p);
            })
            AT_DISPATCH_CASE(at::ScalarType::BFloat16, [&] {
                if (d==128) append_kernel<scalar_t,128><<<grid,128,0,stream>>>(p);
                else append_kernel<scalar_t,256><<<grid,256,0,stream>>>(p);
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q,gate};
}

TORCH_LIBRARY_FRAGMENT(transformer_kernel, m) {
    m.def("fused_qk_rmsnorm_mrope_paged_kv_quant_append(Tensor x, Tensor q_weight, Tensor k_weight, "
          "Tensor positions, Tensor cos_sin, Tensor out_cache_loc, Tensor(a!) k_cache, Tensor(b!) v_cache, "
          "int hq, bool has_gate=True, float eps=1e-6, float weight_shift=1., bool round_norm=True, "
          "float k_scale=1., float v_scale=1.) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(transformer_kernel, CUDA, m) {
    m.impl("fused_qk_rmsnorm_mrope_paged_kv_quant_append", &append<false>);
}
TORCH_LIBRARY_IMPL(transformer_kernel, Meta, m) {
    m.impl("fused_qk_rmsnorm_mrope_paged_kv_quant_append", &append<true>);
}
} // namespace prep_v0
