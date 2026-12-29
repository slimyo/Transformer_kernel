// 教学对照。把融合前处理拆为 1 次拆头、2 次 RMSNorm、2 次旋转、可选 2 次量化与 1 次写页。
// 所有中间结果都写全局内存，便于逐核看读写成本。实测见 doc/M3.md，推导见 doc/NAIVE.md。
// sm_120 编译实测，22 个模板入口每线程 14–22 个寄存器。低寄存器数无法消除中间张量读写。 详见 doc/M3.md。
#include "../v1_warp_reg_zero_smem_paged_fp8/params.cuh"
#include <cute/tensor.hpp>
#include <cuda_fp8.h>
namespace learn_prep {
using namespace cute;
using prep_v1::Params;
using prep_v1::Steps;

// ================= (1) 拆投影。逻辑 [token,head,col] 的三条 stride 互相独立 =================
template<class T,int D>
__global__ __launch_bounds__(D,1) void unpack(Params p,Steps s) {
    int t=blockIdx.x,h=blockIdx.y,c=threadIdx.x;
    auto src=[&](prep_v1::Row r,int heads,int gap) {
        // make_shape 混合运行期 T/H 与编译期 D。Q 和 Gate 的相邻 head 可能相隔 2D。
        auto l=make_layout(make_shape(p.n,heads,Int<D>{}),make_stride(r.stride,gap,_1{}));
        return make_tensor(make_gmem_ptr(static_cast<T const*>(r.p)),l);
    };
    if (h<p.hq) {
        auto q=src(p.x,p.hq,D*(1+int(p.gate_in)));
        int64_t i=(int64_t(t)*p.hq+h)*D+c;
        static_cast<T*>(s.q)[i]=q(t,h,c);
        if (p.gate_in) {
            // Gate 与 Q 有相同布局，仅首地址平移 D。这里不计算 sigmoid。
            auto gate=make_tensor(q.data()+D,q.layout());
            static_cast<T*>(p.gate)[i]=gate(t,h,c);
        }
    } else {
        bool v=h>=p.hq+p.hk;
        int r=h-p.hq-(v?p.hk:0);
        auto kv=src(v?p.v:p.k,p.hk,D);
        static_cast<T*>(v?s.v:s.k)[(int64_t(t)*p.hk+r)*D+c]=kv(t,r,c);
    }
}

// ================= (2) 一块一头，一列一线程。用共享数组展示每级归约的屏障 =================
template<class T,int D>
__global__ __launch_bounds__(D,1) void norm(Params p,T const* input,float* dst,bool key) {
    int c=threadIdx.x;
    auto shape=make_shape(gridDim.x,Int<D>{});
    auto l=make_layout(shape,make_stride(Int<D>{},_1{}));
    auto x=make_tensor(make_gmem_ptr(input),l);
    auto y=make_tensor(make_gmem_ptr(dst),l);
    float u=float(x(blockIdx.x,c));
    __shared__ float tmp[D];
    // E40 的逐列二分树在 1024 行测试中有一个 K 值落在 BF16 舍入边界的另一侧。
    // 仍然让每列线程发布平方，但用 (lane,slot) 视图按寄存器版本的次序取得 32 个部分和。
    tmp[c]=u*u;
    __syncthreads();                            // 发布 D 个平方值
    float part=0.f;
    if (c<32) {
        auto sq=make_tensor(make_smem_ptr(tmp),Layout<Shape<_32,Int<D/32>>,Stride<Int<D/32>,_1>>{});
        CUTE_UNROLL
        for (int j=0;j<D/32;++j) part+=sq(c,j);
    }
    __syncthreads();                            // 读者离开后，前 32 个槽改作归约区
    if (c<32) tmp[c]=part;
    __syncthreads();                            // 第一层输入全部就绪
    CUTE_UNROLL
    for (int span=16;span;span/=2) {
        if (c<span) tmp[c]+=tmp[c+span];
        __syncthreads();                        // 本轮部分和全部落定，阻止下一轮提前覆盖
    }
    auto* weight=key?p.wk:p.wq;
    float w=p.fp32_weight?static_cast<const float*>(weight)[c]:float(static_cast<const T*>(weight)[c]);
    float result=u*rsqrtf(tmp[0]/D+p.eps)*(w+p.shift);
    // 保留 FP32 中间缓冲，round_norm 只决定是否模拟独立低精度 RMSNorm 的舍入点。
    y(blockIdx.x,c)=p.round_norm?float(T(result)):result;
}

// ================= (3) NeoX 的两半都读不可变快照，避免原地写破坏伙伴列 =================
template<class T,int D>
__global__ __launch_bounds__(D,1) void mrope(Params p,float const* normalized,T* dst) {
    int t=blockIdx.x,h=blockIdx.y,c=threadIdx.x;
    auto l=make_layout(make_shape(p.n,gridDim.y,Int<D>{}),
                       make_stride(int64_t(gridDim.y)*D,Int<D>{},_1{}));
    auto src=make_tensor(make_gmem_ptr(normalized),l);
    auto x=src(t,h,_);                         // 固定两个 mode，剩余 shape=(D)，stride=(1)
    auto y=make_tensor(make_gmem_ptr(dst),l);
    float v=x(c);
    if (c<64) {
        // logical_divide 把列轴改读成 (32,D/32)。第 0、1 组配对，其余组原样输出。
        auto halves=logical_divide(x,Int<32>{});
        int f=c&31;
        int axis=p.multi?int((p.axes>>(2*f))&3):0;
        int64_t pos=p.pos(axis*p.n+t);
        if (pos>=0 && pos<p.max_pos) {
            auto lookup=[&](int j) {
                int64_t i=pos*64+j;
                if (p.table_kind==0) return static_cast<const float*>(p.table)[i];
                if (p.table_kind==1) return float(static_cast<const bfloat16_t*>(p.table)[i]);
                return float(static_cast<const half_t*>(p.table)[i]);
            };
            float mate=c<32?-halves(f,1):halves(f,0);
            v=__fadd_rn(__fmul_rn(v,lookup(f)),__fmul_rn(mate,lookup(32+f)));
        }
    }
    y(t,h,c)=T(v);
}

// ================= (4) K 和 V 各一次 E4M3 量化，各自使用独立比例 =================
template<class T,int D>
__global__ __launch_bounds__(D,1) void quantize(T const* src,uint8_t* dst,float scale) {
    int64_t i=int64_t(blockIdx.x)*D+threadIdx.x;
    dst[i]=__nv_cvt_float_to_fp8(float(src[i])/scale,__NV_SATFINITE,__NV_E4M3);
}

// ================= (5) 写入独立物理槽。无效槽不写，未被选中的字节必须保持不变 =================
template<class T,int D>
__global__ __launch_bounds__(D,1) void scatter(Params p,T const* k,T const* v) {
    int t=blockIdx.x,h=blockIdx.y,c=threadIdx.x;
    int64_t slot=p.loc(t);
    if (slot<0 || slot>=p.capacity) return;
    // 把 [P,S,H,D] 前两维合并为 P*S，只改变坐标表示，没有真的移动页池。
    auto pool=make_layout(make_shape(p.capacity,p.hk,Int<D>{}),
                          make_stride(int64_t(p.hk)*D,Int<D>{},_1{}));
    int64_t src=(int64_t(t)*p.hk+h)*D+c;
    static_cast<T*>(p.kp)[pool(slot,h,c)]=k[src];
    static_cast<T*>(p.vp)[pool(slot,h,c)]=v[src];
}
}
namespace prep_v1 {
void naive(Params p,Steps s,bool half,int d,cudaStream_t stream) {
    using namespace learn_prep;
    // 同一 CUDA 流中先写后读，无需主机 synchronize。每个步骤都可独立出现在 profiler 中。
    auto run=[&]<class T,int D>() {
        auto* q=static_cast<T*>(s.q);
        auto* k=static_cast<T*>(s.k);
        auto* v=static_cast<T*>(s.v);
        auto* rotated=static_cast<T*>(s.rotated);
        dim3 qgrid(p.n,p.hq),kgrid(p.n,p.hk);
        unpack<T,D><<<dim3(p.n,p.hq+2*p.hk),D,0,stream>>>(p,s);
        norm<T,D><<<p.n*p.hq,D,0,stream>>>(p,q,s.nq,false);
        norm<T,D><<<p.n*p.hk,D,0,stream>>>(p,k,s.nk,true);
        mrope<T,D><<<qgrid,D,0,stream>>>(p,s.nq,static_cast<T*>(p.q));
        mrope<T,D><<<kgrid,D,0,stream>>>(p,s.nk,rotated);
        if (p.fp8) {
            quantize<T,D><<<p.n*p.hk,D,0,stream>>>(rotated,s.k8,p.ks);
            quantize<T,D><<<p.n*p.hk,D,0,stream>>>(v,s.v8,p.vs);
            scatter<uint8_t,D><<<kgrid,D,0,stream>>>(p,s.k8,s.v8);
        } else scatter<T,D><<<kgrid,D,0,stream>>>(p,rotated,v);
    };
    if (half) {
        if (d==128) run.template operator()<half_t,128>();
        else run.template operator()<half_t,256>();
    } else {
        if (d==128) run.template operator()<bfloat16_t,128>();
        else run.template operator()<bfloat16_t,256>();
    }
}
}
