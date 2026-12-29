// Warp 寄存器版 QK RMSNorm、NeoX M-RoPE、Gate 和 paged KV 追加。
// 每个 warp 的 32 个 lane 共享一个 head，D128 / D256 各占 4 / 8 个元素。
// 不使用跨 warp 同步。另保留独立的 C++ 追加路径，供 SGLang 两条基线公平共用。
#include "params.cuh"
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <type_traits>

namespace prep_v1 {
constexpr unsigned All=0xffffffffu;

// ================= (1) 每次向量访问以实际地址决定宽度，不能只看 D =================
template<class T,int N>
struct alignas(N*sizeof(T)) Pack { T x[N]; };

template<class T,int N>
__device__ __forceinline__ Pack<T,N> read(const T* ptr) {
    // 对齐时是 128/64 bit，错位的 storage_offset 或 stride 用标量，绝不向下取整指针。
    if ((uintptr_t(ptr) & (N*sizeof(T)-1))==0)
        return *reinterpret_cast<const Pack<T,N>*>(ptr);
    Pack<T,N> v;
    #pragma unroll
    for (int i=0;i<N;++i) v.x[i]=ptr[i];
    return v;
}

template<class T,int N>
__device__ __forceinline__ void put(void* ptr, int64_t offset, Pack<T,N> v, bool fp8, float scale) {
    if (!fp8) {
        *reinterpret_cast<Pack<T,N>*>(static_cast<T*>(ptr)+offset)=v;
    } else {
        // 先按激活精度舍入，再除 KV 各自的反量化因子。每对相邻列进入同一 16-bit 槽。
        Pack<uint16_t,N/2> bytes;
        #pragma unroll
        for (int i=0;i<N/2;++i) {
            float2 z=make_float2(float(v.x[2*i])/scale,float(v.x[2*i+1])/scale);
            bytes.x[i]=__nv_cvt_float2_to_fp8x2(z,__NV_SATFINITE,__NV_E4M3);
        }
        *reinterpret_cast<Pack<uint16_t,N/2>*>(static_cast<uint8_t*>(ptr)+offset)=bytes;
    }
}

__device__ __forceinline__ float trig(Params const& p,int64_t i) {
    if (p.table_kind==0) return static_cast<const float*>(p.table)[i];
    if (p.table_kind==1) return float(static_cast<const __nv_bfloat16*>(p.table)[i]);
    return float(static_cast<const __half*>(p.table)[i]);
}

// ================= (2) 每个 lane 读一个频率，再将其广播到两个半行的消费者 =================
template<int N>
__device__ __forceinline__ void rotate(Params const& p,int64_t token,int lane,float (&x)[N]) {
    // 2-bit 轴号按频率从低位向高位排，单轴输入固定取第 0 行。
    int axis=p.multi ? (p.axes>>(2*lane))&3 : 0;
    int64_t pos=p.pos(axis*p.n+token);
    bool legal=pos>=0 && pos<p.max_pos;
    float c=legal ? trig(p,pos*64+lane) : 1.f;
    float s=legal ? trig(p,pos*64+lane+32) : 0.f;
    // lane*8 在列 32 翻转 bit 2，lane*4 则翻转 bit 3。每个标量仅一次 xor。
    // 频率可能由任意 lane 提供，不能在 shuffle 前按 d<64 分支。
    #pragma unroll
    for (int j=0;j<N;++j) {
        int d=lane*N+j;
        float other=__shfl_xor_sync(All,x[j],32/N);
        float cos=__shfl_sync(All,c,d&31),sin=__shfl_sync(All,s,d&31);
        if (d<64) x[j]=__fadd_rn(__fmul_rn(x[j],cos),__fmul_rn(d<32?-other:other,sin));
    }
}

template<class T,int D,bool AppendOnly>
__global__ __launch_bounds__(128,4) void warp_append(Params p) {
    constexpr int N=D/32;
    // ================= 序言。相邻 warp 负责相邻头，最后不足一块也只按整 warp 退出 =================
    int lane=threadIdx.x&31;
    int heads=(AppendOnly?0:p.hq)+2*p.hk;
    int64_t id=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)>>5;
    int64_t t=id/heads;
    int h=id%heads;
    if (t>=p.n) return;
    int kh=h-(AppendOnly?0:p.hq);
    bool q=kh<0,v=kh>=p.hk;
    if (v) kh-=p.hk;
    int64_t slot=q ? 0 : p.loc(t);
    if (!q && (slot<0 || slot>=p.capacity)) return;
    Row row=q?p.x:(v?p.v:p.k);
    int head=q?h*(1+int(p.gate_in)):kh;
    auto* ptr=static_cast<const T*>(row.p)+t*row.stride+int64_t(head)*D+lane*N;
    auto values=read<T,N>(ptr);
    int64_t oi=(t*p.hq+h)*D+lane*N;
    if (!AppendOnly && q && p.gate_in)
        put(p.gate,oi,read<T,N>(ptr+D),false,1.f);

    if (!AppendOnly && !v) {
        // ================= 主循环。32 × N 个平方项缩成一个头的 FP32 平方和 =================
        float x[N],sum=0.f;
        const void* w=q?p.wq:p.wk;
        #pragma unroll
        for (int j=0;j<N;++j) {
            x[j]=float(values.x[j]);
            sum+=x[j]*x[j];
        }
        #pragma unroll
        for (int bit=16;bit;bit>>=1) sum+=__shfl_xor_sync(All,sum,bit);
        float inv=rsqrtf(sum/D+p.eps);
        auto wt=p.fp32_weight ? Pack<T,N>{} : read<T,N>(static_cast<const T*>(w)+lane*N);
        #pragma unroll
        for (int j=0;j<N;++j) {
            float weight=p.fp32_weight?static_cast<const float*>(w)[lane*N+j]:float(wt.x[j]);
            x[j]=(x[j]*inv)*(weight+p.shift);
            if (p.round_norm) x[j]=float(T(x[j]));
        }
        rotate(p,t,lane,x);
        #pragma unroll
        for (int j=0;j<N;++j) values.x[j]=T(x[j]);
    }
    // ================= (3) 收尾。每个写者独占一个列向量，无跨头读写依赖 =================
    if (q) put(p.q,oi,values,false,1.f);
    else put(v?p.vp:p.kp,(slot*p.hk+kh)*D+lane*N,values,p.fp8,v?p.vs:p.ks);
}

template<bool Only>
void dispatch(Params p,bool half,int d,cudaStream_t stream) {
    if (!p.n) return;
    int warps=p.n<=4 ? 1 : 4;
    int blocks=(p.n*((Only?0:p.hq)+2*p.hk)+warps-1)/warps;
    auto run=[&]<class T,int D>() { warp_append<T,D,Only><<<blocks,warps*32,0,stream>>>(p); };
    if (half) {
        if (d==128) run.template operator()<__half,128>();
        else run.template operator()<__half,256>();
    } else {
        if (d==128) run.template operator()<__nv_bfloat16,128>();
        else run.template operator()<__nv_bfloat16,256>();
    }
}
void launch(Params p,bool half,int d,cudaStream_t s) { dispatch<false>(p,half,d,s); }
void write_cache(Params p,bool half,int d,cudaStream_t s) { dispatch<true>(p,half,d,s); }
} // namespace prep_v1
