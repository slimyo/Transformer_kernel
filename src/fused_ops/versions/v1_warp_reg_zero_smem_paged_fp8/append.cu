// Warp 寄存器版 QK RMSNorm、NeoX M-RoPE、Gate 和 paged KV 追加。
// 每个 warp 的 32 个 lane 共享一个 head，D128 / D256 各占 4 / 8 个元素。
// 不使用跨 warp 同步。另保留独立的 C++ 追加路径，供 SGLang 两条基线公平共用。
// sm_120 Qwen4 对齐路径实测，BF16 / FP8 池各用 32 / 36 个寄存器，静态和动态共享内存均为 0 B。 详见 doc/M3.md。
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

// ================= (4) Qwen4 对齐特化。单头的 256 列压入 32×8 个 BF16 =================
// E33 小批图中通用核未达标。只固定可由 host 证明的属性，保留独立输入跨度与轴掩码。
template<int HK,bool Byte>
__global__ __launch_bounds__(128,4) void qwen_append(Params p) {
    using T=__nv_bfloat16;
    using Vec=Pack<T,8>;
    constexpr int H=8*HK;
    const int id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const int t=id/(H+2*HK), column=id%(H+2*HK), lane=threadIdx.x&31;
    // E49。K 还要查物理槽、旋转并量化。先给 K 分配低编号的 warp，再分 V 和 Q。
    // 这里只改变任务枚举顺序。不能假设不同 CTA 的实际执行顺序。
    const int h=column<2*HK ? H+column : column-2*HK;
    if (t>=p.n) return;
    bool q=h<H, v=h>=H+HK;
    int kv=h&(HK-1);
    // 位置和槽位都是独立的间接读取。先取位置，允许查旋转表与 K/V 槽的校验重叠。
    const int axis=(p.axes>>(2*lane))&3;
    const int64_t pos=v ? -1 : p.pos(axis*p.n+t);
    int64_t slot=q?0:p.loc(t);
    Row row=q?p.x:(v?p.v:p.k);
    // 向量内第 j 列归 lane*8+j。头距 Q 为 2D、K/V 为 D。读取 slot 与读向量无依赖。
    int64_t off=int64_t(t)*row.stride+(q?h*512:kv*256)+lane*8;
    auto* ptr=reinterpret_cast<const Vec*>(static_cast<const T*>(row.p)+off);
    auto x=*ptr;
    const bool valid=slot>=0 && slot<p.capacity;
    int64_t cache=valid?(slot*HK+kv)*256+lane*8:0;
    if (v) {
        if (valid) put(p.vp,cache,x,Byte,p.vs);
        return;
    }
    int64_t out=(int64_t(t)*H+h)*256+lane*8;
    auto wt=reinterpret_cast<const Vec*>(q?p.wq:p.wk)[lane];
    // (1) 一条 lane 只查自己负责的一对频率，两个 BF16 共享一个 32-bit shuffle。
    auto* table=static_cast<const uint16_t*>(p.table);
    uint32_t cs=0x3f80u;                       // 越界取单位旋转 (1,0)
    if (pos>=0 && pos<p.max_pos)
        cs=unsigned(table[pos*64+lane])|(unsigned(table[pos*64+lane+32])<<16);
    if (q) put(p.gate,out,ptr[32],false,1.f);
    else if (!valid) return;                  // 整个 K warp 无写者，尚未执行 shuffle
    // (2) 保持原逐列平方和顺序，先舍入到 BF16。用四个槽表示八列，缩短中间值寿命。
    float sum=0.f;
    #pragma unroll
    for (int j=0;j<8;++j) sum+=float(x.x[j])*float(x.x[j]);
    #pragma unroll
    for (int bit=16;bit;bit>>=1) sum+=__shfl_xor_sync(All,sum,bit);
    float inv=rsqrtf(sum/256+p.eps);
    #pragma unroll
    for (int j=0;j<8;++j) x.x[j]=T((float(x.x[j])*inv)*(float(wt.x[j])+p.shift));
    // (3) lane 0..7 的 NeoX 伙伴都在这八条内部。所有 32 条仍要为查表广播提供数据。
    #pragma unroll
    for (int j=0;j<8;j+=2) {
        unsigned pair=__bfloat16_as_ushort(x.x[j])|(unsigned(__bfloat16_as_ushort(x.x[j+1]))<<16);
        unsigned mate=__shfl_xor_sync(All,pair,4);
        #pragma unroll
        for (int e=0;e<2;++e) {
            unsigned trig=__shfl_sync(All,cs,8*(lane&3)+j+e);
            if (lane<8) {
                float other=float(__ushort_as_bfloat16(uint16_t(mate>>(16*e))));
                float c=float(__ushort_as_bfloat16(uint16_t(trig)));
                float s=float(__ushort_as_bfloat16(uint16_t(trig>>16)));
                x.x[j+e]=T(__fadd_rn(__fmul_rn(float(x.x[j+e]),c),__fmul_rn(lane<4?-other:other,s)));
            }
        }
    }
    if (q) put(p.q,out,x,false,1.f);
    else put(p.kp,cache,x,Byte,p.ks);
}

template<bool Only>
void dispatch(Params p,bool half,int d,cudaStream_t stream) {
    if (!p.n) return;
    int warps=p.n<=4 ? 1 : 4;
    int blocks=(int64_t(p.n)*((Only?0:p.hq)+2*p.hk)+warps-1)/warps;
    auto run=[&]<class T,int D>() { warp_append<T,D,Only><<<blocks,warps*32,0,stream>>>(p); };
    if (half) {
        if (d==128) run.template operator()<__half,128>();
        else run.template operator()<__half,256>();
    } else {
        if (d==128) run.template operator()<__nv_bfloat16,128>();
        else run.template operator()<__nv_bfloat16,256>();
    }
}
void launch(Params p,bool half,int d,cudaStream_t s) {
    auto aligned=[](Row row) { return uintptr_t(row.p)%16==0 && row.stride%8==0; };
    if (!half && d==256 && (p.hk==1 || p.hk==2) && p.hq==8*p.hk &&
        p.gate_in && p.multi && p.round_norm && p.table_kind==1 && !p.fp32_weight &&
        aligned(p.x) && aligned(p.k) && aligned(p.v) && uintptr_t(p.wq)%16==0 && uintptr_t(p.wk)%16==0) {
        int w=p.n<=16?1:4;
        int blocks=(int64_t(p.n)*(p.hq+2*p.hk)+w-1)/w;
        auto submit=[&]<int HK>() {
            if (p.fp8) qwen_append<HK,true><<<blocks,w*32,0,s>>>(p);
            else qwen_append<HK,false><<<blocks,w*32,0,s>>>(p);
        };
        if (p.hk==1) submit.template operator()<1>();
        else submit.template operator()<2>();
    } else dispatch<false>(p,half,d,s);
}
void write_cache(Params p,bool half,int d,cudaStream_t s) { dispatch<true>(p,half,d,s); }
} // namespace prep_v1
