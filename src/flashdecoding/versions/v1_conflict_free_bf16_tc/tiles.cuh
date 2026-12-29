#pragma once
// K/V 的 warp 私有 16 行子块，行内 16 B 连续。CuTe 布局同时供 cp.async 和 ldmatrix。
// v0 的 D128 同型读冲突与循环内 Q 转换是改写依据。见 ../../EVOLUTION.md。
// E37 在 H 上测得 v0 BF16 主核 114329 次共享读冲突。主机按标量指令枚举，整核仍以 NCU 为准。 详见 doc/M3.md。
#include "api.cuh"
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm89.hpp>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace fd {
using namespace cute;
#define FD_INLINE __device__ __forceinline__
template<int D,bool Byte>
CUTE_HOST_DEVICE constexpr auto tile_layout() {
    // 以元素偏移为单位，D=2^L。bit[M,M+3) ^= bit[L,L+3)，M 以下构成完整的 16 B。
    // 同型 D128 即 Swizzle<3,3,4>，D256 的行号从 bit 8 开始，FP8 低 4 位不变。
    constexpr int M=Byte?4:3, L=D==128?7:8;
    return composition(Swizzle<3,M,L-M>{},Layout<Shape<_16,Int<D>>,Stride<Int<D>,_1>>{});
}
template<int D,bool Byte>
CUTE_HOST_DEVICE constexpr auto output_layout() {
    // 目标是每一条标量 store 本身就覆盖 32 个 bank，读取时固定头、连续列也不冲突。
    // g=lane/4，t=lane%4。Byte 的 t 占列号 bit 3,4，故低三位全部与 g 异或。
    constexpr int L=D==128?7:8;
    auto base=Layout<Shape<_8,Int<D>>,Stride<Int<D>,_1>>{};
    if constexpr (Byte) return composition(Swizzle<3,0,L>{},base);
    // 同型的 t 占 bit 1,2。把 g 的最低位放入 bit 0，其余两位放入 bit 3,4。
    else return composition(Swizzle<1,0,L>{},_0{},composition(Swizzle<2,3,L-2>{},base));
}
template<bool BF> using Math=std::conditional_t<BF,SM80_16x8x16_F32BF16BF16F32_TN,SM80_16x8x16_F32F16F16F32_TN>;

template<bool BF>
FD_INLINE uint32_t pair16(float a,float b) {
    if constexpr (BF) { __nv_bfloat162_raw x=__floats2bfloat162_rn(a,b); return unsigned(x.x)|(unsigned(x.y)<<16); }
    __half2_raw y=__floats2half2_rn(a,b); return unsigned(y.x)|(unsigned(y.y)<<16);
}
FD_INLINE uint32_t expand(uint16_t fp8x2) {
    uint32_t f16x2;
    #include "../../fp8_conversion.cuh"
    return f16x2;
}
template<int Rows>
struct Frag { float x[Rows][2]; };               // C ((2,Rows),1,1)，Rows=1 时丢弃第二对
template<int Rows>
struct Left { uint32_t x[Rows][2]; };            // A ((2,Rows,2),1,1)，每槽两个 16-bit 或四个 8-bit
template<class Op,int Rows>
FD_INLINE void mma(Frag<Rows>& c,Left<Rows> const& a,uint32_t lo,uint32_t hi) {
    // lane=4g+t，A 的行 g、g+8，B 的行 g。每条指令得列 2t 和 2t+1。
    float x=0.f,y=0.f;
    if constexpr (Rows==2) { x=c.x[1][0]; y=c.x[1][1]; }
    Op::fma(c.x[0][0],c.x[0][1],x,y,a.x[0][0],Rows==2?a.x[Rows-1][0]:0u,
            a.x[0][1],Rows==2?a.x[Rows-1][1]:0u,lo,hi,c.x[0][0],c.x[0][1],x,y);
    if constexpr (Rows==2) { c.x[1][0]=x; c.x[1][1]=y; }
}

// ================= (1) 每个 warp 独立搬 16 个 token。ps=1 逐行翻译，其余页只查一次 =================
template<int D,bool Byte>
struct Tile {
    using E=std::conditional_t<Byte,uint8_t,uint16_t>;
    E* data;
    static constexpr int Vec=16/sizeof(E), Size=16*D;
    FD_INLINE auto tensor() const { return make_tensor(make_smem_ptr(data),tile_layout<D,Byte>()); }
    FD_INLINE void fetch(Params const& p,int b,int head,int start,int len,bool v) const {
        int lane=threadIdx.x&31;
        constexpr int Columns=D/Vec;
        int c=(lane%Columns)*Vec;
        auto* src=static_cast<const E*>(v?p.v:p.k);
        auto* table=p.table+int64_t(b)*p.cols;
        auto s=tensor();
        int log=p.ps==64?6:(p.ps==16?4:0);
        // 16 的倍数起点不会跨 16/64 页。不可对尾部补齐的逻辑页解引用。
        int page0=p.ps!=1 && start<len ? table[start>>log] : 0;
        #pragma unroll 2
        // 每次最多提前计算两个 token 行的页号，限制 ps=1 时地址临时量的存活范围。
        for (int i=0;i<16;i+=32/Columns) {
            int r=i+lane/Columns, token=start+r;
            int page=p.ps==1 && token<len ? table[token] : page0;
            bool valid=token<len && unsigned(page)<unsigned(p.pages);
            int64_t physical=int64_t(page)*p.ps+(token&(p.ps-1));
            auto* ptr=src+(valid?(physical*p.hk+head)*D+c:0);
            SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>::copy(
                *reinterpret_cast<const uint128_t*>(ptr),*reinterpret_cast<uint128_t*>(&s(r,c)),valid);
        }
    }
    // ================= 整块路径。每个 warp 的 16 行都可见，尾块仍走逐行保护 =================
    FD_INLINE void full_tile(Params const& p,int b,int head,int start,bool v) const {
        int lane=threadIdx.x&31;
        constexpr int Columns=D/Vec;
        int c=lane%Columns*Vec;
        auto* src=static_cast<const E*>(v?p.v:p.k);
        auto* table=p.table+int64_t(b)*p.cols;
        auto sm=tensor();
        if (p.ps==1) {
            // 逻辑 16 行的表项同一条指令读完。上下半个 warp 读相同 16 项。
            int page=table[start+(lane&15)];
            #pragma unroll 4
            for (int i=0;i<16;i+=32/Columns) {
                int r=i+lane/Columns;
                int physical=__shfl_sync(0xffffffffu,page,r);
                bool valid=unsigned(physical)<unsigned(p.pages);
                auto* ptr=src+(valid?(int64_t(physical)*p.hk+head)*D+c:0);
                SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>::copy(
                    *reinterpret_cast<const uint128_t*>(ptr),*reinterpret_cast<uint128_t*>(&sm(r,c)),valid);
            }
        } else {
            // ps=16 或 64。整块只校验一个页号，行内步长 Hkv*D 无需重复查表和除法。
            int page=table[start>>(p.ps==16?4:6)];
            bool valid=unsigned(page)<unsigned(p.pages);
            int64_t row=int64_t(page)*p.ps+(start&(p.ps-1));
            int64_t offset=(row*p.hk+head)*D+c;
            CUTE_UNROLL
            for (int i=0;i<16;i+=32/Columns) {
                int r=i+lane/Columns;
                auto* ptr=src+(valid?offset+int64_t(r)*p.hk*D:0);
                SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>::copy(
                    *reinterpret_cast<const uint128_t*>(ptr),*reinterpret_cast<uint128_t*>(&sm(r,c)),valid);
            }
        }
    }
    template<bool Trans>
    FD_INLINE void matrix(int step,uint32_t (&b)[4]) const {
        // x4 装入两个连续 n8。地址提供者按行 0..15 分两组，返回寄存器按 g、t 分区。
        int lane=threadIdx.x&31;
        auto s=tensor();
        using Ld=std::conditional_t<Trans,SM75_U16x8_LDSM_T,SM75_U32x4_LDSM_N>;
        Ld::copy(*reinterpret_cast<const uint128_t*>(&s(lane&15,(2*step+lane/16)*Vec)),b[0],b[1],b[2],b[3]);
    }
};

// ================= (2) 同型直接 ldmatrix，E4M3 的精度路径每次展开两个相邻字节 =================
template<int D,bool Byte,bool BF,int Rows,bool Native,bool RegQ>
FD_INLINE void scores(Tile<D,Byte> k,uint16_t* raw,Frag<Rows> (&s)[2],Left<Rows> const* ready) {
    // 单 warp 的 Q 无需跨 warp 共享，完全展开后 i 直接选择寄存器。
    constexpr int Unroll=RegQ?D/16:2;
    auto load=[&](int i) {
        if constexpr (RegQ) return ready[i];
        Left<Rows> a;                            // A ((2,Rows,2),1,1) 或 ((4,Rows,2),1,1)
        int lane=threadIdx.x&31;
        constexpr int vec=Native?4:2;
        CUTE_UNROLL
        for (int r=0;r<Rows;++r) {
            CUTE_UNROLL
            for (int j=0;j<2;++j) {
                int col=vec*(8*i+4*j+lane%4);
                int off=tile_layout<D,Native>()(lane/4+8*r,col);
                a.x[r][j]=reinterpret_cast<uint32_t*>(raw)[off/vec];
            }
        }
        return a;
    };
    if constexpr (!Byte || Native) {
        using Op=std::conditional_t<Native,SM89_16x8x32_F32E4M3E4M3F32_TN,Math<BF>>;
        #pragma unroll Unroll
        for (int i=0;i<D/(Native?32:16);++i) {
            auto qa=load(i);
            uint32_t b[4];                       // B ((2,2),2,D/16) 或 ((4,2),2,D/32)
            k.template matrix<false>(i,b);
            mma<Op>(s[0],qa,b[0],b[2]);
            mma<Op>(s[1],qa,b[1],b[3]);
        }
    } else {
        // 把每 4 字节送给相邻两条 lane 的两个列对。每个 k16 的 B 持有列 2t 和 8+2t。
        auto sm=k.tensor();
        int g=(threadIdx.x&31)/4,t=threadIdx.x&3;
        #pragma unroll Unroll
        for (int i=0;i<D/16;++i) {
            auto qa=load(i);
            CUTE_UNROLL
            for (int h=0;h<2;++h) {
                int r=8*h+g, c=16*i+2*t;
                auto lo=*reinterpret_cast<uint16_t*>(&sm(r,c));
                auto hi=*reinterpret_cast<uint16_t*>(&sm(r,c+8));
                mma<Math<false>>(s[h],qa,expand(lo),expand(hi));
            }
        }
    }
}

// ================= (3) V 的物理布局与 K 相同，消费时交换 token 轴与列轴 =================
template<int D,bool Byte,bool BF,int Rows>
FD_INLINE void values(Tile<D,Byte> v,Left<Rows> const& p,Frag<Rows>* o) {
    if constexpr (!Byte) {
        CUTE_UNROLL
        for (int i=0;i<D/16;++i) {
            uint32_t b[4];                       // B ((2,2),D/8,1)，trans 后行号变成输出列
            v.template matrix<true>(i,b);
            mma<Math<BF>>(o[2*i],p,b[0],b[1]);
            mma<Math<BF>>(o[2*i+1],p,b[2],b[3]);
        }
    } else {
        auto sm=v.tensor();
        int g=(threadIdx.x&31)/4,t=threadIdx.x&3;
        CUTE_UNROLL
        for (int i=0;i<D/32;++i) {
            if constexpr (D==256) __syncwarp();  // 分隔相邻的 V 列块，限制编译器的加载前移
            uint32_t a[4];
            CUTE_UNROLL
            for (int h=0;h<4;++h)
                a[h]=*reinterpret_cast<uint32_t*>(&sm(2*t+(h&1)+(h/2)*8,32*i+4*g));
            // 4 个相邻列对应 4 次 n8，B 每个 16-bit 对是相邻 token 的同一列。
            CUTE_UNROLL
            for (int j=0;j<4;++j) {
                uint32_t lo=__byte_perm(a[0],a[1],0x4440+0x11*j);
                uint32_t hi=__byte_perm(a[2],a[3],0x4440+0x11*j);
                mma<Math<false>>(o[4*i+j],p,expand(lo),expand(hi));
            }
        }
    }
}
} // namespace fd
