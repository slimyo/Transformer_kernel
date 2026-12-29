#pragma once
// FP8 PV 对照。QK 和 PV 分别使用 E4M3 k32，与只量化 QK 的路线独立验证。
// SM80 由启动端回到 FP16，禁止执行 SM89 指令。高幅值反例与取舍见 ../../EVOLUTION.md。
// RTX 5070 Ti 上两种 k32 路线各有 8/8 例精度超限，默认回退到 FP16 MMA。 详见 doc/M3.md。
#include "../v1_conflict_free_bf16_tc/tiles.cuh"
namespace fd {
// ================= (1) 两个 16 列的 S 片段打包成一个 k32 的 A =================
template<int Rows>
FD_INLINE Left<Rows> prob8(Frag<Rows> const (&s)[2][2]) {
    Left<Rows> p;
    int t=threadIdx.x&3;
    CUTE_UNROLL
    for (int a=0;a<Rows;++a) {
        CUTE_UNROLL
        for (int j=0;j<2;++j) {
            // 输入 lane t 各有两对概率 (2t,8+2t)，输出要从相邻 lane 收集连续四列。
            auto q=[&](int h,int e){ return s[j][h].x[a][e]*448.f; };
            uint32_t src=pack8(q(0,0),q(0,1),q(1,0),q(1,1));
            uint32_t lo=__shfl_sync(0xffffffff,src,2*(t&1),4);
            uint32_t hi=__shfl_sync(0xffffffff,src,2*(t&1)+1,4);
            p.x[a][j]=__byte_perm(lo,hi,t<2?0x5410:0x7632);
        }
    }
    return p;
}
// ================= (2) 每列按 token 的低两位打包。t 指定四行，g 指定连续四列 =================
template<int D,int Rows>
FD_INLINE void values8(Tile<D,true> v,Left<Rows> const& prob,Frag<Rows>* o) {
    int g=(threadIdx.x&31)/4,t=threadIdx.x&3;
    auto sm=v.tensor();
    CUTE_UNROLL
    for (int i=0;i<D/32;++i) {
        uint32_t pair[2][4];
        CUTE_UNROLL
        for (int h=0;h<2;++h) {
            uint32_t r[4];
            CUTE_UNROLL
            for (int e=0;e<4;++e)
                r[e]=*reinterpret_cast<uint32_t*>(&sm(4*t+e,32*i+4*g)+h*16*D);
            CUTE_UNROLL
            for (int j=0;j<4;++j) {
                auto lo=__byte_perm(r[0],r[1],0x0040+j*0x11);
                auto hi=__byte_perm(r[2],r[3],0x0040+j*0x11);
                pair[h][j]=__byte_perm(lo,hi,0x5410);
            }
        }
        CUTE_UNROLL
        for (int j=0;j<4;++j)
            mma<SM89_16x8x32_F32E4M3E4M3F32_TN>(o[4*i+j],prob,pair[0][j],pair[1][j]);
    }
}
} // namespace fd
