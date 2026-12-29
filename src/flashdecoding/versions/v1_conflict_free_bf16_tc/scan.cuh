#pragma once
// Tensor Core 分页解码。每 warp 在独立的共享窗口中沿时间轴做在线 softmax。
// 版本差异集中在 launch、分段映射和低精度选项。对照见 ../../EVOLUTION.md。
// sm_120 单 warp D128 主核，v1 的 BF16 / FP8 池各用 160 / 180 个寄存器，v2 整块特化为 182 / 200，均为 0 B spill。 详见 doc/M3.md。
#include "online.cuh"
#include "../v2_sm120_fp8_tc_mtp_varlen/native.cuh"
namespace fd {
template<int D,bool Byte,bool BF,int Rows,int Warps,int Policy,bool Whole>
__global__ __launch_bounds__(Warps*32,1) void stage1(Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // 主机在 sm_80 上直接派发 Policy=0。废弃的低精度实例不引用 Ada MMA。
    if constexpr (Policy!=0) return;
#endif
    constexpr bool Native=Policy!=0, P8=Policy==2, Solo=Warps==1;
    static_assert(!Solo || (Rows==1 && D==128 && !Native));
    constexpr int C=P8?2:1, Step=16*C, Block=Step*Warps;
    using T=Tile<D,Byte>;
    using E=typename T::E;
    static_assert(!Native || Byte);
    static_assert(!BF || !Byte);
    int task=blockIdx.x, head=blockIdx.y, first=blockIdx.z*16;
    auto part=schedule<false>(p,task,Block);
    int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    if (task>=part.first+part.count) return;
    int b=part.b,len=max(0,min(p.lens[b],p.cols*p.ps));
    int tiles=(len+Block-1)/Block, id=task-part.first;
    int begin=int(int64_t(tiles)*id/part.count)*Block+warp*Step;
    int end=min(len,int(int64_t(tiles)*(id+1)/part.count)*Block);

    // ================= 序言。warp w 持有 16 或 32 行连续 token，同组头号合并到 M =================
    extern __shared__ __align__(128) uint8_t storage[];
    constexpr int Elements=Warps*Step*D;
    constexpr int Bytes=Elements*2*sizeof(E);
    static_assert(Bytes>=Warps*8*D*4);
    auto* mem=reinterpret_cast<E*>(storage);
    auto k=[&](int j){ return T{mem+(warp*C+j)*16*D}; };
    auto v=[&](int j){ return T{mem+Elements+(warp*C+j)*16*D}; };
    auto request=[&](int pos,bool is_v) {
        CUTE_UNROLL
        for (int j=0;j<C;++j)
            if (pos<end) {
                T dst=is_v?v(j):k(j);
                int start=pos+16*j;
                if constexpr (Whole) {
                    if (start+16<=len) dst.full_tile(p,b,head,start,is_v);
                    else dst.fetch(p,b,head,start,len,is_v);
                } else dst.fetch(p,b,head,start,len,is_v);
            }
        cp_async_fence();                      // 空尾组照常提交，wait<1> 的相对位置固定
    };
    request(begin,false);
    request(begin,true);
    Query row[Rows]={Query(p,head,first+lane/4,len)};
    if constexpr (Rows==2) row[1]=Query(p,head,first+8+lane/4,len);
    float scale[Rows],m[Rows],l[Rows]={};
    auto* sq=reinterpret_cast<uint16_t*>(storage+Bytes);
    auto* scales=reinterpret_cast<float*>(sq+(Solo?0:Rows*8*D));
    Left<Rows> ready[Solo?D/16:1];
    if constexpr (Solo) {
        // 每个 lane 按 MMA.A 的 K 轴直接预取 D/4 个 Q 元素，D128 只占 16 个 32-bit 槽。
        int64_t base=(int64_t(b)*p.m*p.h+row[0].idx)*D;
        CUTE_UNROLL
        for (int i=0;i<D/16;++i) {
            CUTE_UNROLL
            for (int j=0;j<2;++j) {
                int d=16*i+8*j+2*(lane%4);
                float x=0.f,y=0.f;
                if (row[0].limit>0) { x=read_q(p,base+d); y=read_q(p,base+d+1); }
                ready[i].x[0][j]=pair16<BF>(x,y);
            }
        }
        scale[0]=p.scale*p.ks*1.4426950408889634f;
    } else {
        cache_q<D,BF,Native,Rows>(p,b,head,first,len,sq,scales);
        CUTE_UNROLL
        for (int a=0;a<Rows;++a) scale[a]=scales[lane/4+8*a];
    }
    CUTE_UNROLL
    for (int a=0;a<Rows;++a) m[a]=-INFINITY;
    Frag<Rows> o[D/8]={};                     // C ((2,Rows),1,D/8)，D256 双行占 128 FP32
    #pragma unroll 1
    for (int pos=begin;pos<end;pos+=Block) {
        // ================= (1) 先等 K，再通过 warp 屏障交接其他 lane 搬来的向量 =================
        cp_async_wait<1>();
        __syncwarp();                          // 当前 K 就绪，V 可在途
        Frag<Rows> s[C][2]={};
        CUTE_UNROLL
        for (int j=0;j<C;++j) scores<D,Byte,BF,Rows,Native,Solo>(k(j),sq,s[j],ready);
        __syncwarp();                          // 末次 K 读已完成，下一轮可覆盖该槽
        request(pos+Block,false);
        softmax<D>(s,row,pos,scale,m,l,o);
        // ================= (2) 等 V 而不等下一份 K。S 片段原位成为 P =================
        cp_async_wait<1>();
        __syncwarp();                          // 同 warp 的 V 发布，下一份 K 可在途
        if constexpr (P8) values8(v(0),prob8(s),o);
        else {
            Left<Rows> prob;
            CUTE_UNROLL
            for (int a=0;a<Rows;++a) {
                CUTE_UNROLL
                for (int h=0;h<2;++h) prob.x[a][h]=pair16<BF>(s[0][h].x[a][0],s[0][h].x[a][1]);
            }
            values<D,Byte,BF>(v(0),prob,o);
        }
        __syncwarp();                          // V 的最后一个读者离开，才能投递下一组
        request(pos+Block,true);
    }
    // ================= (3) 共享内存换用途，前面 warp 之间没有依赖，这里首次需要全 CTA =================
    cp_async_wait<0>();
    if constexpr (Solo) {
        // 一个 warp 拥有完整的段，无需 sWarpO。四条 lane 的分母合并后直接写 O。
        // 单段乘 v_scale，跨段只写无比例的局部均值和 log2 分母，分段索引与 merge 一致。
        float den=quad_sum(l[0]);
        if (row[0].local>=p.m*p.group) return;
        int idx=row[0].idx;
        int64_t slot=int64_t(idx)*p.b*p.splits+task;
        float mul=den>0?(p.splits>1?1.f:p.vs)/den:0.f;
        if (p.splits>1 && lane%4==0) p.lse[slot]=den>0?m[0]+log2f(den):-INFINITY;
        CUTE_UNROLL
        for (int j=0;j<D/8;++j) {
            if constexpr (!Byte) {
                int d=8*j+2*(lane%4);
                float x=o[j].x[0][0]*mul,y=o[j].x[0][1]*mul;
                if (p.splits>1) *reinterpret_cast<float2*>(p.po+slot*D+d)=make_float2(x,y);
                else {
                    int64_t base=(int64_t(b)*p.m*p.h+idx)*D+d;
                    store_out(p,base,x); store_out(p,base+1,y);
                }
            } else if (j%4==0) {
                CUTE_UNROLL
                for (int e=0;e<2;++e) {
                    int d=8*j+8*(lane%4)+4*e;
                    auto get=[&](int v){ return o[j+v].x[0][e]*mul; };
                    if (p.splits>1)
                        *reinterpret_cast<float4*>(p.po+slot*D+d)=make_float4(get(0),get(1),get(2),get(3));
                    else {
                        CUTE_UNROLL
                        for (int v=0;v<4;++v) store_out(p,(int64_t(b)*p.m*p.h+idx)*D+d+v,get(v));
                    }
                }
            }
        }
    } else finish<D,Warps,Rows,Byte>(p,b,head,first,task,reinterpret_cast<float*>(storage),
                              reinterpret_cast<float*>(storage+Bytes),o,m,l,P8?1.f/448.f:1.f);
}

template<int D,bool Byte,bool BF,int Rows,int W,int Policy=0,bool Whole=false>
cudaError_t start(Params p,cudaStream_t stream) {
    constexpr int tile=W*(Policy==2?32:16);
    constexpr int bytes=tile*D*(Byte?2:4)+(W==1?0:Rows*8*(D*2+4));
    if constexpr (bytes>49152) {
        auto rc=cudaFuncSetAttribute(stage1<D,Byte,BF,Rows,W,Policy,Whole>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (rc!=cudaSuccess) return rc;
    }
    dim3 grid(p.b*p.splits,p.hk,(p.group*p.m+15)/16);
    stage1<D,Byte,BF,Rows,W,Policy,Whole><<<grid,32*W,bytes,stream>>>(p);
    auto rc=cudaGetLastError();
    return rc!=cudaSuccess || p.splits==1 ? rc : merge(p,tile,stream);
}
} // namespace fd
