#pragma once
// 同一个 warp 的 16 个 token 共用 K/V，组内头与草稿查询合并成 M 轴。
// v1 只做单 token，v2 仍按 8/16 行实例化。完整口径见 ../../EVOLUTION.md。
#include "tiles.cuh"
#include "../v2_sm120_fp8_tc_mtp_varlen/schedule.cuh"
namespace fd {
FD_INLINE float read_q(Params const& p,int64_t off) {
    if (p.half) return float(static_cast<__half const*>(p.q)[off]);
    return float(static_cast<__nv_bfloat16 const*>(p.q)[off]);
}
FD_INLINE void store_out(Params const& p,int64_t off,float x) {
    if (p.half) static_cast<__half*>(p.out)[off]=__half(x);
    else static_cast<__nv_bfloat16*>(p.out)[off]=__nv_bfloat16(x);
}
FD_INLINE float quad_max(float x) {
    x=fmaxf(x,__shfl_xor_sync(full,x,2));
    return fmaxf(x,__shfl_xor_sync(full,x,1));
}
FD_INLINE float quad_sum(float x) {
    x+=__shfl_xor_sync(full,x,2);
    return x+__shfl_xor_sync(full,x,1);
}
FD_INLINE uint32_t pack8(float a,float b,float c,float d) {
    auto pair=[](float x,float y) {
        return uint32_t(__nv_cvt_float2_to_fp8x2(make_float2(x,y),__NV_SATFINITE,__NV_E4M3));
    };
    return pair(a,b)|(pair(c,d)<<16);
}

// ================= (1) 从逻辑 M 轴恢复 [draft,head]，只在序言读取 Q =================
struct Query {
    int local,idx,limit;
    FD_INLINE Query()=default;
    FD_INLINE Query(Params const& p,int head,int r,int length) {
        local=r;
        int m=r/p.group;
        idx=m*p.h+head*p.group+r%p.group;
        limit=r<p.m*p.group ? length-p.m+m+1 : 0;
    }
};
template<int D,bool BF,bool Native,int Rows>
FD_INLINE void cache_q(Params const& p,int b,Query const (&row)[Rows],
                       Left<Rows>* q,float (&scale)[Rows]) {
    int t=threadIdx.x&3;
    CUTE_UNROLL
    for (int a=0;a<Rows;++a) {
        auto r=row[a];
        int64_t base=(int64_t(b)*p.m*p.h+r.idx)*D;
        scale[a]=p.scale*p.ks*1.4426950408889634f;
        if constexpr (Native) {
            // 每个 lane 持有本行 D/4 个值。四个 lane 内独立做 amax，严禁跨头共享 scale。
            float x[D/4],peak=0.f;
            CUTE_UNROLL
            for (int j=0;j<D/4;++j) {
                x[j]=r.limit>0?read_q(p,base+16*(j/4)+4*t+j%4):0.f;
                peak=fmaxf(peak,fabsf(x[j]));
            }
            float step=fmaxf(quad_max(peak),1.e-12f)/448.f;
            scale[a]*=step;
            CUTE_UNROLL
            for (int j=0;j<D/16;++j) {
                int u=4*j;
                q[j/2].x[a][j%2]=pack8(x[u]/step,x[u+1]/step,x[u+2]/step,x[u+3]/step);
            }
        } else {
            // 输入为 BF16 而 KV 是 E4M3 时，只在此处转一次 FP16。不再按历史长度重复转换。
            CUTE_UNROLL
            for (int j=0;j<D/8;++j) {
                int64_t u=base+8*j+2*t;
                q[j/2].x[a][j%2]=r.limit>0?pair16<BF>(read_q(p,u),read_q(p,u+1)):0u;
            }
        }
    }
}

// ================= (2) 每行沿历史维护 base-2 最大值和局部分母 =================
template<int D,int Rows,int Chunks>
FD_INLINE void softmax(Frag<Rows> (&s)[Chunks][2],Query const (&row)[Rows],int first,
                      float const (&scale)[Rows],float (&m)[Rows],float (&l)[Rows],Frag<Rows>* o) {
    int t=threadIdx.x&3;
    CUTE_UNROLL
    for (int a=0;a<Rows;++a) {
        float z=-INFINITY;
        // 一个 C 槽对应列 first + 16u + 8h + 2t + e。MTP 的每行可见上界不同。
        CUTE_UNROLL
        for (int u=0;u<Chunks;++u) {
            CUTE_UNROLL
            for (int j=0;j<4;++j) {
                int col=first+16*u+8*(j/2)+2*t+j%2;
                float& x=s[u][j/2].x[a][j%2];
                x=col<row[a].limit ? x*scale[a] : -INFINITY;
                z=fmaxf(z,x);
            }
        }
        float next=fmaxf(m[a],quad_max(z));
        float shift=next==-INFINITY?0.f:next;      // 全掩码段保持零分子、零分母
        float alpha=exp2f(m[a]-shift);
        float sum=0.f;
        CUTE_UNROLL
        for (int u=0;u<Chunks;++u) {
            CUTE_UNROLL
            for (int j=0;j<4;++j) {
                float& x=s[u][j/2].x[a][j%2];
                x=exp2f(x-shift);
                sum+=x;
            }
        }
        m[a]=next;
        l[a]=l[a]*alpha+sum;                     // 分母只在 warp 收尾时跨 lane 求和
        CUTE_UNROLL
        for (int j=0;j<D/8;++j) {
            o[j].x[a][0]*=alpha;
            o[j].x[a][1]*=alpha;
        }
    }
}

// ================= (3) 数据换手。MMA 按行分给四个 lane，归并时按连续列交给整个 warp =================
template<int D,int W,int Rows,bool Byte>
FD_INLINE void finish(Params const& p,int b,int head,int first,int task,float* scratch,float* z,
                      Frag<Rows> const* o,float (&m)[Rows],float (&l)[Rows],float factor) {
    int tid=threadIdx.x,warp=tid/32,lane=tid%32,g=lane/4,t=lane%4;
    auto layout=output_layout<D,Byte>();
    CUTE_UNROLL
    for (int a=0;a<Rows;++a) {
        __syncthreads();                         // 所有 K/V 读已完成，第二半头复用前也等第一半读完
        auto mine=make_tensor(make_smem_ptr(scratch+warp*8*D),layout);
        float den=quad_sum(l[a]);
        float inv=den>0?1.f/den:0.f;
        if (!t) z[warp*8+g]=den>0?m[a]+log2f(den):-INFINITY;
        if constexpr (Byte) {
            // 交错的 4 次 n8 恰好组成 4 个连续列，float4 事务中相邻两行错开四个 bank。
            CUTE_UNROLL
            for (int i=0;i<D/32;++i) {
                CUTE_UNROLL
                for (int e=0;e<2;++e) {
                    int d=i*32+4*(2*t+e);
                    auto get=[&](int j){ return o[4*i+j].x[a][e]*inv; };
                    *reinterpret_cast<float4*>(&mine(g,d))=make_float4(get(0),get(1),get(2),get(3));
                }
            }
        } else {
            CUTE_UNROLL
            for (int j=0;j<D/8;++j) {
                *reinterpret_cast<float2*>(&mine(g,8*j+2*t))=
                    make_float2(o[j].x[a][0]*inv,o[j].x[a][1]*inv);
            }
        }
        __syncthreads();                         // 发布各 warp 的 O 和 L2，不能提前读取未完成的行
        CUTE_UNROLL
        for (int r=warp;r<8;r+=W) {
            int local=first+8*a+r;
            if (local>=p.m*p.group) continue;
            int idx=(local/p.group)*p.h+head*p.group+local%p.group;
            int64_t s=(int64_t(idx)*p.b*p.splits+task);
            float hi=-INFINITY;
            CUTE_UNROLL
            for (int w=0;w<W;++w) hi=fmaxf(hi,z[w*8+r]);
            float weight[W],sum=0.f;
            CUTE_UNROLL
            for (int w=0;w<W;++w) {
                weight[w]=hi==-INFINITY?0.f:exp2f(z[w*8+r]-hi);
                sum+=weight[w];
            }
            // 跨 split 的中间量未乘 v_scale，最终输出时只乘一次。
            if (p.splits>1 && !lane) p.lse[s]=hi+log2f(sum);
            float norm=sum>0?factor/sum:0.f;
            CUTE_UNROLL
            for (int i=0;i<D/32;++i) {
                int d=i*32+lane;
                float acc=0.f;
                CUTE_UNROLL
                for (int w=0;w<W;++w) acc+=weight[w]*scratch[w*8*D+layout(r,d)];
                if (p.splits>1) p.po[s*D+d]=acc*norm;
                else store_out(p,(int64_t(b)*p.m*p.h+idx)*D+d,acc*norm*p.vs);
            }
        }
    }
}
} // namespace fd
