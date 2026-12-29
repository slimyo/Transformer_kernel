// [M2 5070 Ti] 小网格首尾配对与分段归并，GQA 按 stride 直读。 B1 4K 因果 BF16 D64，v1 → v2。
// [M2 5070 Ti] 前向 77.456 → 53.680 μs，融合前反向 273.952 → 205.344 μs，耗时降幅 +25.04%。
// [M2 5070 Ti] dKV 寄存器 228 → 229，dQ long scoreboard 1.7% → 0.86%，本版 local 读写均 0。否决 D256 完全展开，插入 warp 同步仍 spill。 D256 16/2 4K 前向 1991.728 μs。 详见 ../../EVOLUTION.md。
// v2 原生 GQA 前向。BF16/FP16 Q[B,Nq,Hq,D]，K/V[B,Nk,Hkv,D] 或前缀和打包的 [T,H,D]。
// D=64/128/256，O 与 Q 同型，FP32 L2=log2(sum(exp(score)))。矩形默认右下对齐。
// 相比 v1，Q 驻留共享内存，每个 k16 单独读。D256 静态 O 分片占 128 个 FP32，
// 不再常驻额外 64 个 Q 寄存器。资源、吞吐和反例见 ../../EVOLUTION.md。
#include "wide.cuh"
#include "layout.cuh"
#include "../v1_kv_pipe_reg_diet/pipe.cuh"
namespace fa_v2 {
// ================= 全局页内坐标。每个 16 B 单元只在有效行上构造全局地址 =================
template<int D, class T, class Tile>
DEV void stage_wide(T const* src, int64_t stride, int rows, Tile s) {
    auto thr=Move<T,D>{}.get_slice(threadIdx.x);
    auto dst=thr.partition_D(s);
    auto coord=thr.partition_S(make_identity_tensor(shape(s)));
    CUTE_UNROLL
    for (int m=0; m<size<1>(coord); ++m) {
        auto rc=coord(0,m,0);
        bool valid=get<0>(rc)<rows;
        auto ptr=src+(valid ? get<0>(rc)*stride+get<1>(rc) : 0);
        auto v=make_tensor(make_gmem_ptr(ptr),Layout<_8>{});
        copy(Async<T>{}.with(valid),v,dst(_,m,0));
    }
}

// ================= QKᵀ，先定 C 分区，再由 A/B 分区反推两种 ldmatrix =================
template<class T, class Q, class K, class Acc>
DEV void qk(Q q,K k,Acc& acc) {
    auto mma=MMA<T>{}.get_slice(threadIdx.x);
    // 这里形状中的 D 指当前视图宽度。D256 子块传入 32 或 64 列，尾轴只有 2 或 4 步。
    auto rq=mma.partition_fragment_A(q);         // ((2,2,2),1,D/16)
    auto rk=mma.partition_fragment_B(k);         // ((2,2),4,D/16)
    auto qa=make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N,T>{},MMA<T>{});
    auto kb=make_tiled_copy_B(Copy_Atom<SM75_U32x2_LDSM_N,T>{},MMA<T>{});
    auto ta=qa.get_slice(threadIdx.x);
    auto tb=kb.get_slice(threadIdx.x);
    auto sq=ta.partition_S(q);
    auto sk=tb.partition_S(k);
    auto da=ta.retile_D(rq);                    // 每个 k16 向 A 提交 8 个标量，(8,1,D/16)
    auto db=tb.retile_D(rk);                    // 每个 n8,k16 向 B 提交 4 个，(4,4,D/16)
    CUTE_UNROLL
    for (int i=0; i<size<2>(rq); ++i) {
        copy(qa,sq(_,_,i),da(_,_,i));
        copy(kb,sk(_,_,i),db(_,_,i));
        gemm(MMA<T>{},rq(_,_,i),rk(_,_,i),acc);
    }
}

// ================= PV。把 S 的 C 槽位改读成 A，V 只改逻辑视图，物理 swizzle 保留 =================
template<class T, class V, class P, class Acc>
DEV void pv(V v,P const& prob,Acc& acc) {
    auto mma=MMA<T>{}.get_slice(threadIdx.x);
    auto vt=fa::transpose_view(v);
    auto rv=mma.partition_fragment_B(vt);        // ((2,2),D/8,2)，每个 k16 只消费一条 n8
    auto load=make_tiled_copy_B(Copy_Atom<SM75_U16x4_LDSM_T,T>{},MMA<T>{});
    auto thr=load.get_slice(threadIdx.x);
    auto src=thr.partition_S(vt);
    auto dst=thr.retile_D(rv);                   // (4,D/8,2)，ldmatrix.x2.trans
    // C 的槽 e+2h+4n 不动。把 n 拆成 kh+2kb，让 kh 进入 A 的第一个嵌套 mode。
    auto l=logical_divide(prob.layout(),make_tile(_,_,_2{}));
    auto a=make_layout(make_layout(get<0,0>(l),get<0,1>(l),get<2,0>(l)),get<1>(l),get<2,1>(l));
    auto rp=make_tensor<T>(shape(a));            // ((2,2,2),1,2)，n8=kh+2*kb
    copy(make_tensor(prob.data(),a),rp);
    CUTE_UNROLL
    for (int n=0; n<size<1>(rv); ++n) {
        CUTE_UNROLL
        for (int k=0; k<2; ++k) {
            copy(load,src(_,n,k),dst(_,n,k));
            auto col=acc(_,0,n);
            gemm(MMA<T>{},rp(_,0,k),rv(_,n,k),col);
        }
    }
}

// ================= 序言。64×32，Q 一槽，K/V 各两槽，D256 共 96 KiB =================
template<class T,int D,bool Causal>
__global__ __launch_bounds__(128,(D==256?1:2)) void flash_gqa(Wide a) {
    int b=blockIdx.z, h=blockIdx.y, q0=blockIdx.x*64;
    int qb=a.cuq ? a.cuq[b] : 0, kb=a.cuk ? a.cuk[b] : 0;
    int qe=a.cuq ? a.cuq[b+1] : a.nq, ke=a.cuk ? a.cuk[b+1] : a.nk;
    // 前缀和由调用方提供，保护端点、差值和空序列。提前退出条件对整个 CTA 一致。
    if (qb<0 || kb<0 || qe<qb || ke<kb || qe>a.total_q || ke>a.total_k) return;
    int nq=qe-qb, nk=ke-kb;
    if (q0>=nq) return;
    int hk=h/(a.hq/a.hk);                       // 连续 Hq/Hkv 个头共享一份 KV，不展开缓存
    auto ptr=[&](View x, int head, int row) {
        return static_cast<T const*>(x.ptr)+b*x.batch+head*x.head+row*x.row;
    };
    int shift=a.right ? nk-nq : 0;
    int limit=Causal ? min(nk,max(0,q0+64+shift)) : nk;
    int tiles=(limit+31)/32;
    extern __shared__ __align__(128) unsigned char raw[];
    auto* sm=reinterpret_cast<T*>(raw);
    auto sq=make_tensor(make_smem_ptr(sm),layout<64,D>());
    auto slot=[&](int j,int v) {
        auto base=sm+(64+((j&1)+2*v)*32)*D;
        return make_tensor(make_smem_ptr(base),layout<32,D>());
    };
    auto fetch=[&](int j,int v) {
        if (j<tiles) {
            View x=v ? a.v : a.k;
            stage_wide<D>(ptr(x,hk,kb+32*j),x.row,nk-32*j,slot(j,v));
        }
        cp_async_fence();
    };
    stage_wide<D>(ptr(a.q,h,qb+q0),a.q.row,nq-q0,sq);
    cp_async_fence();
    fetch(0,0);
    fetch(0,1);
    auto out=partition_fragment_C(MMA<T>{},fa::Block<64,D>{}); // ((2,2),1,D/8)
    clear(out);
    float m[2]={-INFINITY,-INFINITY}, sum[2]={};
    auto rows=fa::rows_view(out);
    auto coord=MMA<T>{}.get_slice(threadIdx.x).partition_C(make_identity_tensor(fa::Block<64,32>{}));
    constexpr float norm=1.4426950408889634f*(D==256 ? .0625f : (D==128 ? .08838834764831845f : .125f));
    // ================= 主循环。V 在 QK 时飞行，下一份 K 在归约与 PV 时飞行 =================
    for (int j=0; j<tiles; ++j) {
        cp_async_wait<1>();                     // (1) 首轮同时等 Q 和 K，其后只等 K
        __syncthreads();                        // 保证当前 K 可见且下一 K 槽的旧读者已经离开
        auto score=partition_fragment_C(MMA<T>{},fa::Block<64,32>{}); // ((2,2),1,4)
        clear(score);
        if constexpr (D==256) {
            // 以列子块界定 A/B 生存期。sm_80/89 上 64 列仍 spill，改用两次 k16。
            // sQ 仍只有一份，切片保留原来的行步长和异或。
#if __CUDA_ARCH__ < 900
            constexpr int Width=32;
#else
            constexpr int Width=64;
#endif
            #pragma unroll 1
            for (int slab=0; slab<D/Width; ++slab) {
                auto qs=local_tile(sq,fa::Block<64,Width>{},make_coord(_0{},slab));
                auto ks=local_tile(slot(j,0),fa::Block<32,Width>{},make_coord(_0{},slab));
                qk<T>(qs,ks,score);
            }
        } else qk<T>(sq,slot(j,0),score);
        fetch(j+1,0);
        // (2) 对角线按样本局部坐标推导。被完全遮住的行保持 O=0、L2=-inf。
        if ((j+1)*32>nk || (Causal && (j+1)*32-1>q0+shift)) {
            CUTE_UNROLL
            for (int x=0; x<size(score); ++x) {
                int key=j*32+get<1>(coord(x));
                // threadIdx.x 是 unsigned。先把局部行号变成有符号量，避免空行的负上界回绕。
                int last_key=q0+int(get<0>(coord(x)))+shift;
                if (key>=nk || (Causal && key>last_key)) score(x)=-INFINITY;
            }
        }
        fa_v1::update<false>(fa::rows_view(score),rows,m,sum,norm);
        cp_async_wait<1>();                     // (3) 等 V，保留下一份 K
        __syncthreads();                        // V 发布到全体 warp，上一轮的 V 槽可以被复用
        pv<T>(slot(j,1),score,out);
        fetch(j+1,1);
    }
    // ================= 收尾。全空 tile 也要等 Q 的异步写完成，避免 CTA 提前退场 =================
    cp_async_wait<0>();                         // 后面无跨线程读取，也不再复用任何共享地址
    CUTE_UNROLL
    for (int r=0; r<2; ++r) {
        float den=fa_v1::quad_sum(sum[r]);
        int i=q0+get<0>(coord(make_coord(0,r),0,0));
        if (i>=nq) continue;
        int64_t token=a.cuq ? qb+i : int64_t(b)*nq+i;
        int64_t row=token*a.hq+h;
        float inv=den>0 ? 1.f/den : 0.f;
        if (!(threadIdx.x&3)) a.l2[row]=m[r]+log2f(den);
        CUTE_UNROLL
        for (int c=0; c<D/4; ++c) {
            int d=(threadIdx.x&3)*2+8*(c/2)+(c&1);
            static_cast<T*>(a.out)[row*D+d]=T(rows(r,c)*inv);
        }
    }
}
template<class T,int D,bool Causal>
cudaError_t launch(Wide a,cudaStream_t s) {
    constexpr int bytes=(64+4*32)*D*2;
    if constexpr (bytes>48*1024) {
        if (auto rc=cudaFuncSetAttribute(flash_gqa<T,D,Causal>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)) return rc;
    }
    flash_gqa<T,D,Causal><<<dim3((a.nq+63)/64,a.hq,a.batch),128,bytes,s>>>(a);
    return cudaGetLastError();
}
template<class T, bool Causal>
cudaError_t dispatch(Wide a, cudaStream_t s) {
    if (a.dim==256) return launch<T,256,Causal>(a,s);
    if (a.dim==128) return launch<T,128,Causal>(a,s);
    return launch<T,64,Causal>(a,s);
}
cudaError_t prefill(Wide a,cudaStream_t s) {
    if (a.half) return a.causal ? dispatch<half_t,true>(a,s) : dispatch<half_t,false>(a,s);
    return a.causal ? dispatch<bfloat16_t,true>(a,s) : dispatch<bfloat16_t,false>(a,s);
}
} // namespace fa_v2
