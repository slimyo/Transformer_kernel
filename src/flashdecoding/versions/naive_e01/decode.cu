// 原始 E01 思路的教学重实现，按旧提交 238d405 核对了任务划分。不是当前 v0 的别名。
// Q[B,Hq,D]，分页 K/V[P,S,Hkv,D]。同型 BF16/FP16，D128 或 D256，S16 或 S64。
// 目标是看清数据所有权。同步拷贝、重复读、串行 softmax 等瓶颈有意保留，见 doc/NAIVE.md。
// sm_120 编译实测，D128 / D256 主核每线程 63 / 78 个寄存器，串行合并 38 / 39，均未溢出。 详见 doc/M3.md。
#include "layout.cuh"
#include "../v1_conflict_free_bf16_tc/api.cuh"

namespace learn_fd {
// ================= Stage 1。一个 CTA 独占 (请求 b，查询头 h，历史段 s) =================
template<class T,int D>
__global__ __launch_bounds__(128,2) void per_head(fd::Params p) {
    using G=Geometry<D>;
    int s=blockIdx.x,h=blockIdx.y,b=blockIdx.z;
    int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    int n=max(0,min(p.lens[b],p.cols*p.ps));
    int tiles=(n+15)/16,count=(tiles+p.splits-1)/p.splits;
    int begin=s*count,end=min(tiles,begin+count);
    int64_t row=int64_t(b)*p.h+h, z=row*p.splits+s;
    if (begin>=end) {
        if (!tid) p.lse[z]=-INFINITY;          // 空段只写标记，Stage 2 不应读未初始化的分子
        return;
    }
    // (1) 连续的 Q 行上建一维视图，再用 composition 把 lane、局部槽映到实际列。
    auto q=make_tensor(make_gmem_ptr(static_cast<T const*>(p.q)+row*D),Layout<Int<D>>{});
    auto q_by_lane=composition(q,typename G::dot{});       // shape=(32,D/32)，四个 warp 各自读完整的 Q
    auto rq=make_tensor<float>(Int<D/32>{});    // 本线程最多 8 个 FP32
    auto acc=make_tensor<float>(Int<D/128>{}); // 本线程 1 或 2 个 FP32 输出
    clear(acc);
    CUTE_UNROLL
    for (int i=0;i<size(rq);++i) rq(i)=float(q_by_lane(lane,i))*p.scale;

    __shared__ __align__(16) T data[2*16*D];
    __shared__ float prob[16],peak,den,alpha;
    auto sk=make_tensor(make_smem_ptr(data),typename G::shared{});
    auto sv=make_tensor(make_smem_ptr(data+16*D),typename G::shared{});
    auto copy_plan=G::template movement<T>();
    auto thr=copy_plan.get_slice(tid);
    auto tk=thr.partition_D(sk);                // ((8,1),16/Rows,1)，首 mode 是单次向量
    auto tv=thr.partition_D(sv);
    if (!tid) { peak=-INFINITY; den=0.f; }
    __syncthreads();                            // 发布行状态，所有 warp 从同一段起点开始

    // ================= 每次处理 16 个连续 token。页大小必须是 16 的倍数 =================
    for (int tile=begin;tile<end;++tile) {
        int start=tile*16, valid=min(16,n-start);
        int page=p.table[int64_t(b)*p.cols+start/p.ps];
        if (unsigned(page)>=unsigned(p.pages)) {
            if (!tid) p.lse[z]=-INFINITY;
            return;                             // CTA 内条件一致，未留下等待屏障的线程
        }
        // (2) 固定 KV 头后，同一头的下一行相距 Hkv*D 个元素。共享内存中两行只隔 D。
        // 物理页分配完整，尾块可整块搬入。读者只遍历 valid 行，防止 0*NaN。
        int64_t base=((int64_t(page)*p.ps+start%p.ps)*p.hk+h/p.group)*D;
        auto global=make_layout(typename G::tile{},make_stride(int64_t(p.hk)*D,_1{}));
        auto gk=make_tensor(make_gmem_ptr(static_cast<T const*>(p.k)+base),global);
        auto gv=make_tensor(make_gmem_ptr(static_cast<T const*>(p.v)+base),global);
        copy(copy_plan,thr.partition_S(gk),tk);
        copy(copy_plan,thr.partition_S(gv),tv);
        __syncthreads();                        // K/V 全部可见，拒绝一个 warp 提前读别人的搬运结果

        // (3) warp w 负责 4w..4w+3 行。所有 lane 对同一行分担 D 列。
        CUTE_UNROLL
        for (int j=0;j<4;++j) {
            int r=4*warp+j;
            if (r<valid) {
                auto key=composition(sk(r,_),typename G::dot{});
                float val=0.f;
                CUTE_UNROLL
                for (int i=0;i<size(rq);++i) val+=rq(i)*float(key(lane,i));
                CUTE_UNROLL
                for (int bit=16;bit;bit>>=1) val+=__shfl_xor_sync(0xffffffff,val,bit);
                if (lane==0) prob[r]=val;
            }
        }
        __syncthreads();                        // 四个 warp 已发布打分，允许 tid 0 覆盖成概率
        // (4) 只让一个线程做在线更新。自然指数与自然对数成对使用。
        if (!tid) {
            float next=peak;
            for (int r=0;r<valid;++r) next=fmaxf(next,prob[r]);
            alpha=expf(peak-next);
            float sum=0.f;
            for (int r=0;r<valid;++r) { prob[r]=expf(prob[r]-next); sum+=prob[r]; }
            peak=next;
            den=den*alpha+sum;
        }
        __syncthreads();                        // 概率和旧分子乘子属于同一轮，禁止混读
        // (5) PV 的输出所有权已换成 (tid,v)，同一 lane 此时访问的列与点积不同。
        CUTE_UNROLL
        for (int i=0;i<size(acc);++i) {
            acc(i)*=alpha;
            for (int r=0;r<valid;++r) acc(i)+=prob[r]*float(sv(r,typename G::store{}(tid,i)));
        }
        __syncthreads();                        // V 与 prob 已读完，下一轮才能覆盖这两个单槽
    }
    CUTE_UNROLL
    for (int i=0;i<size(acc);++i) p.po[z*D+typename G::store{}(tid,i)]=acc(i)/den;
    if (!tid) p.lse[z]=peak+logf(den);
}

// ================= Stage 2。每个线程重复扫描 LSE，独占自己的输出列 =================
template<class T,int D>
__global__ __launch_bounds__(128,2) void serial_merge(fd::Params p) {
    auto col=typename Geometry<D>::store{};
    int64_t row=int64_t(blockIdx.y)*p.h+blockIdx.x;
    auto z=make_tensor(make_gmem_ptr(p.lse+row*p.splits),make_layout(p.splits));
    auto o=make_tensor(make_gmem_ptr(p.po+row*p.splits*D),
                       make_layout(make_shape(p.splits,Int<D>{}),make_stride(Int<D>{},_1{})));
    float m=-INFINITY,sum=0.f;
    auto acc=make_tensor<float>(Int<D/128>{});
    clear(acc);
    // (1) 先找最大对数分母，再对局部均值加权。不能按段数直接除。
    for (int s=0;s<p.splits;++s) m=fmaxf(m,z(s));
    for (int s=0;s<p.splits;++s) if (z(s)>-INFINITY) {
        float w=expf(z(s)-m);
        sum+=w;
        CUTE_UNROLL
        for (int i=0;i<size(acc);++i) acc(i)+=w*o(s,col(threadIdx.x,i));
    }
    // (2) 每列仅一个写者。段间依赖由同流两个 kernel 的执行次序保证。
    CUTE_UNROLL
    for (int i=0;i<size(acc);++i)
        static_cast<T*>(p.out)[row*D+col(threadIdx.x,i)]=T(sum?acc(i)/sum:0.f);
}
}
namespace fd {
cudaError_t naive(Params p,cudaStream_t s) {
    auto run=[&]<class T,int D>() {
        learn_fd::per_head<T,D><<<dim3(p.splits,p.h,p.b),128,0,s>>>(p);
        if (auto rc=cudaGetLastError()) return rc;
        learn_fd::serial_merge<T,D><<<dim3(p.h,p.b),128,0,s>>>(p);
        return cudaGetLastError();
    };
    if (p.half) return p.d==128?run.template operator()<cute::half_t,128>():run.template operator()<cute::half_t,256>();
    return p.d==128?run.template operator()<cute::bfloat16_t,128>():run.template operator()<cute::bfloat16_t,256>();
}
}
