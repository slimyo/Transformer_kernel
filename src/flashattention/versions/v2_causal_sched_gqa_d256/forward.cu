// v2 D64 BF16 方阵小网格。v1 的 Q 常驻与 K/V 流水不变，按首尾工作量分配扫描区间。
// 暂存 [P-1,B,N,64] FP32 局部分子/分母的比值与 [P-1,B,N] base-2 LSE。
// 目标是缩短最长 CTA 路径，代价为一次归并。实测与取舍见 ../../EVOLUTION.md。
#include "schedule.cuh"
#include "../v1_kv_pipe_reg_diet/pipe.cuh"
namespace fa_v2 {
using namespace fa;
__global__ __launch_bounds__(128,3) void flash_fwd_paired(Inputs a, float* workspace) {
    // ================= (1) 每个区间独写一份 O 和 L2，遍历顺序无需原子计数器 =================
    __shared__ __align__(128) BF sm[4*N*D];
    auto s=map<FwdParts,false>(a.nq/M,blockIdx.x);
    size_t stride=size_t(a.b)*a.nq;
    a.l2=workspace+stride*((FwdParts-1)*D+s.index);
    auto* out=workspace+stride*D*s.index;
    fa_v1::scan<true>(a,sm,s.block,s.first,s.last,[&](auto const& acc) {
        auto dst=Mma<M>{}.get_slice(threadIdx.x).partition_C(global_tile(out,blockIdx.y,a.nq,s.block));
        copy(acc,dst);                           // C ((2,2),1,8) 按原坐标写 FP32，不提早舍入
    });
}

// ================= (2) 每 warp 一行。两个相邻列共用每段的权重，lane 0 写最终 L2 =================
__global__ __launch_bounds__(128,4) void merge_rows(Inputs a, float const* work) {
    int i=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x&31;
    size_t row=size_t(blockIdx.y)*a.nq+i, stride=size_t(a.b)*a.nq;
    auto* z=work+stride*(FwdParts-1)*D+row;
    int count=parts<FwdParts>(a.nq/M,1+i/M);
    float peak=-INFINITY;
    CUTE_UNROLL
    for (int p=0; p<FwdParts-1; ++p) if (p<count) peak=fmaxf(peak,z[p*stride]);
    float sum=0, x=0, y=0;
    CUTE_UNROLL
    for (int p=0; p<FwdParts-1; ++p) if (p<count) {
        // (3) 权重 2^(L2_p-max L2) 同时恢复每段分子与分母。每行至少有 key 0。
        float w=exp2f(z[p*stride]-peak);
        auto v=reinterpret_cast<float2 const*>(work+(p*stride+row)*D)[lane];
        x+=w*v.x;
        y+=w*v.y;
        sum+=w;
    }
    a.o[row*D+lane*2]=BF(x/sum);
    a.o[row*D+lane*2+1]=BF(y/sum);
    if (!lane) a.l2[row]=peak+log2f(sum);
}
cudaError_t forward(Inputs a, float* work, cudaStream_t s) {
    flash_fwd_paired<<<dim3((a.nq/M)*FwdParts/2,a.b),128,0,s>>>(a,work);
    if (auto rc=cudaGetLastError()) return rc;
    merge_rows<<<dim3(a.nq/4,a.b),128,0,s>>>(a,work);
    return cudaGetLastError();
}
} // namespace fa_v2
