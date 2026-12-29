// Stage 2。每 CTA 一行的 64 列，4 个 warp 沿 split 轴分摊读取。
// 比 v0 按段串行缩短累加链，在最终转写之前才施加 V 的反量化比例。见 ../../EVOLUTION.md。
// sm_120 两个 D 的合并核均使用 48 个寄存器。E37 每次采样 1536 次共享读冲突，E38 按分量拆开。 详见 doc/M3.md。
#include "online.cuh"
namespace fd {
template<int D>
__global__ __launch_bounds__(128,4) void merge_splits(Params p,int tile) {
    int b=blockIdx.z, idx=blockIdx.y, tid=threadIdx.x, lane=tid%32, warp=tid/32;
    auto part=schedule<true>(p,b,tile);
    int d=blockIdx.x*64+2*lane;
    int64_t base=int64_t(idx)*p.b*p.splits+part.first;
    // ================= (1) 每个 warp 自行找同一行 L2 最大值，避免额外 CTA 屏障 =================
    float hi=-INFINITY;
    for (int s=lane;s<part.count;s+=32) hi=fmaxf(hi,p.lse[base+s]);
    CUTE_UNROLL
    for (int bit=16;bit;bit>>=1) hi=fmaxf(hi,__shfl_xor_sync(full,hi,bit));
    float sum=0.f,x=0.f,y=0.f;
    // (2) 归一化的 O_s 需乘 2^(z_s-max z)，空段为 -inf，不能对空行做 -inf - -inf。
    for (int s=warp;s<part.count;s+=4) {
        float z=p.lse[base+s];
        float w=z==-INFINITY?0.f:exp2f(z-hi);
        float2 a=*reinterpret_cast<float2 const*>(p.po+(base+s)*D+d);
        sum+=w;
        x+=w*a.x;
        y+=w*a.y;
    }
    // [分量,warp,lane]。归并者按分量读，不能让相邻 lane 跨两个 float。
    // E37 的 [warp,lane,分量] 在单分量读取时跨步为 2，三轮 × 两个分量 × 256 CTA。
    __shared__ float pairs[2][4][32];
    __shared__ float den[4];
    pairs[0][warp][lane]=x;
    pairs[1][warp][lane]=y;
    if (lane==0) den[warp]=sum;
    __syncthreads();                             // 发布四个局部分母、分子，禁止任何 warp 提前退出
    if (warp) return;
    // ================= (3) 只由第一个 warp 归并，连续两列共用归一化系数 =================
    CUTE_UNROLL
    for (int w=1;w<4;++w) {
        sum+=den[w];
        x+=pairs[0][w][lane];
        y+=pairs[1][w][lane];
    }
    float mul=sum>0?p.vs/sum:0.f;
    int64_t oi=(int64_t(b)*p.m*p.h+idx)*D+d;
    store_out(p,oi,x*mul);
    store_out(p,oi+1,y*mul);
}
cudaError_t merge(Params p,int tile,cudaStream_t s) {
    dim3 grid(p.d/64,p.m*p.h,p.b);
    if (p.d==128) merge_splits<128><<<grid,128,0,s>>>(p,tile);
    else merge_splits<256><<<grid,128,0,s>>>(p,tile);
    return cudaGetLastError();
}
} // namespace fd
