// v1 D64 BF16 前向，左上因果。输入与返回值见 api.cuh。
// 相比 v0，固定 64×64，分离 K/V 提交，Q 借 K[1]。32 KiB × 3，128 线程 × 3，
// 以双参数 launch_bounds 给 ptxas 留足寄存器。实测与否决记录见 ../../EVOLUTION.md。
#include "pipe.cuh"
namespace fa_v1 {
template<bool Causal>
__global__ __launch_bounds__(128,3) void flash_fwd(Inputs a) {
    // ================= 重块优先，v1 不拆行，v2 的对称调度见相邻版本 =================
    __shared__ __align__(128) BF sm[4*N*D];
    int qb=Causal ? gridDim.x-1-blockIdx.x : blockIdx.x;
    int end=Causal ? min(a.nk,(qb+1)*M) : a.nk;
    scan<Causal>(a,sm,qb,0,(end+N-1)/N,[&](auto const& acc) {
        store(a.o,blockIdx.y,a.nq,qb,acc);
    });
}
cudaError_t forward(Inputs a, bool causal, cudaStream_t stream) {
    dim3 grid((a.nq+M-1)/M,a.b);
    if (causal) flash_fwd<true><<<grid,Threads,0,stream>>>(a);
    else flash_fwd<false><<<grid,Threads,0,stream>>>(a);
    return cudaGetLastError();
}
} // namespace fa_v1
