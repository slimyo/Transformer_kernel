#pragma once
// [M2 5070 Ti] 小网格首尾配对与分段归并，GQA 按 stride 直读。 B1 4K 因果 BF16 D64，v1 → v2。
// [M2 5070 Ti] 前向 77.456 → 53.680 μs，融合前反向 273.952 → 205.344 μs，耗时降幅 +25.04%。
// [M2 5070 Ti] dKV 寄存器 228 → 229，dQ long scoreboard 1.7% → 0.86%，本版 local 读写均 0。否决 D256 完全展开，插入 warp 同步仍 spill。 D256 16/2 4K 前向 1991.728 μs。 详见 ../../EVOLUTION.md。
// v2 小网格 64×64 因果调度。首尾两块共扫描 n+1 个 tile，用 P 个 CTA 分摊。
// 不改变 v1 的 MMA 所有权，改变一次 CTA 扫描的区间。收益与额外写回见 ../../EVOLUTION.md。
#include "../v1_kv_pipe_reg_diet/api.cuh"
namespace fa_v2 {
using fa_v1::Inputs;
using fa_v1::Grad;
using fa_v1::BF;
constexpr int FwdParts=6, BwdParts=4;
struct Slice {
    int block, index, first, last;
};

// ================= 所有权代数。把三角域重排为 (重块,轻块) × 分段 =================
// w 是工作量，从 1 到 n。Q 方向 w=qb+1，K 方向 w=n-kb。每对先各给 1 个 CTA，
// 剩余按比例分摊。约束 n>=P，故 1<=parts(w)<=w，中心块只发 P/2 个 CTA。
template<int P>
__host__ __device__ constexpr int parts(int n, int w) {
    return 2*w<=n+1 ? 1+(P-1)*w/(n+1) : P-1-(P-1)*(n+1-w)/(n+1);
}
template<int P, bool KV>
__host__ __device__ constexpr Slice map(int n, int task) {
    int w=n-task/P, t=task%P, heavy=parts<P>(n,w);
    if (t>=heavy) {
        t-=heavy;
        w=n+1-w;
    }
    int count=parts<P>(n,w), block=KV ? n-w : w-1;
    int begin=KV ? block : 0;
    return {block,t,begin+t*w/count,begin+(t+1)*w/count};
}

inline bool paired(Inputs a, bool causal, int sms) {
    return causal && a.nq==a.nk && a.nq%64==0 && a.nq/64>=FwdParts
           && int64_t(a.nq/64)*a.b<=2*sms;
}
cudaError_t forward(Inputs, float* workspace, cudaStream_t);
cudaError_t backward(Inputs, Grad, float* workspace, cudaStream_t);
} // namespace fa_v2
