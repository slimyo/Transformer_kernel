#include "tiles.cuh"

namespace fa {
// 对照 DSL 的 FLASH_ATTN_naive。BQ/BK 决定 fragment 形状，须在编译时选定。
// 其余调度选项在整个 CTA 内一致。字段顺序与 flash_cute.py 的 _Config 对齐。
struct Config {
    int bq, bk, stages, reverse_blocks, ilp_reduce, lazy_rescale, alias_q, smem_slack, use_swizzle;
};

DEV float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 2);
    return x + __shfl_xor_sync(0xffffffff, x, 1);
}

// ==================== 在线 softmax，全部使用 base-2 ====================
// score 和 numerator 都已经转成 (行, 本线程列) 视图。行数总是 2，列数分别为
// BK/4 和 D/4；只有默认 BK=64 时两者才一样。m 在四个 lane 间相同，l 暂时私有。
template<bool ILP, class Scores, class Output>
DEV void update(Scores score, Output numerator, float (&m)[2], float (&l)[2], bool lazy) {
    constexpr int Chains = ILP ? 4 : 1;
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
        // (1) 每条依赖链先各求一个最大值。比例为正，可把缩放推到局部 max 后。
        float peaks[Chains];
        CUTE_UNROLL
        for (int t = 0; t < Chains; ++t) peaks[t] = -INFINITY;
        CUTE_UNROLL
        for (int c = 0; c < size<1>(score); ++c)
            peaks[c % Chains] = fmaxf(peaks[c % Chains], score(h,c));
        float peak = peaks[0];
        if constexpr (ILP) peak = fmaxf(fmaxf(peak,peaks[1]), fmaxf(peaks[2],peaks[3]));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));

        // (2) 每行首块都能看见 key 0，故首轮 alpha=0。后续若整个块被 mask，
        //     旧最大值仍有限，alpha=1，此块的所有权重都为零。
        float next = fmaxf(m[h], peak * scale2);
        float alpha = exp2f(m[h] - next);
        float sums[Chains] = {};
        CUTE_UNROLL
        for (int c = 0; c < size<1>(score); ++c) {
            float p = exp2f(score(h,c) * scale2 - next);
            score(h,c) = p;                         // 原位改作未归一化的 P
            sums[c % Chains] += p;
        }
        float sum = sums[0];
        if constexpr (ILP) sum = (sum+sums[1]) + (sums[2]+sums[3]);
        l[h] = alpha * l[h] + sum;                  // 共享 alpha，线性求和可推迟到收尾

        // (3) 旧分子和旧分母必须乘同一 alpha；新分子稍后由 PV 加进来。
        if (!lazy || next > m[h]) {
            CUTE_UNROLL
            for (int c = 0; c < size<1>(numerator); ++c) numerator(h,c) *= alpha;
        }
        m[h] = next;
    }
}

template<int BQ, int BK, bool SwizzleOn>
__global__ __launch_bounds__(BQ * 2) void flash_fwd(
    BF const* Q, BF const* K, BF const* V, BF* O, float* L2,
    int nq, int nk, bool causal, Config cfg) {
    // ==================== 选出本 batch 与 Q 行块 ====================
    // 因果下越靠后要读的 KV 越多。倒排只改变 block 到行块的映射，不依赖执行顺序。
    int qb = causal && cfg.reverse_blocks ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
    int q0 = qb * BQ;
    int end = causal ? min(nk, q0+BQ) : nk;
    int tiles = (end + BK - 1) / BK;
    size_t b = blockIdx.y;

    // ==================== smem 与每线程寄存器 ====================
    // K[stages], V[stages], Q。alias_q 时 Q 借 K[1]，第 0 轮屏障后才能覆盖。
    extern __shared__ __align__(128) unsigned char storage[];
    auto* keys = reinterpret_cast<BF*>(storage);
    auto* values = keys + cfg.stages * BK * D;
    auto sQ = shared_tile<BQ,SwizzleOn>(cfg.alias_q ? keys + BK*D : values + cfg.stages*BK*D);
    auto sK = [&](int s) { return shared_tile<BK,SwizzleOn>(keys + s*BK*D); };
    auto sV = [&](int s) { return shared_tile<BK,SwizzleOn>(values + s*BK*D); };
    auto coord = coordinates<BQ,BK>(threadIdx.x);
    auto acc_o = accumulator<BQ,D>();
    auto numerator = rows_view(acc_o);
    float m[2] = {-INFINITY,-INFINITY}, l[2] = {};

    // ==================== 序言：Q 一组，KV 每块一组 ====================
    // 即使请求很短也提交空组，wait_group 的编号与实际有效 tile 数解耦。
    auto fetch = [&](int j, int slot) {
        if (j < tiles) {
            stage<BQ>(global_tile<BK>(K,b,nk,j), sK(slot), nk-j*BK);
            stage<BQ>(global_tile<BK>(V,b,nk,j), sV(slot), nk-j*BK);
        }
        cp_async_fence();
    };
    stage<BQ>(global_tile<BQ>(Q,b,nq,qb), sQ, nq-q0);
    cp_async_fence();
    for (int j = 0; j < cfg.stages-1; ++j) fetch(j,j);
    if (cfg.stages == 3) cp_async_wait<2>();
    else if (cfg.stages == 2) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    auto rQ = load_left(sQ);

    // ==================== 主循环：每次消费一个 KV tile ====================
    for (int j = 0; j < tiles; ++j) {
        int slot = j % cfg.stages;
        if (cfg.stages == 1) fetch(j,slot);
        // 最多保留 stages-2 个后续组。barrier 同时保证跨 warp 可见和旧槽无人再读。
        if (cfg.stages == 3) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        if (cfg.stages > 1) {
            int next = j + cfg.stages - 1;
            fetch(next, next % cfg.stages);
        }

        // (1) S = QKᵀ。K 的内存视图已经是 MMA 需要的 (n,k)。
        auto acc_s = accumulator<BQ,BK>();
        mma_step<BQ>(acc_s, rQ, sK(slot), LdB{});

        // (2) 只有尾块或穿过对角线的块才查逐元素坐标。填零的 K 也可能获得
        //     exp(0) 权重，必须在求最大值之前把对应分数设成 -inf。
        int k0 = j * BK;
        if (k0+BK > nk || (causal && k0+BK-1 > q0)) {
            CUTE_UNROLL
            for (int x = 0; x < size(acc_s); ++x) {
                int i = q0 + get<0>(coord(x));
                int key = k0 + get<1>(coord(x));
                if (key >= nk || (causal && key > i)) acc_s(x) = -INFINITY;
            }
        }

        // (3) 先沿行看 C，再把同一份数据看成 A。转置视图与 .trans 各管一层：
        //     前者给出 V(d,j) 所指地址，后者把非连续的 j 放进 MMA 所需寄存器。
        auto scores = rows_view(acc_s);
        if (cfg.ilp_reduce) update<true>(scores,numerator,m,l,cfg.lazy_rescale);
        else update<false>(scores,numerator,m,l,cfg.lazy_rescale);
        mma_step<BQ>(acc_o, as_left(acc_s), transpose_view(sV(slot)), LdBT{});
        if (cfg.stages == 1) __syncthreads();     // 单槽下一轮要先写，不能等到读前
    }

    // ==================== 收尾：完整行和只规约一次 ====================
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
        float sum = quad_sum(l[h]);
        float inv = 1.0f / sum;
        CUTE_UNROLL
        for (int c = 0; c < size<1>(numerator); ++c) numerator(h,c) *= inv;
        int i = q0 + get<0>(coord(make_coord(0,h),0,0));
        if (threadIdx.x % 4 == 0 && i < nq) L2[b*nq+i] = m[h] + log2f(sum);
    }
    store<BQ>(O,b,nq,qb,acc_o);
}

// 预编译 DSL sweep_tiles.py 使用的形状。共享内存超出默认上限时按需 opt in。
template<int BQ, int BK, bool SwizzleOn = true>
int launch(BF const* Q, BF const* K, BF const* V, BF* O, float* L2,
           int b, int nq, int nk, bool causal, Config cfg, cudaStream_t stream) {
    int rows = (cfg.alias_q ? 0 : BQ) + 2 * BK * cfg.stages;
    int bytes = rows * D * sizeof(BF) + cfg.smem_slack;
    if (bytes > 48*1024) {
        auto err = cudaFuncSetAttribute(flash_fwd<BQ,BK,SwizzleOn>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err != cudaSuccess) return err;
    }
    dim3 grid((nq+BQ-1)/BQ, b);
    flash_fwd<BQ,BK,SwizzleOn><<<grid,BQ*2,bytes,stream>>>(Q,K,V,O,L2,nq,nk,causal,cfg);
    return cudaGetLastError();
}
} // namespace fa

extern "C" int flash_fwd_cute(fa::BF const* Q, fa::BF const* K, fa::BF const* V,
                              fa::BF* O, float* L2, int b, int nq, int nk, int causal,
                              fa::Config const* config, cudaStream_t stream) {
    using namespace fa;
    Config cfg = *config;
    if (cfg.stages < 1 || cfg.stages > 3 || cfg.smem_slack < 0 || cfg.smem_slack > 1024 ||
        (cfg.alias_q && (cfg.stages != 2 || cfg.bq != cfg.bk))) return cudaErrorInvalidValue;
    auto args = [&](auto fn) { return fn(Q,K,V,O,L2,b,nq,nk,causal,cfg,stream); };
    if (!cfg.use_swizzle)
        return cfg.bq == 64 && cfg.bk == 64 ? args(launch<64,64,false>) : int(cudaErrorInvalidValue);
    if (cfg.bq == 64 && cfg.bk == 64) return args(launch<64,64>);
    if (cfg.bq == 32 && cfg.bk == 32) return args(launch<32,32>);
    if (cfg.bq == 64 && cfg.bk == 32) return args(launch<64,32>);
    if (cfg.bq == 128 && cfg.bk == 64) return args(launch<128,64>);
    if (cfg.bq == 128 && cfg.bk == 128) return args(launch<128,128>);
    return cudaErrorInvalidValue;
}
