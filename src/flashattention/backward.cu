#include "tiles.cuh"

namespace fa {
// One warp per row. The projection onto O replaces the dense reduction over keys.
__global__ void row_delta(BF const* o, BF const* go, float* delta, int nq) {
    int i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= nq) return;
    size_t r = size_t(blockIdx.y)*nq + i;
    size_t t = r*D + threadIdx.x % 32;
    float a = float(o[t])*float(go[t]) + float(o[t+32])*float(go[t+32]);
    #pragma unroll
    for (int d=16; d; d/=2) a += __shfl_xor_sync(0xffffffff, a, d);
    if (threadIdx.x % 32 == 0) delta[r] = a;
}

// Each CTA owns all gradients of 64 rows of Q or 64 rows of K,V.
// KV mode computes S^T and dP^T. The normalizer still belongs to the query.
template<bool KV, bool Causal>
__global__ __launch_bounds__(Threads) void flash_grad(
    BF const* q, BF const* k, BF const* v, BF const* go,
    float const* lse2, float const* delta, BF* dq, BF* dk, BF* dv, int nq, int nk) {
    __shared__ __align__(128) BF sm[4][64*64];
    auto a = tile(sm[0]), b = tile(sm[1]);
    size_t z = blockIdx.y;
    q += z*nq*D; k += z*nk*D; v += z*nk*D; go += z*nq*D;
    delta += z*nq; lse2 += z*nq;
    int base = blockIdx.x * 64;
    int own = KV ? nk : nq;
    stage(a, (KV ? k : q) + size_t(base)*D, own-base);
    stage(b, (KV ? v : go) + size_t(base)*D, own-base);
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
    __syncthreads();
    Left x = load_left(a), y = load_left(b);
    Frag grad{}, grad_v{};
    int start = Causal && KV ? base : 0;
    int end = KV ? nq : (Causal ? min(nk, base+64) : nk);
    auto fetch = [&](int t, int slot) {
        stage(tile(sm[slot]),   (KV ? q : k) + size_t(t)*D, (KV ? nq : nk)-t);
        stage(tile(sm[slot+1]), (KV ? go : v) + size_t(t)*D, (KV ? nq : nk)-t);
        cute::cp_async_fence();
    };
    __syncthreads(); // All warps have copied their permanent left operands.
    if (start < end) fetch(start, 0);
    int slot = 0;
    for (int t = start; t < end; t += 64, slot ^= 2) {
        cute::cp_async_wait<0>();
        __syncthreads(); // Current tiles are ready. Prior readers vacated the other pair.
        if (t + 64 < end) fetch(t + 64, slot ^ 2);
        auto cur_a = tile(sm[slot]), cur_b = tile(sm[slot+1]);
        Frag p{}, ds{};
        product<false>(p, x, cur_a);
        product<false>(ds, y, cur_b);
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                int row = base + row_in_tile(l/2);
                int col = t + col_in_tile(n) + l%2;
                int i = KV ? col : row;
                int j = KV ? row : col;
                bool valid = i < nq && j < nk && (!Causal || j <= i);
                int ix = min(i, nq-1);
                float w = valid ? exp2f(p.n[n].x[l]*scale2 - lse2[ix]) : 0.0f;
                p.n[n].x[l] = w;
                ds.n[n].x[l] = w * (ds.n[n].x[l] - delta[ix]) * scale;
            }
        }
        product<true>(grad, as_left(ds), cur_a);
        if constexpr (KV) product<true>(grad_v, as_left(p), cur_b);
    }
    size_t offset = (z * own + base)*D;
    store((KV ? dk : dq)+offset, own-base, grad);
    if constexpr (KV) store(dv+offset, own-base, grad_v);
}
} // namespace fa

extern "C" int fa_backward(fa::BF const* q, fa::BF const* k, fa::BF const* v, fa::BF const* o,
                           float const* lse2, fa::BF const* go, fa::BF* dq, fa::BF* dk, fa::BF* dv,
                           float* delta, int b, int nq, int nk, int causal, cudaStream_t stream) {
    fa::row_delta<<<dim3((nq+3)/4,b),128,0,stream>>>(o,go,delta,nq);
    if (auto err = cudaGetLastError()) return err;
    dim3 q_grid((nq+63)/64,b), k_grid((nk+63)/64,b);
    if (causal) {
        fa::flash_grad<false,true><<<q_grid,128,0,stream>>>(q,k,v,go,lse2,delta,dq,dk,dv,nq,nk);
        if (auto err = cudaGetLastError()) return err;
        fa::flash_grad<true,true><<<k_grid,128,0,stream>>>(q,k,v,go,lse2,delta,dq,dk,dv,nq,nk);
    } else {
        fa::flash_grad<false,false><<<q_grid,128,0,stream>>>(q,k,v,go,lse2,delta,dq,dk,dv,nq,nk);
        if (auto err = cudaGetLastError()) return err;
        fa::flash_grad<true,false><<<k_grid,128,0,stream>>>(q,k,v,go,lse2,delta,dq,dk,dv,nq,nk);
    }
    return cudaGetLastError();
}
