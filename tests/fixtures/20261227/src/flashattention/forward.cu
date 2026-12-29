#include "tiles.cuh"

namespace fa {
struct State {
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {};
    Frag out{};
};

// Logits are in base-2 units. Each four-lane group owns two independent rows.
template<bool Causal>
DEV void update(State& s, Frag& p, int q0, int k0, int nk) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int i = q0 + row_in_tile(r);
        int limit = Causal ? min(nk, i + 1) : nk;
        float m = s.m[r];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int j = k0 + col_in_tile(n);
            float* x = &p.n[n].x[2*r];
            x[0] = j     < limit ? x[0] * scale2 : -INFINITY;
            x[1] = j + 1 < limit ? x[1] * scale2 : -INFINITY;
            m = fmaxf(m, fmaxf(x[0], x[1]));
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
        float alpha = exp2f(s.m[r] - m);
        float sum = 0;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            float* x = &p.n[n].x[2*r];
            x[0] = exp2f(x[0] - m);
            x[1] = exp2f(x[1] - m);
            sum += x[0] + x[1];
            s.out.n[n].x[2*r]   *= alpha;
            s.out.n[n].x[2*r+1] *= alpha;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        s.l[r] = s.l[r] * alpha + sum;
        s.m[r] = m;
    }
}

template<bool Causal>
__global__ __launch_bounds__(Threads) void flash_fwd(
    BF const* q, BF const* k, BF const* v, BF* out, float* lse2, int nq, int nk) {
    __shared__ __align__(128) BF sm[3][64*64];
    auto qs = tile(sm[0]), ks = tile(sm[1]), vs = tile(sm[2]);
    int q0 = (Causal ? gridDim.x - 1 - blockIdx.x : blockIdx.x) * M;
    int end = Causal ? min(nk,q0+M) : nk;
    size_t b = blockIdx.y;
    q += (b*nq + q0)*D;
    k += b*nk*D;
    v += b*nk*D;
    stage(qs,q,nq-q0);
    stage(ks,k,nk);
    cute::cp_async_fence();
    stage(vs,v,nk);
    cute::cp_async_fence();
    cute::cp_async_wait<1>();
    __syncthreads();
    Left qr = load_left(qs);
    State state;
    for (int j = 0; j < end; j += N) {
        Frag score{};
        product<false>(score, qr, ks);
        // Current K has been consumed by every warp after the barrier. V must be ready.
        cute::cp_async_wait<0>();
        __syncthreads();
        int next = j + N;
        if (next < end) {
            stage(ks,k + size_t(next)*D,nk-next);
            cute::cp_async_fence();
        }
        update<Causal>(state, score, q0, j, nk);
        product<true>(state.out, as_left(score), vs);
        if (next < end) {
            cute::cp_async_wait<0>();
            __syncthreads(); // All V reads finished and next K visible.
            stage(vs,v + size_t(next)*D,nk-next);
            cute::cp_async_fence();
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int i = q0 + row_in_tile(r);
        float inv = 1.0f/state.l[r];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            state.out.n[n].x[2*r] *= inv;
            state.out.n[n].x[2*r+1] *= inv;
        }
        if (threadIdx.x % 4 == 0 && i < nq)
            lse2[b*nq+i] = state.m[r] + log2f(state.l[r]);
    }
    store(out + (b*nq+q0)*D, nq-q0, state.out);
}
} // namespace fa

extern "C" int fa_forward(const fa::BF* q, const fa::BF* k, const fa::BF* v, fa::BF* out,
                          float* lse2, int b, int nq, int nk, int causal, cudaStream_t stream) {
    dim3 grid((nq+63)/64, b);
    if (causal)
        fa::flash_fwd<true><<<grid,128,0,stream>>>(q,k,v,out,lse2,nq,nk);
    else
        fa::flash_fwd<false><<<grid,128,0,stream>>>(q,k,v,out,lse2,nq,nk);
    return cudaGetLastError();
}
