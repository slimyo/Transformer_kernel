// a,b 为 [m,n]。out[i] = max(0, a[i]+b[i])。最后一个 block 可能不足。
#define TASK 1
#define READY 0
#include "judge.cuh"

__global__ void solve(Args x) {
    // TODO: 写计算、必要的同步和边界检查。可自由改 launch。
    (void)x;
}

void launch(Args x) {
    solve<<<(x.m*x.n+255)/256,256>>>(x);
}
