// a[m,n] → out[n,m]。挑战用 32×33 共享数组，让两端连续访问。
#define TASK 3
#define READY 0
#include "judge.cuh"

__global__ void solve(Args x) {
    // TODO: 写计算、必要的同步和边界检查。可自由改 launch。
    (void)x;
}

void launch(Args x) {
    solve<<<dim3((x.n+31)/32,(x.m+31)/32),dim3(32,8)>>>(x);
}
