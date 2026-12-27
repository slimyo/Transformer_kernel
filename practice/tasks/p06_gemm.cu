// 行主序 a[m,k] @ b[k,n] → out[m,n]。共享分块，对边界补零。
#define TASK 6
#define READY 0
#include "judge.cuh"

__global__ void solve(Args x) {
    // TODO: 写计算、必要的同步和边界检查。可自由改 launch。
    (void)x;
}

void launch(Args x) {
    solve<<<dim3((x.n+15)/16,(x.m+15)/16),dim3(16,16)>>>(x);
}
