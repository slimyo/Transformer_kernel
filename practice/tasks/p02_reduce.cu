// a[m,n] → out[m]。一个 block 处理一行，n 可能大于 blockDim.x。
#define TASK 2
#define READY 0
#include "judge.cuh"

__global__ void solve(Args x) {
    // TODO: 写计算、必要的同步和边界检查。可自由改 launch。
    (void)x;
}

void launch(Args x) {
    solve<<<x.m,256>>>(x);
}
