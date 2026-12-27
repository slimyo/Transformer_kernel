// Q=a[m,64]，K=b、V=c 均为 [n,64]。按行在线 Softmax，左上因果、缩放 1/8。
#define TASK 7
#define READY 0
#include "judge.cuh"

__global__ void solve(Args x) {
    // TODO: 写计算、必要的同步和边界检查。可自由改 launch。
    (void)x;
}

void launch(Args x) {
    solve<<<x.m,64>>>(x);
}
