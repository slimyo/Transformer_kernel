// Q=a[8,64]，K=b、V=c 为 [pages,16,2,64]，每四个 Q 共享一头。page 是逻辑到物理页映射。遍历全部 n 个有效 token，缩放 1/8。
#define TASK 8
#define READY 0
#include "judge.cuh"

__global__ void solve(Args x) {
    // TODO: 写计算、必要的同步和边界检查。可自由改 launch。
    (void)x;
}

void launch(Args x) {
    solve<<<x.m,64>>>(x);
}
