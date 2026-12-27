// a[m,n] → out[m,n]。按行做稳定 softmax，输入有 ±1000 偏移。
#define TASK 5
#define READY 0
#include "judge.cuh"

__global__ void solve(Args x) {
    // TODO: 写计算、必要的同步和边界检查。可自由改 launch。
    (void)x;
}

void launch(Args x) {
    solve<<<x.m,256>>>(x);
}
