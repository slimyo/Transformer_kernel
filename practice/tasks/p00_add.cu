// 先跑通样例。a,b,out 均为 [m,n]，一维网格加法。
#define TASK 0
#define READY 1
#include "judge.cuh"

__global__ void solve(Args x) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i < x.m*x.n) x.out[i] = x.a[i] + x.b[i];
}

void launch(Args x) {
    solve<<<(x.m*x.n+255)/256,256>>>(x);
}
