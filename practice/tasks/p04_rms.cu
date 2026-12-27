// s=a+b [m,n]。out[i,j]=s[i,j]*c[j]*rsqrt(mean(s[i,:]^2)+1e-5)。
#define TASK 4
#define READY 0
#include "judge.cuh"

__global__ void solve(Args x) {
    // TODO: 写计算、必要的同步和边界检查。可自由改 launch。
    (void)x;
}

void launch(Args x) {
    solve<<<x.m,256>>>(x);
}
