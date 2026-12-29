// 在 CPU 上展开真实的 CuTe 共享布局及搬运分区。v2 的 D256 分成 4 组 64 列。
// 验证全部物理地址，特别是两个 64 列子块边界与 V 的转置取址。
#include "../src/flashattention/versions/v2_causal_sched_gqa_d256/layout.cuh"
#include <cassert>
#include <cstdio>
using namespace cute;
template<int R,int D>
void verify() {
    int values[R*D], visits[R*D]={};
    for (int i=0; i<R*D; ++i) values[i]=i;
    auto s=make_tensor(values+0,fa_v2::layout<R,D>());
    auto st=fa::transpose_view(s);
    for (int tid=0; tid<128; ++tid) {
        // 每线程负责的 8 个标量连续，沿行方向每轮前进 1024/D 行。
        auto copy=fa_v2::Move<bfloat16_t,D>{}.get_slice(tid);
        auto dst=copy.partition_D(s);
        for (int i=0; i<size(dst); ++i) {
            int r=tid/(D/8)+(i/8)*(1024/D), d=(tid%(D/8))*8+i%8;
            int expect=r*D+(((d/8)^(r&7))*8)+d%8;
            assert(dst(i)==expect && st(d,r)==expect);
            ++visits[expect];
        }
    }
    for (int x:visits) assert(x==1);
    printf("PASS R=%d D=%d copy, xor and V transpose\n",R,D);
}
int main() {
    verify<64,64>(); verify<64,128>(); verify<64,256>();
    verify<32,64>(); verify<32,128>(); verify<32,256>();
}
