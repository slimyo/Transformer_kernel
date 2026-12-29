// 在主机枚举真实的 CuTe partition；只需要 NVCC 和头文件，无需启动 GPU。
#include "tiles.cuh"
#include <cassert>
#include <cstdio>
using namespace fa;

template<int BQ, int BK>
void check_layout() {
    int copied[BK][D] = {}, computed[BQ][BK] = {};
    auto kv = make_identity_tensor(Block<BK>{});
    int offsets[BK*D];
    for (int x = 0; x < BK*D; ++x) offsets[x] = x;
    auto addr = make_tensor(offsets + 0, shared_layout<BK>());
    auto vt = transpose_view(addr);
    for (int j = 0; j < BK; ++j) {
        for (int d = 0; d < D; ++d) {
            int physical = j*D + 8*((d/8) ^ (j%8)) + d%8;
            assert(addr(j,d) == physical && vt(d,j) == physical);
        }
    }
    for (int tid = 0; tid < size(Mma<BQ>{}); ++tid) {
        auto src = G2S<BQ>{}.get_slice(tid).partition_S(kv);
        auto dst = G2S<BQ>{}.get_slice(tid).partition_D(addr);
        for (int x = 0; x < size(src); ++x) {
            auto [j,d] = src(x);
            assert(dst(x) == addr(j,d));
            assert(j == tid/8 + (x/8)*(BQ/4) && d == 8*(tid%8)+x%8);
            ++copied[j][d];
        }

        auto c = coordinates<BQ,BK>(tid);
        auto rc = rows_view(c);
        auto scores = partition_fragment_C(Mma<BQ>{}, Block<BQ,BK>{});
        for (int h = 0; h < 2; ++h) {
            for (int x = 0; x < BK/4; ++x) {
                auto [i,j] = rc(h,x);
                assert(i == 16*(tid/32) + (tid%32)/4 + 8*h);
                assert(j == 8*(x/2) + 2*(tid%4) + x%2);
                ++computed[i][j];
            }
        }
        // 给每个 C 寄存器填一个可由坐标独立预测的精确 BF16 整数。
        // 由 A 的真实 partition 反查，能抓到只覆盖一次但列对次序不对的错误。
        for (int x = 0; x < size(c); ++x) scores(x) = get<0>(c(x)) + get<1>(c(x));
        auto a = as_left(scores);
        auto target = Mma<BQ>{}.get_slice(tid).partition_A(make_identity_tensor(Block<BQ,BK>{}));
        for (int x = 0; x < size(a); ++x)
            assert(float(a(x)) == get<0>(target(x)) + get<1>(target(x)));
        if (tid == 11 && BQ == 64 && BK == 64) {
            print("tid 11: C(0) = "); print(c(0));
            print(", C layout = "); print(scores.layout());
            print(", A layout = "); print(a.layout()); print("\n");
        }
    }
    for (auto& row : copied) for (int n : row) assert(n == 1);
    for (auto& row : computed) for (int n : row) assert(n == 1);
    printf("PASS BQ=%d BK=%d copy, swizzle, transpose, C rows and C -> A\n", BQ,BK);
}

int main() {
    check_layout<32,32>();
    check_layout<64,32>();
    check_layout<64,64>();
    check_layout<128,64>();
    check_layout<128,128>();
}
