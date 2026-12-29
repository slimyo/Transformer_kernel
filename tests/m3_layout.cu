// 主机枚举 CuTe 的真实分区。只证明静态坐标，不把 128 B 的理论分组当成 NCU 实测。
#include "src/flashdecoding/versions/naive_e01/layout.cuh"
#include "src/flashdecoding/versions/v1_conflict_free_bf16_tc/tiles.cuh"
#include <array>
#include <cassert>
#include <cstdio>

template<int D>
void teaching() {
    using G=learn_fd::Geometry<D>;
    using namespace cute;
    // (1) CuTe 从一张逻辑坐标网格产生每线程的子视图，比较手算行列号。
    auto coords=make_identity_tensor(typename G::tile{});
    auto plan=G::template movement<half_t>();
    std::array<int,16*D> hits{};
    for (int tid=0;tid<128;++tid) {
        auto local=plan.get_slice(tid).partition_D(coords);
        if (!tid) { printf("D%d partition_D ",D); print(shape(local)); printf("\n"); }
        assert(size<0>(local)==8 && size<1>(local)==16/G::Rows);
        for (int u=0;u<16/G::Rows;++u) for (int v=0;v<8;++v) {
            auto rc=local(v,u,0);
            int r=tid/G::Cols+u*G::Rows,c=tid%G::Cols*8+v;
            assert(get<0>(rc)==r && get<1>(rc)==c);
            ++hits[r*D+c];
        }
    }
    for (auto n:hits) assert(n==1);
    // (2) 点积和写回对应两种不同的列所有权。任一列分别反求唯一的 (thread,value)。
    for (int d=0;d<D;++d) {
        assert(typename G::dot{}(d/(D/32),d%(D/32))==d);
        assert(typename G::store{}(d%128,d/128)==d);
    }
}

template<int D,bool Byte>
void banks() {
    // (3) 每行固定一根 16 B 向量，连续八行合起来覆盖 32 个 bank。
    auto tile=fd::tile_layout<D,Byte>();
    auto out=fd::output_layout<D,Byte>();
    constexpr int vec=Byte?16:8;
    for (int row=0;row<16;row+=8) for (int c=0;c<D;c+=vec) {
        std::array<int,8> groups{};
        for (int r=row;r<row+8;++r) {
            int base=tile(r,c);
            assert(base==r*D+(c^((r%8)*vec)));
            for (int i=0;i<vec;++i) assert(tile(r,c+i)==base+i);
            ++groups[(base/vec)%8];
        }
        for (auto n:groups) assert(n==1);
    }
    // (4) finish 的每条 FP32 写，共 8 个头，每头 4 条 lane。按实际 MMA 列序遍历。
    std::array<int,8*D> hits{};
    for (int j=0;j<D/8;++j) for (int e=0;e<2;++e) {
        std::array<int,32> count{};
        for (int lane=0;lane<32;++lane) {
            int g=lane/4,t=lane%4;
            int c=Byte ? 32*(j/4)+8*t+4*e+j%4 : 8*j+2*t+e;
            int addr=out(g,c);
            assert(addr>=g*D && addr<(g+1)*D);
            ++count[addr%32]; ++hits[addr];
        }
        for (auto n:count) assert(n==1);
    }
    for (int r=0;r<8;++r) for (int c=0;c<D;c+=32) {
        std::array<int,32> count{};
        for (int lane=0;lane<32;++lane) ++count[out(r,c+lane)%32];
        for (auto n:count) assert(n==1);
    }
    for (auto n:hits) assert(n==1);
}

int main() {
    teaching<128>(); teaching<256>();
    banks<128,false>(); banks<256,false>(); banks<128,true>(); banks<256,true>();
    puts("PASS E01, K/V, sWarpO");
}
