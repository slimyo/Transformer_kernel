#pragma once
// 教学起点 E01。布局是从逻辑坐标到元素偏移的函数，自身不搬运任何数据。
// 与高性能版本独立。历史思路见 doc/NAIVE.md，本文件没有引用旧测量作为本次成绩。
// sm_120 编译实测，D128 / D256 主核每线程 63 / 78 个寄存器，串行合并 38 / 39，均未溢出。 详见 doc/M3.md。
#include <cute/tensor.hpp>

namespace learn_fd {
using namespace cute;
template<int D>
struct Geometry {
    static_assert(D==128 || D==256);
    // ================= 三张“谁负责哪一列”的图 =================
    // (1) 搬运按 16 B = 8 个半精度元素分。每行 D/8 个向量，128 个线程一轮搬 1024 个元素。
    static constexpr int Cols=D/8, Rows=128/Cols;
    using tile=Shape<_16,Int<D>>;
    using shared=Layout<Shape<_16,Int<D>>,Stride<Int<D>,_1>>;
    // 线程号 tid = r * Cols + c。value shape=(1,8) 是每个 tid 负责的连续列。
    using Threads=Layout<Shape<Int<Rows>,Int<Cols>>,Stride<Int<Cols>,_1>>;
    using Values=Layout<Shape<_1,_8>>;
    template<class T>
    CUTE_HOST_DEVICE static auto movement() {
        return make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>,T>{},Threads{},Values{});
    }
    // (2) 点积按 warp 重切。外层是 32 个 lane，内层 v 是持有的连续列，d=lane*(D/32)+v。
    using dot=Layout<Shape<_32,Int<D/32>>,Stride<Int<D/32>,_1>>;
    // (3) 写回再切一次。所有 128 个线程共同覆盖一行，d=tid+128*v。
    using store=Layout<Shape<_128,Int<D/128>>,Stride<_1,_128>>;
};
}
