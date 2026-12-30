# 第 2 章 让一个线程块算完 64 行注意力（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S02_forward.md)　·　[下一章](../study/S03_backward.md)

[课程地图](README.md) · [版本路线](../ROADMAP.md) · [FA03 · v0 Forward · 盯住一条跨边界的查询](flashattention/FA03.md)

这篇保留按问题查找的代码实验。先读版本差异，再按原始例子复算坐标。

## 版本推演 · v0 到 v2 的时间轴与寄存器预算

先把 v0 的 Q 与整对 KV 提交画成两行。在 v1 下列序言里数三次提交。即使尾部没有下一块，空组也保持 wait 编号一致。

[pipe.cuh 第 67–77 行](../../src/flashattention/versions/v1_kv_pipe_reg_diet/pipe.cuh#L67-L77)

```cpp
auto fetch = [&](BF const* src, auto dst, int j) {
    if (j<last) stage(global_tile(src,b,a.nk,j),dst,a.nk-j*N);
    cp_async_fence();
};
stage(global_tile(a.q,b,a.nq,qb),sQ,a.nq-q0);
cp_async_fence();
fetch(a.k,key(first),first);
fetch(a.v,val(first),first);
cp_async_wait<2>();                         // Q 已完成，当前的 K、V 可以继续飞行
__syncthreads();                            // 发布 Q 各线程的向量，所有 warp 都在别名覆盖之前
auto rQ=load_left(sQ);                      // A ((2,2,2),1,4)，16 个 BF16x2 寄存器
```

再看交接。C 上的 n8 模式经 `as_left` 打包为 A，随后才等待 V。请在片段上分别标记线程号、行内低位和迭代号。逻辑重排可以在寄存器就地完成。

[pipe.cuh 第 94–100 行](../../src/flashattention/versions/v1_kv_pipe_reg_diet/pipe.cuh#L94-L100)

```cpp
update<LazyRescale>(rows_view(acc),o,m,l,scale2);
auto rP=as_left(acc);                   // n8=2*kb+kh，C → A ((2,2,2),1,4)
// (3) V_j 就绪，K_{j+1} 仍可在途。全体 warp 离开旧 V 槽后方可投递 V_{j+1}。
cp_async_wait<1>();
__syncthreads();
mma_step(acc_o,rP,transpose_view(val(j)),LdBT{});
fetch(a.v,val(j+1),j+1);
```

v2 用 task 的商定位配对，用余数确定重块或轻块。取 n=64、第一对 w=64 与 1，再把 t 推到 heavy 两侧，验证没有重复 tile。单独检查奇数块的中心对。

[schedule.cuh 第 24–34 行](../../src/flashattention/versions/v2_causal_sched_gqa_d256/schedule.cuh#L24-L34)

```cpp
template<int P, bool KV>
__host__ __device__ constexpr Slice map(int n, int task) {
    int w=n-task/P, t=task%P, heavy=parts<P>(n,w);
    if (t>=heavy) {
        t-=heavy;
        w=n+1-w;
    }
    int count=parts<P>(n,w), block=KV ? n-w : w-1;
    int begin=KV ? block : 0;
    return {block,t,begin+t*w/count,begin+(t+1)*w/count};
}
```

宽头入口把前缀端点换成请求内行号。令 Nq=2、Nk=5，右下因果掩码的两行分别可见 4 和 5 列。把 q 的 7 号头和 8 号头代入 16/2，确认 KV 头跨过边界。

[prefill.cu 第 87–100 行](../../src/flashattention/versions/v2_causal_sched_gqa_d256/prefill.cu#L87-L100)

```cpp
int hk=h/(a.hq/a.hk);                       // 连续 Hq/Hkv 个头共享一份 KV，不展开缓存
auto ptr=[&](View x, int head, int row) {
    return static_cast<T const*>(x.ptr)+b*x.batch+head*x.head+row*x.row;
};
int shift=a.right ? nk-nq : 0;
int limit=Causal ? min(nk,max(0,q0+64+shift)) : nk;
int tiles=(limit+31)/32;
extern __shared__ __align__(128) unsigned char raw[];
auto* sm=reinterpret_cast<T*>(raw);
auto sq=make_tensor(make_smem_ptr(sm),layout<64,D>());
auto slot=[&](int j,int v) {
    auto base=sm+(64+((j&1)+2*v)*32)*D;
    return make_tensor(make_smem_ptr(base),layout<32,D>());
};
```

`make_tensor` 的指针决定槽起点，`layout` 决定槽内坐标。`j&1` 选择时隙，v 选择 K 或 V。以 D256 代入，Q、K₀、K₁、V₀、V₁ 起点依次为 0、32、48、64、80 KiB。末尾到 96 KiB 的空间已占满，理论活跃 warp 比例只有 8.33%。用 [计时程序](../../bench/qwen4/prefill.py) 的窗口时钟算 MFU，别把驻留度当成 MFU。

## 1 造一条能肉眼检查的输入

本篇只追踪输出的第 64 行。完成[构建](../BUILD.md)后运行下面的例子。令 Q、K 全零，V 的第 j 行全是 j。这样每个可见位置的分数都是零，首行输出 0，第 64 行就是 0 到 64 的平均值。

```bash
python3 -B - <<'PY'
import torch
from src.flashattention.flash_cute import flash_fwd_cute
kw = dict(device="cuda", dtype=torch.bfloat16)
q = torch.zeros(1,70,64,**kw)
k = torch.zeros(1,130,64,**kw)
v = torch.arange(130,**kw).view(1,130,1).expand_as(k).contiguous()
o,z = flash_fwd_cute(q,k,v,is_causal=True)
print(o[0,[0,63,64,69],0].tolist(), z[0,64].item())
PY
```

预期为 `[0.0, 31.5, 32.0, 34.5]` 和约 6.02237，后者是 log₂65。若第 64 行变成了 64.5，先查是否错误地纳入了全部 130 个位置。

## 2 对照 DSL 读入口

| DSL | C++ | 先核对的约束 |
|---|---|---|
| [包装层](../../src/flashattention/dsl/flash_attn_autograd.py) | [flash_cute.py](../../src/flashattention/flash_cute.py) | 调用签名、布局整理、O 与 L2 |
| [前向构造与 kernel](../../src/flashattention/dsl/flash_attn_naive.py) | [tiles.cuh](../../src/flashattention/tiles.cuh) | CTA、TiledCopy、TiledMMA 以及 fragment 的形状 |
| `_vt`、`_g2s` | `transpose_view`、`stage` | 转置仍指向同一物理地址，越界向量变为零 |
| `kernel` 的序言、主循环、收尾 | [flash_fwd](../../src/flashattention/forward.cu#L59-L151) | 等待组数、掩码、P 的舍入点、只写一次 L2 |

[src/flashattention/versions/v0_e06_baseline/flash_cute.py · 93–100](../../src/flashattention/versions/v0_e06_baseline/flash_cute.py#L93-L100)

```python
def make_fwd_runner(Q, K, V, is_causal=False):
    """返回 (run, O, L2)。run() 复用输入与输出缓冲；视图若需拷贝，在建 runner 时完成。"""
    _check(Q, K, V, is_causal)
    Q, K, V = map(_prep, (Q,K,V))
    O = torch.empty_like(Q)
    L2 = torch.empty(Q.shape[:2], device=Q.device, dtype=torch.float32)
    run = _bind(library().flash_fwd_cute, (Q,K,V,O,L2), is_causal, c.pointer(_FWD))
    return run, O, L2
```

建 runner 时一次性整理视图、分配输出并绑定地址，`run()` 时取当前流。若原输入需要生成连续副本，多次调用会重读这份副本；改原始视图后要重建。`flash_fwd_cute` 调用一次 runner，训练则用 `flash_attn_func`。

[src/flashattention/forward.cu · 65–69](../../src/flashattention/forward.cu#L65-L69)

```cpp
int qb = causal && cfg.reverse_blocks ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
int q0 = qb * BQ;
int end = causal ? min(nk, q0+BQ) : nk;
int tiles = (end + BK - 1) / BK;
size_t b = blockIdx.y;
```

70×130 的网格为 (2,1)。因果反序后 block 0 对应 qb=1，q0=64，end=128。循环处理两个键块，它们各自从列 0、64 开始。end 是整个行块的上界，单行可见列还要再查。

## 3 分别追踪搬运线程与计算线程

[src/flashattention/tiles.cuh · 23–32](../../src/flashattention/tiles.cuh#L23-L32)

```cpp
template<int BQ> using Mma = decltype(make_tiled_mma(
    SM80_16x8x16_F32BF16BF16F32_TN{}, Layout<Shape<Int<BQ/16>,_1,_1>>{}));
static_assert(size(Mma<M>{}) == Threads);

using G2SAtom = Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, BF>;
template<int BQ> using G2S = decltype(make_tiled_copy(
    G2SAtom{},
    Layout<Shape<Int<BQ/4>,_8>, Stride<_8,_1>>{},  // 相邻线程沿 D 排，默认 16 行 × 8 线程
    Layout<Shape<_1,_8>>{}));                // 一个线程一次 8 个 BF16 = 16 B
static_assert(size(G2S<M>{}) == Threads);
```

默认 BQ=64，4 个 warp 沿 M 排。搬运按 16×8 排成 128 个人，每人拿 1×8 个 BF16。线程 11 搬行 1、17、33、49 的列 24..31。本例尾 Q 块只有六行，所以只应真正读取第一趟。

[src/flashattention/tiles.cuh · 77–84](../../src/flashattention/tiles.cuh#L77-L84)

```cpp
auto coord = thr.partition_S(make_identity_tensor(shape(g)));
CUTE_UNROLL
for (int m = 0; m < size<1>(coord); ++m) {
    auto ij = coord(0,m,0);
    bool valid = get<0>(ij) < remaining;
    auto src = make_tensor(g.data() + (valid ? g.layout()(ij) : 0), Layout<_8>{});
    copy(G2SAtom{}.with(valid), src, dst(_,m,0));
}
```

给 `identity` 和输入做相同的分区就能查到行号。无效向量以本块合法基址作为源并关闭谓词，硬件将目标 16 字节置零。满块直接对源和目的执行 [整块 copy](../../src/flashattention/tiles.cuh#L66-L72)。再看同一线程负责的 C。

[src/flashattention/tiles.cuh · 124–127](../../src/flashattention/tiles.cuh#L124-L127)

```cpp
template<int BQ = M, int C = D>
CUTE_HOST_DEVICE auto coordinates(int tid) {
    return Mma<BQ>{}.get_slice(tid).partition_C(make_identity_tensor(Block<BQ,C>{}));
}
```

线程 11 的第一个 C 对应 (2,6)，在第二个 Q 块即查询 66；到第二个 K 块，列 6 对应全局 key 70，被掩掉。查询 64 对应的是线程 0..3 的第一行，第二块仅线程 0 的第一个分数有效。读取 `coord(x)` 即可判断，CUDA 主循环无需另写一套 lane 算术。

## 4 用同一块共享内存推导两种右操作数

[src/flashattention/tiles.cuh · 55–62](../../src/flashattention/tiles.cuh#L55-L62)

```cpp
template<class Tensor>
CUTE_HOST_DEVICE auto transpose_view(Tensor s) {
    // CuTe MMA 的右操作数约定为 B(n,k)。PV 要求 B(d,j) = V(j,d)。
    // 内层先生成 V 的逻辑列主序编号 j + BK*d，外层再交给原布局求物理地址。
    auto swap = make_layout(make_shape(size<1>(s), size<0>(s)),
                            make_stride(size<0>(s), _1{}));
    return make_tensor(s.data(), composition(s.layout(), swap));
}
```

在 QKᵀ 中，B(n,k) 就是 K 的 (历史,特征)。在 PV 中，B(n,k) 要读 V 的 (特征,历史) 视图。先用 `swap` 生成原 V 的逻辑编号，再由原布局映射到 swizzle 后的物理位置。用 `B(6,2)=V(2,6)` 验算，默认布局的实际元素偏移是 150。只构造列主序物理 stride 会丢掉异或。

[src/flashattention/tiles.cuh · 97–104](../../src/flashattention/tiles.cuh#L97-L104)

```cpp
DEV auto load_left(Shared sA, Atom atom = {}) {
    constexpr int BQ = decltype(size<0>(sA))::value;
    auto mma = Mma<BQ>{}.get_slice(threadIdx.x);
    auto rA = mma.partition_fragment_A(sA);       // ((2,2,2),1,4)，跨整个扫描常驻
    auto load = make_tiled_copy_A(atom, Mma<BQ>{});
    auto thr = load.get_slice(threadIdx.x);
    copy(load, thr.partition_S(sA), thr.retile_D(rA));
    return rA;
```

`partition_fragment_A` 根据 MMA 分工提供目标寄存器。`partition_S` 指定参与 ldmatrix 时由各线程提供的地址。`retile_D` 将已有寄存器切成 copy 指令期望的分组。两种分区之间的数据交换是 ldmatrix 的一部分。

[src/flashattention/tiles.cuh · 108–120](../../src/flashattention/tiles.cuh#L108-L120)

```cpp
DEV void mma_step(Acc& acc, Left const& rA, Shared sB, Atom atom) {
    auto mma = Mma<BQ>{}.get_slice(threadIdx.x);
    auto rB = mma.partition_fragment_B(sB);       // 默认 ((2,2),8,4)
    auto load = make_tiled_copy_B(atom, Mma<BQ>{});
    auto thr = load.get_slice(threadIdx.x);
    auto src = thr.partition_S(sB);
    auto dst = thr.retile_D(rB);
    // 每次只读一个 k16，默认马上消费 8 个 n8，不要求整块 B 同时存活。
    CUTE_UNROLL
    for (int k = 0; k < size<2>(rA); ++k) {
        copy(load, src(_,_,k), dst(_,_,k));
        gemm(Mma<BQ>{}, rA(_,_,k), rB(_,_,k), acc);
    }
```

B 逐个 k16 装入后立即交给 `gemm`。C++ 在当前 m16n8k16 分区下选 A 的 x4 和 B 的 x2；DSL 源码的 B 也写为 x4，两个 API 构造的 copy 分区不能逐字互抄。先核对每线程有效元素数，再核对读到的坐标。

## 5 C 的两种读法

[src/flashattention/tiles.cuh · 138–143](../../src/flashattention/tiles.cuh#L138-L143)

```cpp
CUTE_HOST_DEVICE auto rows_view(Tensor& t) {
    auto l = t.layout();
    CUTE_STATIC_ASSERT_V(size<1>(l) == _1{});
    auto rows = make_layout(get<0,1>(l), make_layout(get<0,0>(l), get<2>(l)));
    return make_tensor(t.data(), rows);
}
```

`rows_view` 取 h 作为第一维，把 e 和 n 合成列维度。实际数据和 identity 都可这样看，但各自的 stride 必须保留。对照 [update](../../src/flashattention/forward.cu#L18-L56)，每行 16 个分数由本线程持有，跨行的值绝不在一次归约里相遇。

[src/flashattention/tiles.cuh · 148–156](../../src/flashattention/tiles.cuh#L148-L156)

```cpp
CUTE_HOST_DEVICE auto as_left(Tensor const& acc) {
    auto l = logical_divide(acc.layout(), make_tile(_, _, _2{}));
    auto a = make_layout(make_layout(get<0,0>(l), get<0,1>(l), get<2,0>(l)),
                         get<1>(l), get<2,1>(l));
    auto view = make_tensor(acc.data(), a);
    auto rA = make_tensor<BF>(shape(view));
    copy(view, rA);                              // 唯一的数据转换是 FP32 → BF16
    return rA;
}
```

`logical_divide` 在 n 模式拆出 (kh,kb)。`get<2,0>` 取 kh 并入 e、h，`get<2,1>` 留作 k16 块号。看 [槽号推导](../DESIGN.md) 和 [主机穷举](../../tests/flash_layout.cu)，再试把 BK 改为 32。改变的是 P 的列数，最终输出宽度仍是 64。

## 6 给每个缓冲找到最后一个读者

[src/flashattention/forward.cu · 93–100](../../src/flashattention/forward.cu#L93-L100)

```cpp
stage<BQ>(global_tile<BQ>(Q,b,nq,qb), sQ, nq-q0);
cp_async_fence();
for (int j = 0; j < cfg.stages-1; ++j) fetch(j,j);
if (cfg.stages == 3) cp_async_wait<2>();
else if (cfg.stages == 2) cp_async_wait<1>();
else cp_async_wait<0>();
__syncthreads();
auto rQ = load_left(sQ);
```

默认两个 stage，先发 Q，再发 KV₀，`wait<1>` 只要求 Q 到齐。所有线程从 sQ 取到 rQ，后续沿 K 扫描都使用它。

[src/flashattention/forward.cu · 103–113](../../src/flashattention/forward.cu#L103-L113)

```cpp
for (int j = 0; j < tiles; ++j) {
    int slot = j % cfg.stages;
    if (cfg.stages == 1) fetch(j,slot);
    // 最多保留 stages-2 个后续组。barrier 同时保证跨 warp 可见和旧槽无人再读。
    if (cfg.stages == 3) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (cfg.stages > 1) {
        int next = j + cfg.stages - 1;
        fetch(next, next % cfg.stages);
    }
```

第 0 轮 `wait<0>` 等 KV₀。屏障后才可以向槽 1 写 KV₁，即使 Q 曾借用该槽也安全。下一轮同一道屏障还保证 KV₀ 不再有读者。三级时开头允许保留一个后续组，单级时在 [PV 后](../../src/flashattention/forward.cu#L136-L137) 补一道屏障。把三种情况画成时间线再读 [check_tiles](../../tests/check_tiles.py)。

## 7 完成一次定位练习

回到例子，第 64 行第一轮分子是 `0+…+63=2016`，分母 64。第二轮只加一项 64，分母成为 65。最终 [归一化和 LSE 写回](../../src/flashattention/forward.cu#L140-L150) 给出 32 和 log₂65。只让每四个线程的第一个写 z，避免四份相同数据竞争一个地址。

1. 把 `True` 改为 `False`。此时首行也应输出 64.5。若只在 N=130 时错，优先看最后两行的装载与掩码。
2. 保留因果，改成 Q 有 130 行、K 有 70 行。第 129 行应看到多少个位置？`min(nk,i+1)` 给出 70。注意这里的矩形因果从左上角对齐。

---

[学习目录](../START.md)　·　[本章概念](../study/S02_forward.md)　·　[下一章](../study/S03_backward.md)

## 找出不能省的那一步

给 lane 11 的 (10,47) 画两条箭头。非因果时继续做行归约和打包；若左上因果，分数要先置负无穷。改变共享视图不能代替掩码。

对照源码　[FA03 · v0 Forward · 盯住一条跨边界的查询](flashattention/FA03.md)
