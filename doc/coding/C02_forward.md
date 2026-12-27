# 第 2 章 让一个线程块算完 64 行注意力（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S02_forward.md)　·　[下一章](../study/S03_backward.md)

## 1 造一条能肉眼检查的输入

本篇只追踪输出的第 64 行。完成[构建](../BUILD.md)后运行下面的例子。令 Q、K 全零，V 的第 j 行全是 j。这样每个可见位置的分数都是零，首行输出 0，第 64 行就是 0 到 64 的平均值。

```bash
python3 -B - <<'PY'
import torch
from src.flashattention.flash_cute import forward
kw = dict(device="cuda", dtype=torch.bfloat16)
q = torch.zeros(1,70,64,**kw)
k = torch.zeros(1,130,64,**kw)
v = torch.arange(130,**kw).view(1,130,1).expand_as(k).contiguous()
o,z = forward(q,k,v,True)
print(o[0,[0,63,64,69],0].tolist(), z[0,64].item())
PY
```

预期为 `[0.0, 31.5, 32.0, 34.5]` 和约 6.02237，后者是 log₂65。若第 64 行变成了 64.5，先查是否错误地纳入了全部 130 个位置。

## 2 从 Python 跟到 block 0

[src/flashattention/flash_cute.py · 45–51](../../src/flashattention/flash_cute.py#L45-L51)

```python
def forward(q, k, v, causal=False):
    """Raw forward for validation/inference. Returns BF16 O and FP32 log2 partition."""
    check(q, k, v, causal)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    launch(library().fa_forward, (q,k,v,out,lse), q,k,causal)
    return out, lse
```

`check` 检查同设备、形状、连续性和指针对齐。切片即使连续，起点偏了一个 BF16 也不满足 16 字节搬运的要求。`launch` 在 Q 所属设备读取 PyTorch 当前流，把数据地址和流句柄交给 [fa_forward](../../src/flashattention/forward.cu#L102-L109)。CUDA 返回成功只代表启动检查通过，读取结果前仍要等待设备完成。

[src/flashattention/forward.cu · 49–53](../../src/flashattention/forward.cu#L49-L53)

```cpp
__shared__ __align__(128) BF sm[3][64*64];
auto qs = tile(sm[0]), ks = tile(sm[1]), vs = tile(sm[2]);
int q0 = (Causal ? gridDim.x - 1 - blockIdx.x : blockIdx.x) * M;
int end = Causal ? min(nk,q0+M) : nk;
size_t b = blockIdx.y;
```

网格为 `(2,1)`，由于反序，寻找第 64 行要停在 block 0。`q0=64`，`end=128`，外层循环 j 取 0 和 64。这里用查询块上界来裁剪。行内更严格的限制在 update。整个块的空线程也要到达屏障。

## 3 先追搬数据的线程，再追算答案的线程

[src/flashattention/tiles.cuh · 25–36](../../src/flashattention/tiles.cuh#L25-L36)

```cpp
template<class Tensor>
DEV void stage(Tensor dst, BF const* src, int rows) {
    using Copy = cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<Vec, Vec>;
    int c = (threadIdx.x % 8) * 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = threadIdx.x / 8 + 16 * i;
        // Never form a pointer beyond the allocation, even for a predicated copy.
        const BF* p = src + (r < rows ? r * D + c : 0);
        Copy::copy(*reinterpret_cast<Vec const*>(p),
                   *reinterpret_cast<Vec*>(&dst(r,c)), r < rows);
    }
```

挑线程 11，`c=24`，四次搬行 1、17、33、49，每次 8 个 BF16。对于本例的尾部 Q，只有第 1 行有效，对应全局第 65 行。其余三次传入安全地址和假谓词，ZFILL 把共享内存相应位置置零。读者只需统一按 64 行处理。[tile](../../src/flashattention/tiles.cuh#L17-L23) 把逻辑坐标转成 swizzle 后的地址。

再看结果的持有者。

[src/flashattention/tiles.cuh · 104–107](../../src/flashattention/tiles.cuh#L104-L107)

```cpp
DEV int row_in_tile(int r) {
    return (threadIdx.x / 32) * 16 + (threadIdx.x % 32) / 4 + r * 8;
}
DEV int col_in_tile(int n) { return n * 8 + (threadIdx.x % 4) * 2; }
```

线程 0 和线程 3 的 `r=0` 都对应第 64 行。`n=0` 时各管相对列 0–1 和 6–7。第二轮 j=64，线程 0 只有第一个值合法，线程 3 的这对值都不合法。归约之后两者的分母必须一样。`r=1` 对应第 72 行，超过 70 行，[store](../../src/flashattention/tiles.cuh#L109-L120) 和 LSE 的写回都要跳过。

## 4 给两个屏障各写一句注释

[src/flashattention/forward.cu · 66–84](../../src/flashattention/forward.cu#L66-L84)

```cpp
for (int j = 0; j < end; j += N) {
    Frag score{};
    product<false>(score, qr, ks);
    // Current K has been consumed by every warp after the barrier. V must be ready.
    cute::cp_async_wait<0>();
    __syncthreads();
    int next = j + N;
    if (next < end) {
        stage(ks,k + size_t(next)*D,nk-next);
        cute::cp_async_fence();
    }
    update<Causal>(state, score, q0, j, nk);
    product<true>(state.out, as_left(score), vs);
    if (next < end) {
        cute::cp_async_wait<0>();
        __syncthreads(); // All V reads finished and next K visible.
        stage(vs,v + size_t(next)*D,nk-next);
        cute::cp_async_fence();
    }
```

先在第 71 行停下。此时 QK 已经读取完当前 K，V 的异步拷贝也要完成，后面才能往 K 的位置填下一块。走到第 81 行，读者已经消费了当前 V，而且即将使用的 K 已经就绪。V 的空间才可以重用。观察最后一轮，两个 `next < end` 都为假，当前轮的乘法和更新仍然执行。

这里容易看反的是 [product](../../src/flashattention/tiles.cuh#L66-L85) 的模板参数。`false` 按右输入的行取向量，算的是 $AB^T$。`true` 借助转置装载形成 $AB$。看调用点的变量，前者就是 QK，后者就是权重乘 V。

[src/flashattention/tiles.cuh · 93–101](../../src/flashattention/tiles.cuh#L93-L101)

```cpp
DEV Left as_left(Frag const& x) {
    Left a;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            a.k[n/2].x[2*(n%2)+r] = pack(x.n[n].x[2*r], x.n[n].x[2*r+1]);
    }
    return a;
```

`n/2` 让相邻两个 8 列片段落进同一组寄存器。`n%2` 区分前后半组，r 区分本线程持有的两行。这里的 pack 确实转成了 BF16，分母仍由 FP32 计算。

## 5 完成一次定位练习

回到例子，第 64 行第一轮分子是 `0+…+63=2016`，分母 64。第二轮只加一项 64，分母成为 65。最终 [归一化和 LSE 写回](../../src/flashattention/forward.cu#L86-L98) 给出 32 和 log₂65。只让每四个线程的第一个写 z，避免四份相同数据竞争一个地址。

1. 把 `True` 改为 `False`。此时首行也应输出 64.5。若只在 N=130 时错，优先看最后两行的装载与掩码。
2. 保留因果，改成 Q 有 130 行、K 有 70 行。第 129 行应看到多少个位置？`min(nk,i+1)` 给出 70。注意这里的矩形因果从左上角对齐。

---

[学习目录](../START.md)　·　[本章概念](../study/S02_forward.md)　·　[下一章](../study/S03_backward.md)
