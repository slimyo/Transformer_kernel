# 第 1 章 一行注意力为什么可以分段计算（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S01_online.md)　·　[下一章](../study/S02_forward.md)

## 1 先运行一个会拆穿错误实现的例子

本篇从 CPU 小函数走到 GPU 状态更新。目标是能给每个变量写清单位，知道调试时应该先打印什么。后续命令默认在项目根目录执行。

```bash
python3 -B - <<'PY'
from scripts.lab import part, merge, vector_error
for v in (0, 9):
    a, b = part([(0,v)]), part([(3,10)])
    print(a, b, "平均", (a[0]+b[0])/2, "合并", merge([a,part([]),b]))
    assert abs(merge([b,a])-(v+80)/9) < 1e-12
print("最坏分量误差", vector_error(L=65,ps=16,S=5,D=128))
PY
```

第一轮会打印 `(0.0, 0.0)` 和 `(10.0, 3.0)`。元组第二项的 3 代表对数分母。调试时如果先打印了两份归一化输出，很容易误以为两个分段权重相等。

## 2 CPU 版如何把同一个函数用两次

[scripts/lab.py · 70–80](../../scripts/lab.py#L70-L80)

```python
def part(pairs):
    # Scores in log2 units. Return normalized output and base-2 log mass.
    if not pairs: return float('nan'),-inf
    m=max(s for s,v in pairs)
    l=fsum(2**(s-m) for s,v in pairs)
    return fsum(v*2**(s-m) for s,v in pairs)/l,m+log2(l)

def merge(parts):
    kept=[(z,o) for o,z in parts if z!=-inf]
    if not kept: raise ValueError('empty request')
    return part(kept)[0]
```

第一次 `part` 读入 `(分数, V 分量)`，返回 `(输出分量, z)`。`merge` 的列表推导把这对值调了个头，第二次调用就自然实现了按分段权重合并。空段刻意带 NaN，只有在解包时过滤掉它才安全。尝试只传空段，会收到 `ValueError`。这个函数把全空请求判为错误。

`vector_error` 进一步做两条独立路径。一条保留逻辑顺序，用自然指数算完整向量。另一条先打乱物理页，按地址查表，分成 5 段，在每个输出维度调用上面的两个函数。65 个位置按 32 行成块，只有前 3 段有内容。这样一次输入同时覆盖页尾、块尾和空段。详见 [vector_error](../../scripts/lab.py#L82)。

## 3 找到 CUDA 里同样的三份状态

[src/flashattention/forward.cu · 4–8](../../src/flashattention/forward.cu#L4-L8)

```cpp
struct State {
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {};
    Frag out{};
};
```

`m` 和 `l` 各有两项，是因为一个线程同时持有两行的部分输出。看第 28 行之前，先沿着 [update](../../src/flashattention/forward.cu#L12-L27) 找到可见列的上界、乘 `scale2` 的地方、两次 shuffle。完成这些步骤后，同一行的四个协作线程得到相同的 m。

[src/flashattention/forward.cu · 28–42](../../src/flashattention/forward.cu#L28-L42)

```cpp
float alpha = exp2f(s.m[r] - m);
float sum = 0;
#pragma unroll
for (int n = 0; n < 8; ++n) {
    float* x = &p.n[n].x[2*r];
    x[0] = exp2f(x[0] - m);
    x[1] = exp2f(x[1] - m);
    sum += x[0] + x[1];
    s.out.n[n].x[2*r]   *= alpha;
    s.out.n[n].x[2*r+1] *= alpha;
}
sum += __shfl_xor_sync(0xffffffff, sum, 2);
sum += __shfl_xor_sync(0xffffffff, sum, 1);
s.l[r] = s.l[r] * alpha + sum;
s.m[r] = m;
```

这里 p 所在的寄存器原来装分数，循环后改装当前块的权重。`sum` 先加线程自己持有的列，再通过两次交换覆盖四个线程。旧分子的每个分量各有一个持有者，修正 alpha 时就不用再互相交换。新分子在 [第 78 行的第二次矩阵乘](../../src/flashattention/forward.cu#L77-L78) 才加进去。若只读 update，会误以为这里只算了分母。

## 4 对照独立答案

[tests/flash_check.py · 32–41](../../tests/flash_check.py#L32-L41)

```python
for i in range(0, q.size(1), 512):
    rows = slice(i, i+512)
    qi, g = q[:,rows], go[:,rows]
    score = (qi @ k.mT) * 0.125
    if causal:
        idx = torch.arange(i,i+qi.size(1), device=q.device)
        score.masked_fill_(key[None,:] > idx[:,None], -torch.inf)
    p = score.softmax(-1)
    out[:,rows] = p @ v
    lse[:,rows] = score.logsumexp(-1) * log2(e)
```

参考实现把查询切成 512 行，K 仍是全部历史。每行的分母一次求完，避免参考和被测实现共享同一块间递推错误。`logsumexp` 在自然底上工作，乘 `log2(e)` 后才能与前向的 `lse2` 比较。

## 5 读完代码的两个检查

1. 给所有可见分数加 7 个以 2 为底的单位，O 和 lse2 各怎么变？预期 O 不变，lse2 增加 7。只检查 O 会漏掉一类反向错误。
2. 如果第一块全被遮住，初始 m 和新 m 都是负无穷，会发生什么？该前向要求 K 非空，左上因果时每行均能看到第 0 列。扩展到任意掩码前，需要先定义全空行，并处理两个负无穷相减的情况。

---

[学习目录](../START.md)　·　[本章概念](../study/S01_online.md)　·　[下一章](../study/S02_forward.md)
