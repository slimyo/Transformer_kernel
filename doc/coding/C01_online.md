# 第 1 章 一行注意力为什么可以分段计算（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S01_online.md)　·　[下一章](../study/S02_forward.md)

[课程地图](README.md) · [版本路线](../ROADMAP.md) · [FD01 · 两段答案怎样合成一个答案](flashdecoding/FD01.md)

这篇保留按问题查找的代码实验。先读版本差异，再按原始例子复算坐标。

## 版本推演 · 从一行递推到分段合并

先在 E01 找到更新顺序。只有线程 0 扫完该块全部分数后，其他线程才能用新的 alpha 调整旧分子。

[decode.cu 第 75–86 行](../../src/flashdecoding/versions/naive_e01/decode.cu#L75-L86)

```cpp
__syncthreads();                        // 四个 warp 已发布打分，允许 tid 0 覆盖成概率
// (4) 只让一个线程做在线更新。自然指数与自然对数成对使用。
if (!tid) {
    float next=peak;
    for (int r=0;r<valid;++r) next=fmaxf(next,prob[r]);
    alpha=expf(peak-next);
    float sum=0.f;
    for (int r=0;r<valid;++r) { prob[r]=expf(prob[r]-next); sum+=prob[r]; }
    peak=next;
    den=den*alpha+sum;
}
__syncthreads();                        // 概率和旧分子乘子属于同一轮，禁止混读
```

换到 v1 的第二阶段。每个 warp 处理每四段中的一段，读取前面已归一化的 O。试把上面的 4 与 0 两行代入，x、y 代表同一个权重下两个相邻输出列。

[merge.cu 第 17–26 行](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/merge.cu#L17-L26)

```cpp
float sum=0.f,x=0.f,y=0.f;
// (2) 归一化的 O_s 需乘 2^(z_s-max z)，空段为 -inf，不能对空行做 -inf - -inf。
for (int s=warp;s<part.count;s+=4) {
    float z=p.lse[base+s];
    float w=z==-INFINITY?0.f:exp2f(z-hi);
    float2 a=*reinterpret_cast<float2 const*>(p.po+(base+s)*D+d);
    sum+=w;
    x+=w*a.x;
    y+=w*a.y;
}
```

最后看 [v2 调度](../../src/flashdecoding/versions/v2_sm120_fp8_tc_mtp_varlen/schedule.cuh)。它改变能读哪些段，保持合并公式不变。排查错误时先打印逻辑段号和 z，与 CPU 对齐，再对比每列分子。若只有 FP8 结果恰好差一个固定倍数，优先检查 V 的比例施加了几次。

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

## 3 哪些量每轮必须统一，哪些可以等等？

[src/flashattention/forward.cu · 79–82](../../src/flashattention/forward.cu#L79-L82)

```cpp
auto coord = coordinates<BQ,BK>(threadIdx.x);
auto acc_o = accumulator<BQ,D>();
auto numerator = rows_view(acc_o);
float m[2] = {-INFINITY,-INFINITY}, l[2] = {};
```

`acc_o` 是每线程的 32 个 FP32 分子，`numerator` 指向同一组寄存器，按两行各 16 个值读取。每行的 m 要在四个协作 lane 中相同，否则各自生成的权重尺度不同，下一次 PV 会混合不同尺度的贡献。

[src/flashattention/forward.cu · 27–33](../../src/flashattention/forward.cu#L27-L33)

```cpp
CUTE_UNROLL
for (int c = 0; c < size<1>(score); ++c)
    peaks[c % Chains] = fmaxf(peaks[c % Chains], score(h,c));
float peak = peaks[0];
if constexpr (ILP) peak = fmaxf(fmaxf(peak,peaks[1]), fmaxf(peaks[2],peaks[3]));
peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
```

[掩码](../../src/flashattention/forward.cu#L119-L129) 已把不可见列改成负无穷。比例为正，先对未缩放分数取最大值再缩放是等价的。每个线程负责一部分列，伙伴来自 xor 2 与 xor 1。

[src/flashattention/forward.cu · 37–48](../../src/flashattention/forward.cu#L37-L48)

```cpp
float next = fmaxf(m[h], peak * scale2);
float alpha = exp2f(m[h] - next);
float sums[Chains] = {};
CUTE_UNROLL
for (int c = 0; c < size<1>(score); ++c) {
    float p = exp2f(score(h,c) * scale2 - next);
    score(h,c) = p;                         // 原位改作未归一化的 P
    sums[c % Chains] += p;
}
float sum = sums[0];
if constexpr (ILP) sum = (sum+sums[1]) + (sums[2]+sums[3]);
l[h] = alpha * l[h] + sum;                  // 共享 alpha，线性求和可推迟到收尾
```

`score` 的寄存器从 logits 改装本轮权重。这里的 `l[h]` 只包括本线程拥有的列。四个 lane 共用 alpha，所以先各自做 `alpha·l_lane+sum_lane`，再把四份结果相加，等价于每轮归约后更新完整的 l。新分子在 [PV](../../src/flashattention/forward.cu#L131-L136) 中累加，旧分子在这之前也要乘 alpha。

[src/flashattention/forward.cu · 142–149](../../src/flashattention/forward.cu#L142-L149)

```cpp
for (int h = 0; h < 2; ++h) {
    float sum = quad_sum(l[h]);
    float inv = 1.0f / sum;
    CUTE_UNROLL
    for (int c = 0; c < size<1>(numerator); ++c) numerator(h,c) *= inv;
    int i = q0 + get<0>(coord(make_coord(0,h),0,0));
    if (threadIdx.x % 4 == 0 && i < nq) L2[b*nq+i] = m[h] + log2f(sum);
}
```

到收尾才对分母做两次 shuffle。此时每个 lane 都能归一化自己的输出列，每四人只需一人写 L2。试把第一块第一个 lane 的局部权重和设为 1、其他三人设为 0，再加入最大值高 3 的第二块。每人都要按 1/8 修正旧值，只有最后跨四人求和才能得到 9/8。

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

## 合并前先看对数单位

若两段 z 分别为 0、2，输出 0、10，按 log₂ 得 8。若把它们当自然对数，得到约 8.81。先用这个反例检查两个阶段是否采用同一底数。

对照源码　[FD01 · 两段答案怎样合成一个答案](flashdecoding/FD01.md)
