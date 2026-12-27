# 第 3 章 不保存概率矩阵，反向如何求梯度（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S03_backward.md)　·　[下一章](../study/S04_decode.md)

## 1 用不可见列检查梯度

本篇要跟踪三个核如何共享前向保存的状态。先把上篇的 70×130 变成可求导输入。在[编译完成](../BUILD.md)的环境中运行。

```bash
python3 -B - <<'PY'
import torch
from src.flashattention.flash_cute import attention
torch.manual_seed(17)
q,k,v = [torch.randn(1,n,64,device='cuda',dtype=torch.bfloat16,
                     requires_grad=True) for n in (70,130,130)]
attention(q,k,v,True).float().sum().backward()
for t in (k,v):
    print(t.grad[0,69].abs().max().item(), t.grad[0,70:].count_nonzero().item())
    assert not t.grad[0,70:].count_nonzero().item()
PY
```

行 69 仍能被查询 69 看见，后面的 60 行都不可见。测试能抓住用错因果方向、尾块漏写等错误。对照实验可改用非因果并去掉最后一个断言。

## 2 从 PyTorch 进入三个 CUDA 核

[src/flashattention/flash_cute.py · 54–60](../../src/flashattention/flash_cute.py#L54-L60)

```python
class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal):
        out, lse = forward(q,k,v,causal)
        ctx.save_for_backward(q,k,v,out,lse)
        ctx.causal = causal
        return out
```

`forward` 的 Python 原始接口会返回 O 与 LSE2。在 `attention` 里只有 O 对调用者可见，余下数据留在 ctx。反向入口先令 dO 连续且满足 16 字节对齐，分配三份梯度与一份行标量，交给 [fa_backward](../../src/flashattention/backward.cu#L78-L93)。它按同一条流依次启动 row_delta、dQ、dKV，前一核的写入可以供后一核读取。这里只支持一阶导。

[src/flashattention/backward.cu · 5–13](../../src/flashattention/backward.cu#L5-L13)

```cpp
__global__ void row_delta(BF const* o, BF const* go, float* delta, int nq) {
    int i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= nq) return;
    size_t r = size_t(blockIdx.y)*nq + i;
    size_t t = r*D + threadIdx.x % 32;
    float a = float(o[t])*float(go[t]) + float(o[t+32])*float(go[t+32]);
    #pragma unroll
    for (int d=16; d; d/=2) a += __shfl_xor_sync(0xffffffff, a, d);
    if (threadIdx.x % 32 == 0) delta[r] = a;
```

以第 64 行为例，寻找 block 16 的 warp 0。每个 lane 在相隔 32 的两列上做乘加，蝶形交换 5 次后，lane 0 写入这一行的 δ。若用 `sum()` 作损失，dO 全为 1，手工检查只要求 O 的行和。

## 3 模板参数切换了什么

[src/flashattention/backward.cu · 27–37](../../src/flashattention/backward.cu#L27-L37)

```cpp
int base = blockIdx.x * 64;
int own = KV ? nk : nq;
stage(a, (KV ? k : q) + size_t(base)*D, own-base);
stage(b, (KV ? v : go) + size_t(base)*D, own-base);
cute::cp_async_fence();
cute::cp_async_wait<0>();
__syncthreads();
Left x = load_left(a), y = load_left(b);
Frag grad{}, grad_v{};
int start = Causal && KV ? base : 0;
int end = KV ? nq : (Causal ? min(nk, base+64) : nk);
```

把 `KV` 展开两次即可读懂。`false` 时固定 Q、dO，扫 K、V。`true` 时固定 K、V，扫 Q、dO。因果 dKV 的最后一块从 128 开始，`start=128,end=70`，循环零次。寄存器由 `Frag grad{}` 零初始化，[尾声](../../src/flashattention/backward.cu#L72-L74) 仍把两个有效位置的零写回。

[src/flashattention/backward.cu · 58–66](../../src/flashattention/backward.cu#L58-L66)

```cpp
int row = base + row_in_tile(l/2);
int col = t + col_in_tile(n) + l%2;
int i = KV ? col : row;
int j = KV ? row : col;
bool valid = i < nq && j < nk && (!Causal || j <= i);
int ix = min(i, nq-1);
float w = valid ? exp2f(p.n[n].x[l]*scale2 - lse2[ix]) : 0.0f;
p.n[n].x[l] = w;
ds.n[n].x[l] = w * (ds.n[n].x[l] - delta[ix]) * scale;
```

重点在第 60 行。dKV 用 $KQ^T$ 形成转置后的分数，当前列才是查询 i。δ 与 LSE 始终按 i 取数。`ix` 对尾块做地址保护，`valid` 决定数学上是否贡献权重。转置只改变排布，因果条件仍是 j≤i。

## 4 检查双缓冲交接

[src/flashattention/backward.cu · 43–50](../../src/flashattention/backward.cu#L43-L50)

```cpp
__syncthreads(); // All warps have copied their permanent left operands.
if (start < end) fetch(start, 0);
int slot = 0;
for (int t = start; t < end; t += 64, slot ^= 2) {
    cute::cp_async_wait<0>();
    __syncthreads(); // Current tiles are ready. Prior readers vacated the other pair.
    if (t + 64 < end) fetch(t + 64, slot ^ 2);
    auto cur_a = tile(sm[slot]), cur_b = tile(sm[slot+1]);
```

第一个屏障防止提前覆盖固定输入。`slot ^= 2` 将索引在 0 和 2 之间切换，每一组占两块。等当前组可读、确认上一轮读者已离开另一组，才能向另一组发异步拷贝。若是最后一轮，`t+64<end` 为假。可以在[单缓冲补丁](../../records/flashattention/single-buffer.patch) 中对照第二种安排。

## 5 跟独立答案做交叉检查

[tests/flash_check.py · 42–47](../../tests/flash_check.py#L42-L47)

```python
    dp = g @ v.mT
    ds = p * (dp - (dp*p).sum(-1, keepdim=True)) * 0.125
    dq[:,rows] = ds @ k
    dk += ds.mT @ qi
    dv += p.mT @ g
return out,lse,dq,dk,dv
```

参考实现直接形成每个查询块的完整概率，沿键方向归约算 δ。dQ 对每行只赋值一次，dK 与 dV 则要跨 512 行的查询批次相加。这里直接用概率和 dP，CUDA 版通过已舍入的 BF16 输出求 δ，两者允许有误差。

```bash
python3 -B tests/flash_check.py
python3 -B tests/check_tiles.py
```

**自测**　把参考实现的 `dk +=` 改为普通赋值，哪类输入才能暴露问题？只有跨越 512 行查询边界才能覆盖已有结果，套件中的 `2049×2047` 正适合检查。若把 `scale` 错乘到 dV 分支，前向仍能全对，所以要独立检查三份梯度。

---

[学习目录](../START.md)　·　[本章概念](../study/S03_backward.md)　·　[下一章](../study/S04_decode.md)
