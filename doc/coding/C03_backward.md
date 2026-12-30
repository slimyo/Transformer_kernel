# 第 3 章 不保存概率矩阵，反向如何求梯度（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S03_backward.md)　·　[下一章](../study/S04_decode.md)

[课程地图](README.md) · [版本路线](../ROADMAP.md) · [FA04 · v0 Backward · 梯度该落在哪个块](flashattention/FA04.md)

这篇保留按问题查找的代码实验。先读版本差异，再按原始例子复算坐标。

## 版本推演 · 反向的所有权交换与异步到达

沿 v0 的分离与融合两条分支读完，再到 v1 的 `atomic_dq`。第一道屏障之前的读者是 Q 和 dO 的使用者，之后的读者要按转置视图消费 dS。

[grad.cuh 第 17–28 行](../../src/flashattention/versions/v1_kv_pipe_reg_diet/grad.cuh#L17-L28)

```cpp
// (1) dSᵀ 的行归 key warp。先按 C 写，再以转置视图和 ldmatrix.trans 交给 query warp。
auto thr=Mma<64>{}.get_slice(threadIdx.x);
copy(ds,thr.partition_C(scratch));
__syncthreads();                            // 发布跨 warp 的 dS，同时等所有 warp 读完 Q、dO
auto rDS=load_left(transpose_view(scratch),LdAT{}); // A ((2,2,2),1,4)
auto part=accumulator();                    // C ((2,2),1,8)，每线程 16 个连续列对
mma_step(part,rDS,transpose_view(sK),LdBT{});
// (2) 一对 8 KiB 的 Q、dO 槽正好容纳 64×64 FP32。bit[1:4) ^= bit[6:9)，
// 同行的 float2 不拆开。先并入 1/sqrt(64)，从而取消最终单独的缩放发射。
// 逻辑 shape=(64,64)，stride=(64,1)。异或的输入位是行号低三位，地址单位为 FP32。
auto layout=composition(Swizzle<3,1,5>{},Layout<Block<64>,Stride<_64,_1>>{});
auto s=make_tensor(make_smem_ptr(reinterpret_cast<float*>(pair_storage)),layout);
```

按行 r=3、列 c=0 与 32 手算。行首为 192，异或 6 后字地址是 198 与 230，模 32 都得到 6。下一列都映射到 7。先画 256 B 行，再按具体指令切 128 B 子事务，才能断言是否需要两次服务。

[dq_transfer.cuh 第 64–72 行](../../src/flashattention/versions/v1_kv_pipe_reg_diet/dq_transfer.cuh#L64-L72)

```cpp
int32_t origin[]={0,tile*64,int(blockIdx.y)};
auto* dst=sm+slot*8192;
// (1) 每个 tile 8192 B。只有两次 TMA 均完成后相位才翻转，越界行由硬件补零。
cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_release,cuda::ptx::scope_cta,
                                      cuda::ptx::space_shared,ready+slot,16384u);
cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,
                                dst,&x,origin,ready+slot);
cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared,cuda::ptx::space_global,
                                dst+4096,&y,origin,ready+slot);
```

[dq_transfer.cuh 第 63–65 行](../../src/flashattention/versions/v1_kv_pipe_reg_diet/dq_transfer.cuh#L63-L65)

```cpp
if (threadIdx.x!=0) return;
int32_t origin[]={0,tile*64,int(blockIdx.y)};
auto* dst=sm+slot*8192;
```

一次 `expect_tx` 计两笔总字节，奇偶槽隔一次复用，相位隔两次翻转。沿 [grad.cuh](../../src/flashattention/versions/v1_kv_pipe_reg_diet/grad.cuh) 找到 wait 后的屏障，解释由一个线程等待时为何其余 warp 仍能安全读。最后跟到 [v2 梯度](../../src/flashattention/versions/v2_causal_sched_gqa_d256/backward.cu)，用 `map` 的 KV 参数反转块号。E18 只是历史测量点，当前源码保留 E19。

## 1 用不可见列检查梯度

本篇要跟踪不同反向路径如何共享前向保存的状态。先把上篇的 70×130 变成可求导输入。在[编译完成](../BUILD.md)的环境中运行。

```bash
python3 -B - <<'PY'
import torch
from src.flashattention.flash_cute import flash_attn_func, use_cute_bwd
use_cute_bwd()
torch.manual_seed(17)
q,k,v = [torch.randn(1,n,64,device='cuda',dtype=torch.bfloat16,
                     requires_grad=True) for n in (70,130,130)]
flash_attn_func(q,k,v,causal=True).float().sum().backward()
for t in (k,v):
    print(t.grad[0,69].abs().max().item(), t.grad[0,70:].count_nonzero().item())
    assert not t.grad[0,70:].count_nonzero().item()
PY
```

行 69 仍能被查询 69 看见，后面的 60 行都不可见。测试能抓住用错因果方向、尾块漏写等错误。对照实验可改用非因果并去掉最后一个断言。

## 2 在前向确定反向路径

[src/flashattention/versions/v0_e06_baseline/flash_cute.py · 166–180](../../src/flashattention/versions/v0_e06_baseline/flash_cute.py#L166-L180)

```python
class FlashAttnFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        O, L2 = flash_fwd_cute(Q,K,V,is_causal)
        ctx.save_for_backward(Q,K,V,O,L2)
        ctx.is_causal = is_causal
        ctx.bwd = _BWD_IMPL
        return O

    @staticmethod
    @once_differentiable
    def backward(ctx, dO):
        need = ctx.needs_input_grad[:3]
        grads = ctx.bwd(*ctx.saved_tensors, dO.contiguous(), ctx.is_causal, need=need)
        return (*grads, None)
```

`use_cute_bwd()` 选择分离版，`use_cute_bwd(fused=True)` 选择融合版。与 [DSL 包装器](../../src/flashattention/dsl/flash_attn_autograd.py) 一样，未切换时用分块 torch 反向。此处还将当前反向函数保存到 ctx，因此同一张图在 backward 前切换配置也不会误换路径。`need` 取自前三个输入是否需要梯度。

[src/flashattention/backward.cu · 10–23](../../src/flashattention/backward.cu#L10-L23)

```cpp
__global__ void row_delta(BF const* O, BF const* dO, float* delta, int nq) {
    int i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= nq) return;
    size_t row = size_t(blockIdx.y) * nq + i;
    int lane = threadIdx.x % 32;
    auto row_view = [&](BF const* x) {
        auto g = make_tensor(make_gmem_ptr(x + row*D), Layout<Shape<_32,_2>>{});
        return g(lane,_);
    };
    auto a = row_view(O), b = row_view(dO);
    float sum = float(a(0))*float(b(0)) + float(a(1))*float(b(1));
    CUTE_UNROLL
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (lane == 0) delta[row] = sum;
```

第 64 行由 block 16 的 warp 0 处理。`Layout<Shape<_32,_2>>` 为列主序，固定 lane 后正好得到相差 32 的两个输入。先在本线程求两项点积，再把 32 份部分和归约。对 `sum()` 损失，dO 全为 1，δ 等于此行 O 的和。

## 3 展开一次 KV 模板

[src/flashattention/backward.cu · 82–88](../../src/flashattention/backward.cu#L82-L88)

```cpp
int block = blockIdx.x;
int base = block * M;
int own = KV ? nk : nq;
int other = KV ? nq : nk;
int begin = causal && KV ? block : 0;
int end = causal && !KV ? min(nk,base+M) : other;
int stop = (end+N-1) / N;
```

dQ 的行是 query，causal 时只需扫到 `min(nk,base+64)`。dKV 的行是 key，最早能看到该 key 的 query 与它同块。最后一个 key 块 base=128，begin=2，stop=2，循环零次。[收尾](../../src/flashattention/backward.cu#L131-L140)仍要把两行梯度写零，不能让 `empty_like` 的旧值漏出来。

[src/flashattention/backward.cu · 32–45](../../src/flashattention/backward.cu#L32-L45)

```cpp
auto coord = coordinates(threadIdx.x);
CUTE_UNROLL
for (int x = 0; x < size(p); ++x) {
    int r = base + get<0>(coord(x));
    int c = scan + get<1>(coord(x));
    int i = KV ? c : r;
    int j = KV ? r : c;
    if (i < nq && j < nk && (!causal || j <= i)) {
        p(x) = exp2f(p(x)*scale2 - L2[i]);
        ds(x) = p(x) * (ds(x) - delta[i]);
    } else {
        p(x) = ds(x) = 0.0f;
    }
}
```

在 dKV 分支，Sᵀ=KQᵀ 的列才是 query。L2、δ 都按 i 取，因果条件始终是 j≤i。无效行在读取统计量前被排除。dS 暂不含 1/8，dQ 和 dK 统一在累加后缩放，dV 不乘这个比例。

## 4 用生存期验证两对槽

[src/flashattention/backward.cu · 92–101](../../src/flashattention/backward.cu#L92-L101)

```cpp
__shared__ __align__(128) BF sm[Fused ? 6 : 4][M*D];
auto left = shared_tile(sm[0]), right = shared_tile(sm[1]);
stage(global_tile(KV ? K : Q,b,own,block), left, own-base);
stage(global_tile(KV ? V : dO,b,own,block), right, own-base);
cp_async_fence();
cp_async_wait<0>();
__syncthreads();
auto rX = load_left(left);
auto rY = load_left(right);
__syncthreads();                             // 所有 warp 读完，V 槽才可另用
```

[src/flashattention/backward.cu · 104–115](../../src/flashattention/backward.cu#L104-L115)

```cpp
auto slot = [&](int t) { return (Fused ? 2 : 0) + 2 * ((t-begin) & 1); };
auto fetch = [&](int t) {
    stage(global_tile(KV ? Q : K,b,other,t), shared_tile(sm[slot(t)]), other-t*N);
    stage(global_tile(KV ? dO : V,b,other,t), shared_tile(sm[slot(t)+1]), other-t*N);
    cp_async_fence();
};
auto grad = accumulator(), grad_v = accumulator();
if (begin < stop) fetch(begin);
for (int t = begin; t < stop; ++t) {
    cp_async_wait<0>();
    __syncthreads();                         // 当前对可见，上一轮读者已离开另一对和 dSᵀ
    if (t+1 < stop) fetch(t+1);
```

左操作数进寄存器后，分离版在槽对 (0,1) 和 (2,3) 之间交替。融合版保留 K 与 V 两槽，后四槽轮流预取 Q、dO。每轮等待当前组，屏障确认另一对槽的读者也已离开，随后才发下一组。

[src/flashattention/backward.cu · 119–128](../../src/flashattention/backward.cu#L119-L128)

```cpp
// (1) S 与 dP 共用分区。KV 分支直接算 KQᵀ、VdOᵀ，不物化转置矩阵。
auto p = accumulator(), ds = accumulator();
mma_step(p, rX, sX, LdB{});
mma_step(ds, rY, sY, LdB{});
reconstruct<KV>(p,ds,L2+b*nq,delta+b*nq,base,t*N,nq,nk,causal);

// (2) C → A 只需线程内换视图。与前向 PV 一样，右操作数按转置视图加载。
if constexpr (KV) mma_step(grad_v, as_left(p), transpose_view(sY), LdBT{});
mma_step(grad, as_left(ds), transpose_view(sX), LdBT{});
if constexpr (Fused) accumulate_dq(ds,right,left,dQacc,b,nq,t);
```

`KV=true` 时，rX=K、rY=V、sX=Q、sY=dO。两份 C 片段重建出 Pᵀ 与 dSᵀ，再通过同一个 `as_left` 计算 dV、dK。到这里每个 CTA 都能独立写自己的输出块。

## 5 融合版还要做哪两种通信？

[src/flashattention/backward.cu · 54–68](../../src/flashattention/backward.cu#L54-L68)

```cpp
auto thr = Mma<M>{}.get_slice(threadIdx.x);
auto dst = thr.partition_C(scratch);
copy(ds, dst);
__syncthreads();                              // 所有 dSᵀ 写完，才可沿另一轴读
auto rDS = load_left(transpose_view(scratch), LdAT{});
auto part = accumulator();
mma_step(part, rDS, transpose_view(sK), LdBT{});
auto g = thr.partition_C(global_tile(dQacc,b,nq,qb));
auto coord = coordinates(threadIdx.x);
CUTE_UNROLL
for (int x = 0; x < size(part); ++x) {
    // 不同 key CTA 可同时贡献给同一 query。调用方先清零 FP32 工作区，
    // 再于所有原子加结束后统一缩放并转 BF16；相加顺序没有逐位确定性。
    if (qb*M + get<0>(coord(x)) < nq) atomicAdd(&g(x), part(x));
}
```

1. **CTA 内转置**。所有 warp 已把 V 收进 rY，原来的 V 槽可以改作 scratch。先写 dSᵀ，经过屏障再以 dS 方向载入。下一轮循环开头的屏障保护这次读取。
2. **CTA 间累加**。不同 key 块都对同一个 query 块有贡献。调用方先将 FP32 dQacc 清零，所有原子加结束后才 [缩放转型](../../src/flashattention/versions/v0_e06_baseline/flash_cute.py#L119-L130)。如果只请求 dK 或 dV，不分配这份 dQacc。

试把 `use_cute_bwd()` 改成融合版，检查前述不可见行仍为零。两种路径的吞吐取决于重算、写冲突、临时空间等共同因素。

## 6 跟独立答案做交叉检查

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
python3 -B tests/flash_api.py --dsl   # 已安装 CuTe DSL 时
```

**自测**　把参考实现的 `dk +=` 改为普通赋值，哪类输入才能暴露问题？只有跨越 512 行查询边界才能覆盖已有结果，套件中的 `2049×2047` 正适合检查。若把 `scale` 错乘到 dV 分支，前向仍能全对，所以要独立检查三份梯度。

---

[学习目录](../START.md)　·　[本章概念](../study/S03_backward.md)　·　[下一章](../study/S04_decode.md)

## 从依赖决定是否需要原子

给定两个不相交 KV 块，它们更新 dQ 的行却可能相同。画出 dQ、dK、dV 三块缓冲，把 atomic 的范围缩到 dQ，并标明谁负责清零。

对照源码　[FA04 · v0 Backward · 梯度该落在哪个块](flashattention/FA04.md)
