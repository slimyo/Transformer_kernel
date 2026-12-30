# 第 7 章　从分离小核走到单 warp 写页

[学习目录](../START.md) · [原理](../study/S07_fusion.md) · [下一章](C08_bench.md)

[课程地图](README.md) · [版本路线](../ROADMAP.md) · [FU04 · MRoPE · 第 19 列向谁要数据](fused_ops/FU04.md)

这篇保留按问题查找的代码实验。先读版本差异，再按原始例子复算坐标。

## 版本推演 · 从六次落地到一次写页

先把原始发射顺序抄到纸上。标出每一步最后一次读的张量，再回看前面 v0 中同一共享数组何时能覆盖。

[steps.cu 第 133–144 行](../../src/fused_ops/versions/naive_steps/steps.cu#L133-L144)

```cpp
    dim3 qgrid(p.n,p.hq),kgrid(p.n,p.hk);
    unpack<T,D><<<dim3(p.n,p.hq+2*p.hk),D,0,stream>>>(p,s);
    norm<T,D><<<p.n*p.hq,D,0,stream>>>(p,q,s.nq,false);
    norm<T,D><<<p.n*p.hk,D,0,stream>>>(p,k,s.nk,true);
    mrope<T,D><<<qgrid,D,0,stream>>>(p,s.nq,static_cast<T*>(p.q));
    mrope<T,D><<<kgrid,D,0,stream>>>(p,s.nk,rotated);
    if (p.fp8) {
        quantize<T,D><<<p.n*p.hk,D,0,stream>>>(rotated,s.k8,p.ks);
        quantize<T,D><<<p.n*p.hk,D,0,stream>>>(v,s.v8,p.vs);
        scatter<uint8_t,D><<<kgrid,D,0,stream>>>(p,s.k8,s.v8);
    } else scatter<T,D><<<kgrid,D,0,stream>>>(p,rotated,v);
};
```

在 v1 的向量分支，Q 和 Gate 沿投影的大行步长读取，输出 Q 则按紧排头号放置。slot 决定写到物理池的位置。对齐条件不满足时请追踪 [通用读写](../../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu) 的退路。

[append.cu 第 134–141 行](../../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu#L134-L141)

```cpp
// 向量内第 j 列归 lane*8+j。头距 Q 为 2D、K/V 为 D。读取 slot 与读向量无依赖。
int64_t off=int64_t(t)*row.stride+(q?h*512:kv*256)+lane*8;
auto* ptr=reinterpret_cast<const Vec*>(static_cast<const T*>(row.p)+off);
auto x=*ptr;
int64_t slot=q?0:p.loc(t);
if (!q && (slot<0 || slot>=p.capacity)) return;
int64_t cache=(slot*HK+kv)*256+lane*8;
if (v) {
```

[append.cu 第 147–155 行](../../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu#L147-L155)

```cpp
auto wt=reinterpret_cast<const Vec*>(q?p.wq:p.wk)[lane];
// (1) 一条 lane 只查自己负责的一对频率，两个 BF16 共享一个 32-bit shuffle。
int axis=(p.axes>>(2*lane))&3;
int64_t pos=p.pos(axis*p.n+t);
auto* table=static_cast<const uint16_t*>(p.table);
uint32_t cs=0x3f80u;                       // 越界取单位旋转 (1,0)
if (pos>=0 && pos<p.max_pos)
    cs=unsigned(table[pos*64+lane])|(unsigned(table[pos*64+lane+32])<<16);
// (2) 保持原逐列平方和顺序，先舍入到 BF16。用四个槽表示八列，缩短中间值寿命。
```

[append.cu 第 164–176 行](../../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu#L164-L176)

```cpp
// (3) lane 0..7 的 NeoX 伙伴都在这八条内部。所有 32 条仍要为查表广播提供数据。
#pragma unroll
for (int j=0;j<8;j+=2) {
    unsigned pair=__bfloat16_as_ushort(x.x[j])|(unsigned(__bfloat16_as_ushort(x.x[j+1]))<<16);
    unsigned mate=__shfl_xor_sync(All,pair,4);
    #pragma unroll
    for (int e=0;e<2;++e) {
        unsigned trig=__shfl_sync(All,cs,8*(lane&3)+j+e);
        if (lane<8) {
            float other=float(__ushort_as_bfloat16(uint16_t(mate>>(16*e))));
            float c=float(__ushort_as_bfloat16(uint16_t(trig)));
            float s=float(__ushort_as_bfloat16(uint16_t(trig>>16)));
            x.x[j+e]=T(__fadd_rn(__fmul_rn(float(x.x[j+e]),c),__fmul_rn(lane<4?-other:other,s)));
```

**读代码要落到调用方**　找到真实链路中预先构造的 q 和 gate。每层用完前一层输出后才复用它们，十份 KV 历史却始终独立。比较 [M3 分离小核与融合链](../NAIVE.md) 和 [整段实测](../M4.md)，回答为什么单 warp 发射的收益在整模中会缩小。

[chain.py 第 116–119 行](../../bench/qwen4/chain.py#L116-L119)

```python
get_ops().fused_qk_rmsnorm_mrope_paged_kv_quant_append_out(
    x, layer.wq, layer.wk, self.pos, self.table, self.slots, k, v,
    self.q, self.gate, self.h, True, 1e-6, 1., True)
return self.q, self.gate
```

从 [CUDA 实现](../../src/fused_ops/versions/v0_block_smem_naive_fused/append.cu) 的 `append` 入口往下读。张量参数中，只有两个 KV 池带有可写别名标记。Meta 和 CUDA 共用形状约束，Meta 返回 Q 与 Gate 的规格。真实发射选当前流，横向网格对应 token，纵向对应 Hq+2Hkv 个头，块内线程数等于 D。

## 1 看三种输出各自的所有者

- `h < Hq` 处理 Q。门控打开时多读取同头的下一段 D 列，原样写 Gate。关闭时返回 [T,0,D] 的空张量。
- `Hq ≤ h < Hq+Hkv` 处理 K，读取自己的权重，写 K 池。
- 剩下 Hkv 个块处理 V，跳过归一化和旋转。两种页池的 `slot` 都按扁平 token 编号，负数或超容量直接跳过整个写入块。

## 2 盯住共享内存的最后一次读取

`row[0]` 先保存整头平方和，随后将保存旋转列 0。归约树末尾的屏障保证第一个值已就绪。还需要第二道屏障，防止某个 warp 尚未读取分母时，线程 0 已覆盖它。旋转快照写好以后，列 3 与列 35 使用相同的位置，各读对方的归一化结果，最后各写一个分量。

## 3 对照验证

[FP32 参考](../../bench/fused_ops/correctness.py) 用分片、mean、分轴索引与显式散列写回实现同一公式。它先克隆原池，再只修改命中的槽。所有 Gate、V、FP8 字节和未命中的浮点槽都要精确相同。[测试](../../tests/fused_check.py) 在图捕获后改变输入并污染缓存，确认 replay 真正更新了输出。

```bash
bash scripts/check_gpu.sh fused
mkdir -p runs
run=$(mktemp -d runs/append.XXXXXX)
python3 -B bench/fused_ops/bench.py --out "$run/bench.json"
bash scripts/profile.sh "$run/ncu.csv" append
```

采样固定在 T=16、16/2、D=256、三轴、FP8 页池。计时窗口包括输出分配和一次调用，页池准备与参考计算在外。版本资源及核对入口见[演进记录](../../src/fused_ops/EVOLUTION.md)。

## 把地址与算术分开验

先让 cos=1、sin=0、两个 token 的 slot 对调，核实地址。再用 cos=0、sin=1，列 19 应等于归一化后列 51 的相反数。

对照源码　[FU04 · MRoPE · 第 19 列向谁要数据](fused_ops/FU04.md)
