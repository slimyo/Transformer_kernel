# 第 7 章　逐步核对融合前处理 v0

[学习目录](../START.md) · [原理](../study/S07_fusion.md) · [下一章](C08_bench.md)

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
