# Qwen4 注意力前处理演进

## v0_block_smem_naive_fused · M1 起点

[CUDA 源码](versions/v0_block_smem_naive_fused/append.cu) · [FP32 对拍](../../records/fused_ops/v0_block_smem_naive_fused/correctness.json) · [事件](../../records/fused_ops/v0_block_smem_naive_fused/bench.json) · [NCU](../../records/fused_ops/v0_block_smem_naive_fused/ncu.csv) · [ptxas](../../records/fused_ops/v0_block_smem_naive_fused/ptxas.log)

**线程与生命周期**　每头一块，D 列各交给一个线程。平方和树占 D 个 FP32 槽。所有线程读取分母后，前 64 个槽改存旋转输入。Gate 和 V 直通，K 与 Q 先归一化，按选项舍入，前 32 对列跨 warp 配对，K/V 根据物理槽写池。负槽跳过页池写入，调用方保证有效槽唯一。

**瓶颈与边界**　D256 需要八级块内归约，屏障和跨 warp 交接是可检查的开销。采样没有显示共享 bank 冲突或 local 流量。long scoreboard 比例不能单独证明访存是唯一瓶颈。动态共享为 0。spill 为读 / 写字节，local 为扇区，bank 为冲突数。FP8 的池写入字节更少，T=1024 时却未缩短两组窗口，保留该反例。

**证据范围**　输入 BF16、三轴、带 Gate，D256，NCU 为 T=16、16/2、FP8。下表包含输出分配，未清 L2。v0 是首个完整前处理核，没有上一版同口径对照，未评估相对外部实现的加速。

### 实测 · [统一报告](../../doc/M1.md)

| Q/KV 头 | T | BF16 池 μs | E4M3 池 μs |
|---|---:|---:|---:|
| 8/1 | 1 | 21.296 | 21.712 |
| 8/1 | 16 | 21.392 | 21.152 |
| 8/1 | 128 | 20.864 | 21.152 |
| 8/1 | 1024 | 45.120 | 45.264 |
| 16/2 | 1 | 21.440 | 21.328 |
| 16/2 | 16 | 21.264 | 21.040 |
| 16/2 | 128 | 21.504 | 21.760 |
| 16/2 | 1024 | 76.336 | 76.720 |

| 入口 | CTA | 寄存器 | 共享 B | spill | local | bank | 等待 % | DRAM B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 前处理 | 320 | 28 | 1024 | 0 / 0 | 0 / 0 | 0 / 0 | 45.81 | 316928 |
