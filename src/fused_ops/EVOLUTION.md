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

## v1_warp_reg_zero_smem_paged_fp8 · 消除中间张量和跨 warp 交接

[教学拆分](versions/naive_steps/steps.cu) 有 6 或 8 次发射。v0 把它们合成一次，仍需整块做平方和树与跨 warp 旋转。v1 先从一对 NeoX 列反推所有权。D256 时相差 32 列的两项，按每 lane 8 个连续值排列后，局部槽相同，lane 号相差一个 bit。由此确定一头一 warp、相邻列合并装入、局部平方和再做五轮 XOR、旋转之后直接写池的次序。推导和手算见[从原始核开始](../../doc/NAIVE.md)。

1. [参数与地址](versions/v1_warp_reg_zero_smem_paged_fp8/ops.cpp) 对打包张量拆基址，对分离张量保留各自行跨度。v1 的普通入口分配输出后复用预分配入口。负槽不写 K/V，Q 与 Gate 的有效性不依赖槽位。调用方必须保证正向有效槽互不重复。
2. [寄存器路径](versions/v1_warp_reg_zero_smem_paged_fp8/append.cu) 中同一 warp 的所有 lane 处理同一头。每个频率用两位表示源轴，最高位也可用。取表的 lane 提供 cos、sin，伙伴 lane 提供配对值，最后只旋转前 64 列。D128 的伙伴掩码为 8，D256 为 4。参数检查拦截轴号 3。
3. E33 在小 T 的图内观察到通用核相对强融合的差距有限。E34 为对齐的 BF16 Qwen4 保留独立特化，把一对 BF16 配对值和一对表值分别打包传输。投影未对齐、精度不同、无 Gate 或关闭归一化舍入时走通用路径。既要核查地址，也要核查行跨度，只有首行对齐仍可能出错。
4. **对照的边界。** SGLang strong 使用真实融合 Triton，再调用项目的独立追加核。native 使用原生 Gemma RMSNorm 与旋转，后接同一追加核。E35 增加 native32，提前将相同 BF16 表值无损扩展到 FP32。角度值相同，旋转乘积的计算类型可能不同，K 转 FP8 时会暴露舍入差异。门槛仍以 strong 为准。
5. **字节反例。** E40 在 T1024、8/1、FP8 中定位到 v0 和最初教学二分树的一个 K 字节差异。E41 教学版用共享数组显式实现按 8 列分组求和，保留核心教学步骤。v0 冻结，未通过的点保留失败状态。所有输出按同一参考核对，不把超限结果计入加速比。
