# 三条优化路线 · 每一次改动留下了什么问题

[入口](START.md) · [方法](DESIGN.md) · [精读目录](coding/README.md) · [证据](EVIDENCE.md)

读表时先遮住最后两列。尝试只根据当前实现预测下一步要改变哪一张映射，以及将增加什么成本。

## FlashAttention · D64 因果训练与宽头分支

![M2 · 4K 因果 D64 融合前反向，μs](images/fatrain.svg)

| 实现 | 当下的难题 | 决策和留下的成本 |
|---|---|---|
| [DSL](coding/flashattention/FA01.md) | 表达分块和自动求导 | 固定接口，核对反向实现 |
| [v0](coding/flashattention/FA02.md) | 分数矩阵太大 | 输出行常驻，分离版多一次扫描，融合版 dQ 有冲突 |
| [v1](coding/flashattention/FA05.md) | Q 占槽、P 与 dP 重叠 | 共享槽复用、K/V 分开、压窄 P，因果仍有长尾 |
| [v2 配对](coding/flashattention/FA07.md) | 少量重块拖尾 | 首尾配对，多一次归并。大网格不必强行拆 |
| [v2 宽头](coding/flashattention/FA08.md) | GQA、变长、D256 | 直接按 stride 取头，96 KiB 共享限制并发 |

## FlashDecoding · 同一段历史由谁读

![P · 同型 D256 历史 Event，单位 μs](images/fdtime.svg)

| 实现 | 解决的问题 | 仍需付出的成本 |
|---|---|---|
| [原始 E01](coding/flashdecoding/FD04.md) | 已有页表与两阶段归约 | 每个 Q 头独立请求同一 KV，线程 0 串行 |
| [E02](coding/flashdecoding/FD05.md) | 组内共享，双槽预取 | 并行任务下降，长依赖链 |
| [E03](coding/flashdecoding/FD06.md) | 四路交错，底数 2，直接出口 | 临时量变多，分段同步变化，P 实测退化 |
| [E04](coding/flashdecoding/FD07.md) | Packed、共享分数、两 warp 归约 | D128 时整 warp 每人只有 4 列 |
| [E05a](coding/flashdecoding/FD08.md) | 分成两个半 warp | 需要同尺度加分子，读量仍按双字节 |
| [E05b1](coding/flashdecoding/FD09.md) | FP8 KV 与 FP16 MMA | Q 和 O 长期重叠，local 访问明显 |
| [E05b](coding/flashdecoding/FD10.md) | 按需重读 Q | 新增读取，短场景未必抵消转换 |
| [E05c 至 E06](coding/flashdecoding/FD11.md) | 接后端并形成 v0 | 旧 v2 指切分策略 |
| [v1](coding/flashdecoding/FD13.md) | 同型 MMA，主例单 warp | 冲突减少，等待上升，完整窗口退化 |
| [v2](coding/flashdecoding/FD14.md) | 整块特化、分配可变段数 | 原生 k32 实验精度失败，MTP 仍有重复扫描 |

[现代教学核](coding/flashdecoding/FD03.md) 是另一条用于对拍的起点。恢复的是[七份历史源文件](../src/flashdecoding/versions/history/README.md)，E05c 沿用 E05b 的 CUDA。旧成绩按当时的后端解释，现代配置用 [get_ops](../transformer_kernel/__init__.py#L55-L68) 和 [Paged.plan](../bench/m3/decode.py#L57-L78) 共同确认。

## Fused Ops · 先删中间写回，再删跨 warp 共享

![T1 · 8/1 D256 BF16，Graph 每次 μs](images/FU08.svg)

| 实现 | 写者与交接 | 验收问题 |
|---|---|---|
| [独立步骤](coding/fused_ops/FU02.md) | 6 或 8 次发射 | 首次偏差在哪个张量 |
| [v0](coding/fused_ops/FU06.md) | 整块共享归约和旋转输入 | 所有读者是否已离开旧槽 |
| [v1](coding/fused_ops/FU07.md) | 一头一 warp，寄存器配对 | 是否走特化、是否保留舍入与写页 |

默认组合是 FA v2、FD v2、前处理 v1。最后读[联测](INTEGRATION.md)，确认独立调用的优势能否跨过上下游边界。
