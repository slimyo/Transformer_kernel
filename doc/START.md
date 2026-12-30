# 从一行输出推到一条 GPU 指令

在纸上写出 O[i,d]，接着问三个问题。**谁能独自写完它？哪些值必须活到最后？一旦换了写者，怎样证明付出的通信值得？** 用这三个问题贯穿训练、解码和写页。

![从一个输出坐标开始，带着证据回到设计](images/course.svg)

## 推荐路线

1. [顶层设计](DESIGN.md) → [三条优化路线](ROADMAP.md)。先给每次改动画一张工作划分图。
2. [寄存器一](study/S12.md) → [六](study/S17.md)。边读边做 [8 个编译实验](lab/README.md)，把逻辑槽、机器操作数和资源计数分清。
3. [全部概念课](study/README.md) 按需读。查 [GPU](study/S09.md)、[CUDA API](study/S10.md)、[CuTe](study/S11.md) 或 [符号](GLOSSARY.md)。
4. [源码目录与文件反查](coding/README.md)。每条线先读 00，再带着主例复算关键坐标。
5. [性能证据](EVIDENCE.md) → [Qwen4 联测](INTEGRATION.md) → [白板问答](INTERVIEW.md)。用一个失败实验检查自己的解释。

| 读哪条线 | 先在纸上算 | 最后应能解释 |
|---|---|---|
| [FlashAttention · 10 篇](coding/flashattention/README.md) | D64，lane 11 的第 23 槽 | C→A、异步交接、64 步重块怎样拆成 5 份 |
| [FlashDecoding · 17 篇](coding/flashdecoding/README.md) | H 主例中位置 10119、头 21、列 24 | E01 以来谁在读 K，为什么冲突少了仍可能更慢 |
| [Fused Ops · 9 篇](coding/fused_ops/README.md) | D256 的列 19、51 | 同一对列如何从跨 warp 共享变成寄存器交换 |

本地打开 [布局实验](layout.html) 操作控件。GitHub 直接显示的是 HTML 源文。只想复习解码，可沿 [教学原始核](NAIVE.md) → [历史源码校验](../src/flashdecoding/versions/history/README.md) → [分段推导](DECODE_OPT.md) → [FD13](coding/flashdecoding/FD13.md) 阅读。

## 从三个断点进入源码

[21 篇实现精读与白板实验](coding/README.md#按实现精读) 保留在原有的 36 篇路线内。第一次读先各选一篇，查清同一个数在上一条和下一条指令间交给了谁。

- [FA03 · 一条 lane 的第 23 槽](coding/flashattention/FA03.md) 先反查概率坐标，再推回下一次乘法的 A 操作数。
- [FD03 · 同一列的三个写者与读者](coding/flashdecoding/FD03.md) 先按最简单的双阶段实现定位数值边界，再从 [历史 E01](coding/flashdecoding/FD04.md) 重走演进。
- [FU02 · 归一化到写页](coding/fused_ops/FU02.md) 先留住中间值，沿同一对旋转列走到 [v0](coding/fused_ops/FU06.md) 与 [v1](coding/fused_ops/FU07.md)。

## 今天只做一件事

- **准备改源码**　先看[构建、版本及接口](BUILD.md)，工作目录取仓库根。`bash scripts/offline.sh` 核对文档和归档。需要设备的命令另行运行。
- **准备面试**　用 [FD06](coding/flashdecoding/FD06.md) 的反例讲一次退化。再翻 [S20](study/S20.md) 区分证据和猜想。
- **核对数字**　直接找[证据索引](EVIDENCE.md)。历史、M1–M4 有不同编译和计时条件，同一形状也不代表同一轮。

## 先试着交出三幅图

1. **工作划分图**。在纸上画 Q 行和 KV 列。圈出一个 CTA 最后写的元素。两个圈如果重叠，写出归并公式或同步方式。
2. **布局图**。挑一个元素，写出它的物理偏移、拷贝线程、运算线程和落在寄存器的槽号。三次分配可以不同。
3. **生存期图**。标出每块共享内存的最后一次读和下一次写。给每个长寿命寄存器写一句“为什么必须留到这里”。

## 从算子走到 Qwen4

按 [单层 → 十层 → TP2](INTEGRATION.md) 逐层扩大计时窗。先写清每层增加了哪些投影、门控、页表和调度，再解释速度差异。

## 八章，两种读法

以下是按问题查找的原八组实验，按版本精读请用[新目录](coding/README.md)。

| 先推导 | 再跟源码 | 合上文档后应能做到 |
|---|---|---|
| [01 分段注意力](study/S01_online.md) | [延迟求和与两次归一化](coding/C01_online.md) | 用两段反例证明直接平均为何错 |
| [02 前向布局](study/S02_forward.md) | [从 DSL 到 CuTe C++](coding/C02_forward.md) | 写出 C→A 的坐标恒等式，手算第 64 行 |
| [03 梯度的归属](study/S03_backward.md) | [分离与融合反向](coding/C03_backward.md) | 解释 dSᵀ 何时需要共享交换，何时需要原子加 |
| [04 分页与切分](study/S04_decode.md) | [plan、页表与 launch](coding/C04_decode.md) | 算出位置 10119 的地址、段号和工作区大小 |
| [05 从半 warp 到单 warp MMA](study/S05_d128.md) | [115、179、163 的交接](coding/C05_d128.md) | 分别画出搬运、点积、保管分数、写回的线程分配 |
| [06 E4M3 与 MMA](study/S06_fp8.md) | [从两个字节到 float4](coding/C06_fp8.md) | 解释 K/V 缩放点，给出两级合并的必要条件 |
| [07 注意力前处理](study/S07_fusion.md) | [Q/Gate、旋转与 KV 写页](coding/C07_fusion.md) | 推导归一化、旋转和物理槽地址 |
| [08 验证与计时](study/S08_bench.md) | [原始样本和 NCU](coding/C08_bench.md) | 指出能支持结论的数据及不能归因的差异 |

## 复测该看哪一行

| 想验证的判断 | 该对哪份数据 | 最常见的误读 |
|---|---|---|
| D64 短序列如何缩短尾波 | [M2](M2.md) 看版本消融，再查 [M4](M4.md) 的 4K 单头前反向 | 用前向的 56.896 μs 去比完整训练 |
| 128K 解码怎样增加并行 | [M3](M3.md#解码全矩阵) 同时查 BF16、FP8 和 XQA，回到 [分段规划](../bench/m3/decode.py) | 把 1120 个已发射 CTA 当作同时驻留 |
| 写页是否值得融合 | [M3](M3.md#前处理全矩阵) 固定 T、头数和缓存格式 | 只计外部实现的旋转，漏掉追加 KV |
| 算子快多少能传到模型 | [M4](M4.md) 依次查十层和整模，同看首 ID 与全串 | 把 TP2 的 rank 0 本地分片视作双卡端到端结果 |

**练习路线**　先在 [CUDA 题单](../practice/README.md) 的 05、07、08 题写出标量版本，再把第 04 章的位置 10119 代入[布局实验](layout.html)第 06 节。固定逻辑页，切换三种调度。说清为何地址相同而段号变化，最后回到 [白板题](INTERVIEW.md) 解释一次退化。

**读历史数据**　[早期训练消融](FLASH_RESULTS.md)、[解码主例](DECODE_FOCUS.md)、[历史矩阵](DECODE_RESULTS.md)、[E06](VALIDATION.md) 和 [M1](M1.md) 记录各自的源码与环境。旧计时里的 `cute_v2` 仍走 v0 核。今天用 [版本选择表](BUILD.md) 区分注册入口和基准里的切分参数。
