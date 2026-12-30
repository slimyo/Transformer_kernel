# 从输出反推 GPU 注意力核

面试官给出两个形状。一个是 70 行查询看 130 个键，另一个是 4 个请求各生成一个 token，32 个查询头共享 4 个 KV 头，历史长 128K。你会先把哪一维分给 CTA？如果这一步换了，后面的寄存器、同步与归约要跟着怎么换？

[顶层设计方法](DESIGN.md)　·　[FlashDecoding 优化推演](DECODE_OPT.md)　·　[交互式寄存器排布](layout.html)　·　[面试白板题](INTERVIEW.md)　·　[构建与验证](BUILD.md)

![从一个具体查询头追到输出](images/path.svg)

**第一次读 FlashDecoding**　打开 [E01 到 E06 实验课](../src/flashdecoding/versions/history/README.md)，依次回答三个问题。E01 和 E02 的同一个 K 元素由谁搬、谁读？E03 的 64 B 栈帧能否证明有 spill？E05a 同一行的两个半 warp 可以直接加分子，E05b 的不同 warp 为何要加权？

推理主线从 [原始核白板推导](NAIVE.md) 开始。先追踪物理页 7 上的一列，再对照 [分段与草稿验证](../src/flashdecoding/EVOLUTION.md) 和 [寄存器旋转与写页](../src/fused_ops/EVOLUTION.md)。用 [M3 同输入实测](M3.md) 检查每个推断，区分页池格式、MMA 精度和计时窗口。

训练主线先读 [v0 到 v2 的设计与反例](../src/flashattention/EVOLUTION.md)，再从 [同一批输入的实测](M2.md) 核对收益。后续章节中链接到顶层 forward.cu、backward.cu 的逐行走读保留 v0，用来对照新版的分工与同步变化。

## 先试着交出三幅图

1. **工作划分图**。在纸上画 Q 行和 KV 列。圈出一个 CTA 最后写的元素。两个圈如果重叠，写出归并公式或同步方式。
2. **布局图**。挑一个元素，写出它的物理偏移、拷贝线程、运算线程和落在寄存器的槽号。三次分配可以不同。
3. **生存期图**。标出每块共享内存的最后一次读和下一次写。给每个长寿命寄存器写一句“为什么必须留到这里”。

时间紧就按 [设计](DESIGN.md) → [解码](DECODE_OPT.md) → [面试](INTERVIEW.md) 读。准备改代码时先跑 `bash scripts/offline.sh`，设置好 `CUTLASS_INC` 后运行 `bash scripts/check_layout.sh`，再按下表找具体实现。

## 从算子走到 Qwen4

先用 [三栈与整模表](M4.md) 确定要解释的差异。回到 [第七章](study/S07_fusion.md) 画 rank 0 的一行交错投影，在 [第四章](study/S04_decode.md) 标出新槽和历史段，最后沿 [第八章代码](coding/C08_bench.md) 找到计时的起止位置。只看 10 层局部投影会漏掉通信和 30 层 GDN。要解释整模毫秒数，请把页表适配、调度器与稀疏语义也列在白板上。

## 八章，两种读法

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
