# 源码精读 · 三条完整路线

[全书](../START.md) · [版本与证据](../ROADMAP.md) · [概念地图](../study/README.md)

每篇开头先看做决策所需的数据，合上代码手算一次。片段下方解释本段的所有权变化。页尾答案可折叠。

- [FlashAttention · 10 篇](flashattention/README.md)　从固定输出行到拆分重块，始终对照同一个 C 槽。
- [FlashDecoding · 17 篇](flashdecoding/README.md)　读一条 K 如何被复用，再数每次归并必须传递的数据。
- [Fused Ops · 9 篇](fused_ops/README.md)　消掉内部读写前，先标出所有对外可见的输出。

## 按实现精读

三条路线共 36 篇。下面按实现列出 21 篇长篇，沿用原页面地址。其余 15 篇保留为路线图、DSL 快读、概念短课和评测入口。[按实现文件反查](#按实现文件反查)可以从某个头文件直接找到讲解。

**第一遍读取舍。** 先看每条路线的 00 篇和长篇开头的证据。写下这次要消掉的读写、等待或重复工作，以及可能增加的成本。先说出基准形状和测量范围，再谈收益。

**第二遍读代码。** 先手算一个元素，再看真实代码。把线程局部槽、共享地址和全局地址分别写在三列里。遇到 `partition` 先问谁接手，遇到 `make_tensor` 先看是否有新存储，遇到同步先找最迟读者。对寄存器不熟，先补 [逻辑槽与物理分配](../study/S12.md)、[存活范围](../study/S15.md) 和 [栈与溢出](../study/S16.md)。

**第三遍反证。** 每篇有一段可复制到 Python 运行的白板实验，仅用标准库。先改错一个下标、掩码或权重，再看哪条断言能抓住它。白板实验验证映射和数值关系。检查实际分区、发射与采样请走 [构建与验证](../BUILD.md) 和 [测量记录](../EVIDENCE.md)。面试时任选一篇，先遮住答案讲九十秒，再从追问中选三道，最后解释一个反例。

### FlashAttention

[迭代图](flashattention/FA00.md) → [DSL 快读](flashattention/FA01.md) → [四个 warp 的几何](flashattention/FA02.md)。主线从 v0 前向和反向开始，经过 v1 流水，再分成 D64 训练调度和宽头推理两条线。最后用 [FA09](flashattention/FA09.md) 区分两种测量。

| 编号 | 源码走读 | 白板实验 | 全文字符 | 讲解汉字 | 源码段 |
| --- | --- | --- | --- | --- | --- |
| FA-A01 | [FA03 · v0 前向与 C→A](flashattention/FA03.md) | 两份坐标能否原地相接 | 36966 | 7063 | 27 |
| FA-A02 | [FA04 · v0 反向与融合梯度](flashattention/FA04.md) | 只改变一条分数，用有限差分检查 dS | 29269 | 6759 | 18 |
| FA-A03 | [FA05 · v1 前向流水](flashattention/FA05.md) | 用队列证明 wait 的最小保证 | 28778 | 6889 | 19 |
| FA-A04 | [FA06 · v1 反向与 TMA](flashattention/FA06.md) | 让旧相位在第三次事务中暴露 | 31285 | 5805 | 14 |
| FA-A05 | [FA07 · v2 因果配对与归并](flashattention/FA07.md) | 穷举三角形的每个格子 | 57075 | 15360 | 26 |
| FA-A06 | [FA08 · v2 宽头与变长 GQA](flashattention/FA08.md) | 在拼接批次中检查负的因果边界 | 30508 | 5841 | 14 |

### FlashDecoding

[迭代图](flashdecoding/FD00.md) → [段间合并](flashdecoding/FD01.md) → [分页](flashdecoding/FD02.md)。教学实现用于分步对拍，历史线从 E01 开始。在 E05b 与 v0 之间插读 [FD11 · E05c 后端接入与 E06 归档](flashdecoding/FD11.md)，分开看实现、适配和版本命名。最后去 [FD16](flashdecoding/FD16.md) 检查强基线。

| 编号 | 源码走读 | 白板实验 | 全文字符 | 讲解汉字 | 源码段 |
| --- | --- | --- | --- | --- | --- |
| FD-B01 | [FD03 · 教学双阶段](flashdecoding/FD03.md) | 用十七个位置揭穿错误平均 | 29886 | 7241 | 13 |
| FD-B02 | [FD04 · E01 每个查询头独立取页](flashdecoding/FD04.md) | 一列分别交给三个人 | 29736 | 6436 | 11 |
| FD-B03 | [FD05 · E02 共享 KV 与双槽](flashdecoding/FD05.md) | 拿掉没有查询头的 warp 会丢多少列 | 29374 | 6230 | 12 |
| FD-B04 | [FD06 · E03 四路点积](flashdecoding/FD06.md) | 分离切分策略和指令级并行 | 29331 | 6562 | 13 |
| FD-B05 | [FD07 · E04 成对解包与并行归并](flashdecoding/FD07.md) | 用两级归约代替串行权重循环 | 27512 | 6075 | 13 |
| FD-B06 | [FD08 · E05a 半 warp](flashdecoding/FD08.md) | 让半个 warp 在最后一对只遇到无效行 | 32774 | 6659 | 14 |
| FD-B07 | [FD09 · E05b1 常驻 Q 与 FP8 池](flashdecoding/FD09.md) | 给一条 lane 的四种身份编号 | 37933 | 7018 | 18 |
| FD-B08 | [FD10 · E05b 按步重读 Q](flashdecoding/FD10.md) | 同时检查重读 Q 和归并余段 | 29580 | 6730 | 13 |
| FD-B09 | [FD12 · E06 / v0 三条路径](flashdecoding/FD12.md) | 输入不改长度，只换计算几何 | 35493 | 6657 | 15 |
| FD-B10 | [FD13 · v1 单 warp 与多 warp](flashdecoding/FD13.md) | 将 bank 证明限制到一条标量写指令 | 28377 | 6298 | 12 |
| FD-B11 | [FD14 · v2 整块寻址与原生精度实验](flashdecoding/FD14.md) | 整块能提前到哪里 | 28158 | 6215 | 15 |
| FD-B12 | [FD15 · v2 变长调度与 MTP](flashdecoding/FD15.md) | 同时验证两次调度和每行上界 | 29186 | 6790 | 15 |

### Fused Ops

[迭代图](fused_ops/FU00.md) → [投影](fused_ops/FU01.md) → 拆分版。遇到归一化、旋转与物理槽，分别回查 [FU03](fused_ops/FU03.md)、[FU04](fused_ops/FU04.md)、[FU05](fused_ops/FU05.md)。对比两代融合核后，到 [FU08](fused_ops/FU08.md) 核实参考路径是否包含最终写页。

| 编号 | 源码走读 | 白板实验 | 全文字符 | 讲解汉字 | 源码段 |
| --- | --- | --- | --- | --- | --- |
| FU-C01 | [FU02 · 拆分版六或八次发射](fused_ops/FU02.md) | 用两种次序做中间值探针 | 27779 | 6150 | 10 |
| FU-C02 | [FU06 · v0 共享归约与旋转](fused_ops/FU06.md) | 谁最后读取了 row 零 | 27826 | 6083 | 10 |
| FU-C03 | [FU07 · v1 通用核与对齐特化](fused_ops/FU07.md) | 把广播源与配对源分开穷举 | 29553 | 5856 | 15 |

全文按 UTF-8 解码后的字符计，讲解汉字只统计围栏代码之外的汉字。源码段只计附行号、能和仓库文件逐行比对的摘录。运行 [离线检查](../../tests/offline.py) 可复核分篇和统计。

## 按实现文件反查

下表列出版本代码和接口。历史 E05b 另存原始快照。大型文件按职责拆读，未变的公共路径只讲一次。

| 实现 | 从哪里切入 |
|---|---|
| [flash_attn_naive.py](../../src/flashattention/dsl/flash_attn_naive.py) · [flash_attn_bwd.py](../../src/flashattention/dsl/flash_attn_bwd.py) · [flash_attn_autograd.py](../../src/flashattention/dsl/flash_attn_autograd.py) | [FA01 DSL 快读 · 只带走三个对应关系](flashattention/FA01.md) |
| [flash_cute.py](../../src/flashattention/versions/v0_e06_baseline/flash_cute.py) · [tiles.cuh](../../src/flashattention/versions/v0_e06_baseline/tiles.cuh) · [ops.cpp](../../src/flashattention/ops.cpp) | [FA02 v0 · 从一条指令反推 64×64](flashattention/FA02.md) |
| [forward.cu](../../src/flashattention/versions/v0_e06_baseline/forward.cu) | [FA03 v0 Forward · 盯住一条跨边界的查询](flashattention/FA03.md) |
| [backward.cu](../../src/flashattention/versions/v0_e06_baseline/backward.cu) | [FA04 v0 Backward · 梯度该落在哪个块](flashattention/FA04.md) |
| [api.cuh](../../src/flashattention/versions/v1_kv_pipe_reg_diet/api.cuh) · [forward.cu](../../src/flashattention/versions/v1_kv_pipe_reg_diet/forward.cu) · [pipe.cuh](../../src/flashattention/versions/v1_kv_pipe_reg_diet/pipe.cuh) | [FA05 v1 · 为什么能少留一块 Q](flashattention/FA05.md) |
| [grad.cuh](../../src/flashattention/versions/v1_kv_pipe_reg_diet/grad.cuh) · [backward.cu](../../src/flashattention/versions/v1_kv_pipe_reg_diet/backward.cu) · [dq_transfer.cuh](../../src/flashattention/versions/v1_kv_pipe_reg_diet/dq_transfer.cuh) | [FA06 v1 · 释放 dP 的空间，追到等待指令](flashattention/FA06.md) |
| [schedule.cuh](../../src/flashattention/versions/v2_causal_sched_gqa_d256/schedule.cuh) · [forward.cu](../../src/flashattention/versions/v2_causal_sched_gqa_d256/forward.cu) · [backward.cu](../../src/flashattention/versions/v2_causal_sched_gqa_d256/backward.cu) | [FA07 v2 · 用六个任务分一对轻重块](flashattention/FA07.md) |
| [prefill.cu](../../src/flashattention/versions/v2_causal_sched_gqa_d256/prefill.cu) · [layout.cuh](../../src/flashattention/versions/v2_causal_sched_gqa_d256/layout.cuh) · [wide.cuh](../../src/flashattention/versions/v2_causal_sched_gqa_d256/wide.cuh) | [FA08 v2 Wide · D256 的代价藏在哪一维](flashattention/FA08.md) |
| [version_ops.cpp](../../src/flashattention/version_ops.cpp) · [attention_m2.py](../../tests/attention_m2.py) | [FA09 训练与 Prefill 要读两张成绩单](flashattention/FA09.md) |
| [fd_history.py](../../scripts/fd_history.py) | [FD00 从一个查询头到一组头，再把历史拆开](flashdecoding/FD00.md) |
| [decode.cu](../../src/flashdecoding/versions/naive_e01/decode.cu) · [layout.cuh](../../src/flashdecoding/versions/naive_e01/layout.cuh) | [FD03 用最少的机制写一份可对拍的解码](flashdecoding/FD03.md) |
| [e01.cu](../../src/flashdecoding/versions/history/e01.cu) | [FD04 E01 · 用一个头观察最早的并行边界](flashdecoding/FD04.md) |
| [e02.cu](../../src/flashdecoding/versions/history/e02.cu) | [FD05 E02 · 把共享 KV 的头放进同一块](flashdecoding/FD05.md) |
| [e03.cu](../../src/flashdecoding/versions/history/e03.cu) | [FD06 E03 · 让四个点积交错为什么还会慢](flashdecoding/FD06.md) |
| [e04.cu](../../src/flashdecoding/versions/history/e04.cu) | [FD07 E04 · 缩短临时量寿命，两个 warp 合并权重](flashdecoding/FD07.md) |
| [e05a.cu](../../src/flashdecoding/versions/history/e05a.cu) | [FD08 E05a · D128 为什么拆成两个半 warp](flashdecoding/FD08.md) |
| [e05b1.cu](../../src/flashdecoding/versions/history/e05b1.cu) | [FD09 E05b1 · 用头和位置填满矩阵](flashdecoding/FD09.md) |
| [flash_decoding_cute.cu](../../tests/fixtures/20261227/src/flashdecoding/flash_decoding_cute.cu) | [FD10 E05b · 给 Q 重新加载的机会](flashdecoding/FD10.md) |
| [sglang_backend_v2.py](../../bench/flashdecoding/sglang_backend_v2.py) · [setup.py](../../src/flashdecoding/versions/v0_e06_paged_baseline/setup.py) | [FD11 E05c → E06 · 先确定到底换了什么](flashdecoding/FD11.md) |
| [flash_decoding_cute.cu](../../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu) | [FD12 v0 · 从公开入口追到三个主核](flashdecoding/FD12.md) |
| [api.cuh](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/api.cuh) · [decode.cu](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/decode.cu) · [tiles.cuh](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/tiles.cuh) · [scan.cuh](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/scan.cuh) · [online.cuh](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/online.cuh) | [FD13 v1 · 单 warp 如何负责八个查询头](flashdecoding/FD13.md) |
| [native.cuh](../../src/flashdecoding/versions/v2_sm120_fp8_tc_mtp_varlen/native.cuh) · [dispatch.cu](../../src/flashdecoding/versions/v2_sm120_fp8_tc_mtp_varlen/dispatch.cu) | [FD14 v2 · 先提取整块，再判断是否值得改精度](flashdecoding/FD14.md) |
| [merge.cu](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/merge.cu) · [schedule.cuh](../../src/flashdecoding/versions/v2_sm120_fp8_tc_mtp_varlen/schedule.cuh) | [FD15 变长与 MTP · 两次启动怎样找到同一段](flashdecoding/FD15.md) |
| [decode.py](../../bench/m3/decode.py) · [splits.py](../../bench/m3/splits.py) · [run.py](../../bench/m3/run.py) | [FD16 把 XQA、TC 和自己的实现放到同一张表](flashdecoding/FD16.md) |
| [params.cuh](../../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/params.cuh) | [FU01 从投影 stride 还原 Q 与 Gate](fused_ops/FU01.md) |
| [steps.cu](../../src/fused_ops/versions/naive_steps/steps.cu) | [FU02 拆开六个小核，先做一份可检查的答案](fused_ops/FU02.md) |
| [append.cu](../../src/fused_ops/versions/v0_block_smem_naive_fused/append.cu) | [FU06 v0 · 用共享行替代全局中间张量](fused_ops/FU06.md) |
| [ops.cpp](../../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/ops.cpp) · [append.cu](../../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu) | [FU07 v1 · 让一整个头留在一个 warp](fused_ops/FU07.md) |
| [prep.py](../../bench/m3/prep.py) · [m3_check.py](../../tests/m3_check.py) | [FU08 用同一份输出合同核对强基线](fused_ops/FU08.md) |

## 从 Python 到真正的 kernel

1. [get_ops](../../transformer_kernel/__init__.py#L55-L68) 把版本字符串变成一组句柄。先读 _bind 的最后两项，v1 和 v2 共用前处理实现。
2. [解码注册](../../src/flashdecoding/paged_ops.cpp#L21-L60) 核对形状、连续性、指针对齐及工作区。现代入口的 S 上限与历史 v0 不同。Meta 路径只检查形状，实际提交沿当前流进入 run_v1 或 run_v2。
3. [v1 选择器](../../src/flashdecoding/versions/v1_conflict_free_bf16_tc/decode.cu#L6-L17) 先看 group×M，再看 D 和池类型。D128 窄行用一个 warp，宽行用四个，D256 在这里用两个。v2 的 policy 再决定是否走实验路径。
4. [前向选择器](../../src/flashattention/version_ops.cpp#L49-L63) 判断能否使用额外工作区分段。[融合注册](../../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/ops.cpp#L153-L173) 同时提供分配输出和复用输出的接口。

## 原有八篇按问题查找

- [第 1 章 一行注意力为什么可以分段计算（源码走读）](C01_online.md)
- [第 2 章 让一个线程块算完 64 行注意力（源码走读）](C02_forward.md)
- [第 3 章 不保存概率矩阵，反向如何求梯度（源码走读）](C03_backward.md)
- [第 4 章 一个新 token 如何读遍分页 KV（源码走读）](C04_decode.md)
- [第 5 章 跟着线程 179 看 D128 特化（源码走读）](C05_d128.md)
- [第 6 章 FP8 KV 如何走上 Tensor Core（源码走读）](C06_fp8.md)
- [第 7 章　从分离小核走到单 warp 写页](C07_fusion.md)
- [第 8 章 如何证明一次优化有效（源码走读）](C08_bench.md)
