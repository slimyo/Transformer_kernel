# 三条优化路线 · 每一次改动留下了什么问题

[入口](START.md) · [方法](DESIGN.md) · [精读目录](coding/README.md) · [证据](EVIDENCE.md)

## 先看迭代关系 · FlashDecoding 为什么这样改

![从 E01 组内重复读取，到 E05 按输入分叉，再到 v0、v1、v2 的分段与取页权衡](images/fd-why.svg)

**横向读改版，纵向读分工。** 上排的 P 是历史 B1、D256、32K 试验，下排的 H 是现代 B4、D128、128K 试验。中间三条线表示 v0 同时保留的能力。开发顺序是 E04 → E05a → E05b1 → E05b，运行时一次调用只按输入选其中一条主核。

| 什么时候要换思路 | 为什么原来的做法不够 | 因此改变什么 |
|---|---|---|
| [E01 → E02](coding/flashdecoding/FD05.md) | 同一组 8 个 Q 头读取相同的 K/V。继续按 Q 头增加块，无法消掉这些重复请求 | 把块的主人换成 KV 头，八个 warp 共用一份 K/V。下一块搬运与当前计算重叠 |
| [E02 → E03](coding/flashdecoding/FD06.md) | 组内复用减少了独立块，点积和归约又存在连续依赖 | 尝试四个独立点积交错、扩大网格。P 组 120.832 → 133.120 μs，暴露了新的取舍 |
| [E03 → E04](coding/flashdecoding/FD07.md) | 四组 K 临时值与 Q、O、分数同时活跃，合并还要等线程 0 算权重 | 随用随解包，把分数交给共享内存，两个 warp 分担段权重。切分也变了，不能把退化全归给寄存器 |
| [E04 → E05a](coding/flashdecoding/FD08.md) | D 从 256 减半，原来每 lane 8 个半精度只剩 4 个 | 每行交给半个 warp，另半个处理另一行。复用同一个归一化尺度后，偶奇分子才能直接相加 |
| [E05a → 新增 E05b1](coding/flashdecoding/FD09.md) | 半 warp 恢复了每人 16 B 的向量宽度，却没有减少长历史的 KV 总字节 | 在允许改变页池精度时用 E4M3，把 H 的逻辑读量从 1 GiB 减至 512 MiB。用组内头补足 MMA 的行，代价是转换与跨 warp 加权 |
| [E05b1 → E05b](coding/flashdecoding/FD10.md) | 选择 MMA 后，整套 Q 和输出累加器长期同时占用寄存器，采样出现大量 local 访问 | 保留跨历史累加的 O，缩短可重读的 Q 的寿命。另在合并核交错读四段以暴露独立加载 |
| [E05b → E05c → E06/v0](coding/flashdecoding/FD11.md) | 单核计时无法说明接入后端的开销，后续重写也需要可重复比较的起点 | 用同一份 CUDA 接入后端，再封存为统一基线。这里变化的是验证范围与版本管理 |
| [v0 → v1](coding/flashdecoding/FD13.md) | 同型共享读冲突多，FP8 多 warp 路径还要先交接局部输出 | D128 窄组用一个 warp 持有一段的所有头，直接写段结果。看完整计时，省下交接后仍有退化 |
| [v1 → v2](coding/flashdecoding/FD14.md) | 单 warp 减少了协作，段内仍重复判页，段长也影响尾波与合并成本 | 固定 S 验证整块寻址，再固定实现扫描 S。两次对照见[现代版本](#三现代版本的同输入对照) |

**如果只改输入**　D128 BF16 继续走 v0 的 E05a 分支。把同一形状的页池换成 FP8，才走 E05b 的分支。缩短历史时，转换和归并的固定成本会更突出。[历史短例](DECODE_RESULTS.md#单算子)中 D256、2048 的同型与 FP8 分别为 18.432 和 24.576 μs。v0 按调用者提供的类型分派，并不会在短序列时自动改变页池精度。

继续看 [FlashAttention](coding/flashattention/FA00.md) · [FlashDecoding](coding/flashdecoding/FD00.md) · [Fused Ops](coding/fused_ops/FU00.md)。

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

**v0 是 E06 封存的基线，已经包含 E04、E05a、E05b 的优化。** 先按时间看 E01–E04，再按页池类型看 v0 继承了哪条分支，最后用相同输入比较 [v0、v1、v2](#三现代版本的同输入对照)。

### 一、从独立读头到组内复用

历史 P 组固定 B1、16/2 头、D256、32K、P16、BF16。这里观察整套配置的 Event 时间，段数随版本变化。[历史原表](DECODE_RESULTS.md#单算子)

![P · 同型 D256 历史 Event，单位 μs](images/fdtime.svg)

| 实现 | 解决的问题 | 仍需付出的成本 |
|---|---|---|
| [原始 E01](coding/flashdecoding/FD04.md) | 已有页表与两阶段归约 | 每个 Q 头独立请求同一 KV，线程 0 串行 |
| [E02](coding/flashdecoding/FD05.md) | 组内共享，双槽预取 | 并行任务下降，长依赖链 |
| [E03](coding/flashdecoding/FD06.md) | 四路交错，底数 2，直接出口 | 临时量变多，分段同步变化，P 实测退化 |
| [E04](coding/flashdecoding/FD07.md) | Packed、共享分数、两 warp 归约 | D128 时整 warp 每人只有 4 列 |

### 二、E05a 和 E05b 在 v0 中怎样共存

![v0 的三条段内计算路径与共用段间归约](images/fd-inheritance.svg)

按输入读这张图。**同一个 D128，换页池类型就会换一套线程分工。** 同型指 Q 和 KV 都为 BF16 或都为 FP16。沿着 [v0 同型入口](../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu#L1427-L1477) 和 [FP8 入口](../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu#L1509-L1560) 对照。

| 历史节点 | 这一版具体改了什么 | 到 v0 时保留在哪里 |
|---|---|---|
| [E04](coding/flashdecoding/FD07.md) | 同型 D256，32 条 lane 协作算一行，每人 8 列。用打包字加载，分数暂存共享内存 | [D256 主核](../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu#L341)，8 warp，每块每轮 16 个位置 |
| [E05a](coding/flashdecoding/FD08.md) | 同型 D128 若仍用整 warp，每人只剩 4 列。改为两个半 warp 分算偶、奇行，每人恢复 8 列，统一分母后用 XOR 16 合并同列分子 | [D128 主核](../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu#L585)，8 warp，每块每轮 32 个位置 |
| [E05b1](coding/flashdecoding/FD09.md) | 增加 E4M3 页池，读取后转 FP16 做 k16 MMA，FP32 累加。一个 warp 同时服务组内最多 8 个头，各 warp 扫不同的历史，先在块内按质量合并 | [FP8 主核](../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu#L894)，D128 用 4 warp 扫 64 个位置，D256 用 2 warp 扫 32 个位置 |
| [E05b](coding/flashdecoding/FD10.md) | FP8 主核将整组常驻的 Q 改为按 k16 步重读，限制展开为 2。共用的 Stage 2 改为每轮交错读取 4 段，余段逐个处理 | [Q 的读取点](../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu#L1106-L1116)和[合并核](../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu#L1376-L1398) |

**容易漏掉的变化**　从 E05a 到 v0，同型 D128 的 Stage 1 仍按半 warp 分工，但多段请求也用上了改过的 Stage 2。E05b1 为合并核加了输出比例，同型传 1，FP8 传 V 的反量化比例。E05b 又把段读取改成四路交错。S=1 直接写出，跳过跨 CTA 的 Stage 2。

**为什么 E05b 要重读 Q？** [历史 F 组 NCU](DECODE_RESULTS.md) 在 B1、D128、128K、FP8 下记录到 E05b1 → E05b 每线程寄存器 168 → 128，local 读/写扇区 1,315,200/24,640 → 0/0。它支持缩短 Q 生存期的设计动机。下面 M3 的 B4 计时使用另一组输入。

**E05b → E05c → E06/v0 没再改 CUDA 运算。** [E05c](../bench/flashdecoding/sglang_backend_v2.py) 增加后端接入和 32 次图循环。[E06/v0](coding/flashdecoding/FD11.md) 整理注释、构建和版本入口。去掉行注释、空行和行尾空白后，[E05b 原件](../tests/fixtures/20261227/src/flashdecoding/flash_decoding_cute.cu)与 [v0](../src/flashdecoding/versions/v0_e06_paged_baseline/flash_decoding_cute.cu) 的 CUDA 代码一致。可在仓库根目录运行 `python3 -B scripts/fd_history.py verify` [核对源码](../scripts/decode_report.py#L18-L32)，这段历史只标接入变化。

### 三、现代版本的同输入对照

固定 [M3 主例 H](M3.md#解码全矩阵)，RTX 5070 Ti，B4、32/4 头、D128、L=131072、P16、M=1。Graph 中重复调用 32 次，取回放时间除以 32，包含扫描和归并。图中两行只换 KV 页池格式。上面的 P 组历史 Event 不参与比较。

![FlashDecoding v0、v1、v2 在 BF16 和 FP8 池上的完整 Graph 时间](images/fd-v012.svg)

| 版本 | BF16 主例的 Stage 1 | 段数 S × 16 个请求头组 | 每线程寄存器 | 每块共享 | 共享读冲突 |
|---|---|---:|---:|---:|---:|
| [v0](coding/flashdecoding/FD12.md) | E05a 同型路径，一个 warp 一个 Q 头 | 13 × 16 = 208 CTA | 80 | 32 KiB | 114398 |
| [v1](coding/flashdecoding/FD13.md) | 同型也走 MMA，一个 warp 处理一段中的 8 个头 | 52 × 16 = 832 CTA | 160 | 8 KiB | 1428 |
| [v2](coding/flashdecoding/FD14.md) | 延续单 warp，整块提前处理页地址，尾块逐行保护，并调整长历史分段预算 | 70 × 16 = 1120 CTA | 182 | 8 KiB | 1442 |

**先解释退化，再解释改善。** [Stage 1 的读冲突](M3.md#资源与核窗口)从 v0 到 v1 下降 98.75%，但 BF16 完整 Graph 多用 60.368 μs。把 CTA 数乘每块 warp 数，会看到扫描网格总 warp 从 1664 变为 832。段数增加还扩大了合并工作区。v2 将网格调至 1120 个 warp，BF16 比 v0 少用 56.192 μs，FP8 比 v0 少用 6.863 μs。仅看这张最终成绩单，无法分开整块访存和切分的贡献。

**为什么先改取页，再把 52 段调到 70 段？** 查 [E47 固定分段与六档扫描](../src/flashdecoding/EVOLUTION.md#m3--同输入复测)。以下每行只比较同一轮、同一种池的 Graph 每次时间。

| 控制变量 | BF16 主例 | FP8 主例 | 能做出的判断 |
|---|---|---|---|
| 固定分段，只改整块取页 | 1416.672 → 1299.536 μs | 665.696 → 663.807 μs | BF16 在这一步已明显改善。只改地址路径对 FP8 帮助较小 |
| 固定新版实现，S 从 52 到 70 | 1297.072 → 1293.984 μs | 661.152 → 652.640 μs | 70 段在这两个点都优于 52，FP8 对这次变化更敏感 |

在 70 个 SM 上给每 SM 预算 16 个 CTA，除以 B×Hkv=16 组，得到 70 段。这个数是 [M3 主机策略](../bench/m3/decode.py#L62-L73)，不代表每 SM 同时驻留 16 块。FP8 图重放中 35 段也测到 652.416 μs，略低于 70 段。选 70 是兼顾两种格式与冷缓存窗口的策略。两轮时间差不能直接相加。

多查询与变长分配另见 [FD15](coding/flashdecoding/FD15.md)。图中 FP8 使用默认路径，[原生 k32 实验](M3.md#原生-fp8-精度对照)未通过原定精度要求。旧 `cute_v2` 指切分策略，现代版本要同时看 [get_ops](../transformer_kernel/__init__.py#L55-L68) 和 [Paged.plan](../bench/m3/decode.py#L57-L78)。[现代教学核](coding/flashdecoding/FD03.md)另列为对拍起点。

## Fused Ops · 先删中间写回，再删跨 warp 共享

![T1 · 8/1 D256 BF16，Graph 每次 μs](images/FU08.svg)

| 实现 | 写者与交接 | 验收问题 |
|---|---|---|
| [独立步骤](coding/fused_ops/FU02.md) | 6 或 8 次发射 | 首次偏差在哪个张量 |
| [v0](coding/fused_ops/FU06.md) | 整块共享归约和旋转输入 | 所有读者是否已离开旧槽 |
| [v1](coding/fused_ops/FU07.md) | 一头一 warp，寄存器配对 | 是否走特化、是否保留舍入与写页 |

默认组合是 FA v2、FD v2、前处理 v1。最后读[联测](INTEGRATION.md)，确认独立调用的优势能否跨过上下游边界。
