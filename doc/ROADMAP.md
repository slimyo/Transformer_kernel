# 三条优化路线 · 每一次改动留下了什么问题

[入口](START.md) · [方法](DESIGN.md) · [精读目录](coding/README.md) · [证据](EVIDENCE.md)

**直接看迭代图**　[FlashAttention](#flashattention--d64-因果训练与宽头分支) · [FlashDecoding](#先看迭代关系--flashdecoding-为什么这样改) · [Fused Ops](#fused-ops--先删中间写回再删跨-warp-共享)

[按实现进入 21 篇长篇](coding/README.md#按实现精读)。看图时给每条边写一个可证伪的预测。比如将一个线程块缩到一个 warp 后共享访问可能改善，但总段数增加，归并开销也会改变。到 [FD13](coding/flashdecoding/FD13.md) 查实际反例，在 [FD14](coding/flashdecoding/FD14.md) 看如何分两轮固定变量。

## FlashAttention · D64 因果训练与宽头分支

![FlashAttention 从 v0 到 v1 分开安排前反向，在 v2 按输入选择配对、复用 v1 或 GQA 前向](images/fa-why.svg)

**先问一行输出归谁，再问最慢的块要扫多久。** 上半图的两列是同一版的前向和反向。下半图的三列是 v2 可以选择的不同实现。读 [DSL](coding/flashattention/FA01.md) 时只需对齐输入布局、输出和反向保存量，接着从 [C++ v0](coding/flashattention/FA02.md) 开始跟踪一行。

| 什么时候要换思路 | 为什么原来的做法不够 | 因此改变什么 |
|---|---|---|
| [v0 → v1 前向 E08](coding/flashattention/FA05.md) | Q 已经进了寄存器，原共享槽仍被占用。算 QKᵀ 只需要 K，成组等待却连 V 也一起等 | 把 Q 的旧槽交给 K，将 K、V 分组提交。四槽各占 `64×64×2 B`，合计 32 KiB。读完旧槽的线程必须先汇合，才允许覆盖 |
| [v0 反向](coding/flashattention/FA04.md) → [v1 E09](coding/flashattention/FA06.md) | 算 dV 用完 P，后面算 `dS=P⊙(dP−δ)` 还需要 P。直接保留两份 FP32 片段会挤占寄存器 | 每个线程把 32 个 P 打包成 16 个 BF16 数对，空出的 FP32 片段改算 dP。融合反向省去重复扫描，代价是多个块向同一 dQ 做原子加 |
| [v1 → v2 配对 E10](coding/flashattention/FA07.md) | 因果方阵首行块只扫 1 块 K，末行块要扫全部。即使先发重块，一个 CTA 仍独自承担最长扫描 | 把工作量互补的两块配成一对，前向分 6 个 CTA，反向分 4 个。前向用各段分母的占比加权合并 O，反向用全局统计量，分段梯度直接求和 |
| [v2 增加宽头前向 E11–E14](coding/flashattention/FA08.md) | D256 时仅 O 就有 `64×256/128=128` 个 FP32 值要由每个线程长期持有。沿用 D64 的 Q 常驻方案还要多占 64 个寄存器 | Q 留在共享内存，K/V 各用两个槽。限制外层展开，sm_120 每次取 64 列。sm_80/89 收窄到 32 列，只有[编译证据](../src/flashattention/EVOLUTION.md#d256-编译反例) |

**换一个 N，v2 还走同一条路吗？** 先看[入口](../src/flashattention/version_ops.cpp#L49-L62)，再看 [paired](../src/flashattention/versions/v2_causal_sched_gqa_d256/schedule.cuh#L36-L39)。在三维 BF16 D64 训练入口，只有因果方阵、N 能被 64 整除、`n=N/64≥6` 且 `B×n≤2×SM 数` 才启用配对。B 已合并批与头。以下固定 B1、70 个 SM，比较 [M2 的融合前反向](M2.md#d64-前反向)。

| 输入 | 代入条件后执行什么 | v1 → v2，μs |
|---|---|---:|
| 1K 因果 | 16 个行块，命中配对。短扫描省下的时间未抵消额外开销 | 146.912 → 156.352 |
| 4K 因果 | 64 个行块。最重一对前向分成 `(12+13+13+13+13) + 1` 步，32 对共发 192 个 CTA | 273.952 → 205.344 |
| 4K 非因果 | 64 个行块等长，沿用 v1 | 280.384 → 280.336 |
| 32K 因果 | 512 个行块超过 140，沿用 v1 | 5795.696 → 5799.008 |

![M2 · 4K 因果 D64 融合前反向，μs](images/fatrain.svg)

**如何检查解释是否成立？** [4K 分离路线的 NCU](M2.md#4k-ncu-与编译记录) 显示前向主核从 64 变为 192 个 CTA，活跃 warp 比例从 8.32% 到 17.58%，另有 1024 个 CTA 合并 O。要判断拆段是否值得，仍要看包含归并的完整时间。

另一个反例来自 [dQ 等待实验](../src/flashattention/EVOLUTION.md#dq-等待实验)。E18 复测到 E19，v1 改由单线程轮询 TMA 相位后，long scoreboard 从 4.97% 降至 1.70%，屏障等待却从 2.18% 升至 7.15%。这次 profiler 中 dQ 从 105.440 增至 108.544 μs。只追一项等待比例，会漏掉其他 warp 在哪里等。回到 [FA00](coding/flashattention/FA00.md) 沿调用方读代码。

## 先看迭代关系 · FlashDecoding 为什么这样改

![从 E01 组内重复读取，到 E05 按输入分叉，再到 v0、v1、v2 的分段与取页权衡](images/fd-why.svg)

**横向读改版，纵向读分工。** 上排的 P 是历史 B1、D256、32K 试验，下排的 H 是现代 B4、D128、128K 试验。中间三条线表示 v0 同时保留的能力。开发顺序是 E04 → E05a → E05b1 → E05b，运行时一次调用只按输入选其中一条主核。可从 [FD00](coding/flashdecoding/FD00.md) 开始逐版走读。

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

![融合算子从教学拆分到 v0 块内融合与 v1 单 warp 分工，通用与特化并存，E49 提前读 K 的实验在 E52 撤回](images/fu-why.svg)

**先追一对旋转列，再看整个头。** 图首的[教学拆分](coding/fused_ops/FU02.md)是后来补写的对拍实现。正式版本从 v0 开始，演进到 v1。图中 E33、E34、E49、E52 是实验编号。一次调用在 v1 的两条路径中选一条。

| 什么时候要换思路 | 为什么原来的做法不够 | 因此改变什么 |
|---|---|---|
| [独立步骤](coding/fused_ops/FU02.md) → [v0 块内融合](coding/fused_ops/FU06.md) | 拆头、Q/K 各做一次归一化和旋转、最后写页，共 6 次发射。FP8 还要分别量化 K、V。仅一行 D256 的 FP32 归一化 K 就要写出 1 KiB，再读回 1 KiB | 一个 CTA 接管一个 token 的一个头，归约树和旋转输入先后使用同一块共享内存。只交付 Q、Gate 和落在物理槽的 K/V |
| [v0 → v1 通用核](coding/fused_ops/FU07.md) | 256 个线程按列分工，平方和要跨 8 个 warp 归约。NeoX 的一对列相隔 32，恰好也跨 warp | 每个 lane 连拿 8 列，先在寄存器中累加，再做五轮 XOR 归约。前 64 列的旋转伙伴用一次 XOR 4 找到，不再经过共享数组 |
| [E33 → E34 增加特化](../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu#L198-L212) | 小批量下通用路径仍逐个交换 FP32 标量。如果归一化已经要求舍入到 BF16，就可以把两个值放在同一次 shuffle 中传递 | 把两个相邻的 BF16 旋转输入装入一个 32 位字，cos、sin 也合装成一个字。保留通用核，覆盖其他合法布局和精度 |
| [E34 → E49 → E52](../src/fused_ops/EVOLUTION.md#m3--同输入复测) | 特化核采样中 long scoreboard 超过 80%，尝试让 K 任务排在前面，提前取得位置和槽位。BF16 每线程寄存器从 32 增至 35 | 两种池的 Graph 中位数都回退，E52 恢复 E34 的任务顺序。E50 修复的是外部 native 基线的图捕获，保留该修复 |

**用列号手算一次。** 从 0 编号，D256 的列 19 和 51 分别是 `19=2×8+3` 和 `51=6×8+3`。两边各取本地槽 3，`2 XOR 4=6`。角度由频率 `19 & 31=19` 对应的 lane 19 提供。它本身持有列 152–159，不参加旋转运算，却必须参加广播。改为 D128 后每人 4 列，伙伴掩码变为 `32/4=8`。对照[通用旋转](../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu#L50-L68)和[特化交换](../src/fused_ops/versions/v1_warp_reg_zero_smem_paged_fp8/append.cu#L164-L181)。

**只换页池，会换掉特化核吗？** [分派条件](coding/fused_ops/FU07.md)检查 BF16 输入、权重与角度表，D256、8/1 或 16/2 头，带 Gate、三轴位置且启用归一化舍入。投影和权重起址还要满足 16 B 对齐，Q/K/V 行跨度都要是 8 个元素的倍数。满足这些条件后才按池类型选择写法。若只把 BF16 角度表换成 FP32 表，输入仍合法，但会走通用核。

![T1 · 8/1 D256 BF16，Graph 每次 μs](images/FU08.svg)

**换一个对照，结论会变吗？** 在 [M3 前处理全矩阵](M3.md#前处理全矩阵)中取 T1、8/1、D256 的 Graph 时间。v1 使用预分配输出，strong 包含 SGLang 融合与独立写页。BF16 池从 v0 的 1.664 降到 v1 的 1.536 μs，FP8 池却从 1.664 增至 1.856 μs。与 strong 的 2.496 和 2.624 μs 相比，两种池的 v1 都更快。

再看 [E49 的任务顺序实验](../src/fused_ops/EVOLUTION.md#m3--同输入复测)。按每种池 12 个小批量形状取 Graph 中位数，复测 → 提前 K → 恢复顺序，BF16 为 1.580 → 1.675 → 1.559 μs，FP8 为 1.856 → 1.920 → 1.856 μs。这组数字回答为什么撤回改动，不能拿来代替上面的 T1 单点。进入 [FU00](coding/fused_ops/FU00.md) 从输出张量开始走读。

[默认组合](../transformer_kernel/__init__.py#L55-L68)是 FA v2、FD v2、前处理 v1。最后读[联测](INTEGRATION.md)，确认独立调用的优势能否跨过上下游边界。
