# 面试白板 · 从题目推到实现

[80 题自测](#80-道口述题) · [三条路线](ROADMAP.md) · [归档](EVIDENCE.md)

**30 秒**　选一个固定形状，说明输出归属、最贵的交接、改动和一个反例。**90 秒**　沿下面三段选一个案例。**5 分钟**　补画一次寄存器和流水。**15 分钟**　加上对照条件、失败路线和下一次实验。

## 沿源码追问

从 [21 篇实现精读](coding/README.md#按实现精读) 选题。每篇末尾有独立问答与一段口述，基础题会在不同实现中重复出现。练习时先用具体版本的循环、槽号和线程回答，再给出通用结论。

| 场景 | 第一问 | 再追一步 |
|---|---|---|
| [v1 反向](coding/flashattention/FA06.md#8-面试追问与答题要点) | 两个槽为何要记相位？ | 单线程轮询减少了什么，时间去了哪里？ |
| [E05b](coding/flashdecoding/FD10.md#8-面试追问与答题要点) | 为什么重新加载查询？ | 哪些采样能说明 local 流量变了，哪些不能证明重读一定更快？ |
| [v2 多步](coding/flashdecoding/FD15.md#8-面试追问与答题要点) | 两次发射如何取得同一区间？ | 回放时如何防止读到上个请求的旧槽？ |
| [融合特化](coding/fused_ops/FU07.md#8-面试追问与答题要点) | 列十九和五十一在哪里相遇？ | 不做旋转的 lane 为什么还要提供角度？ |

## 90 秒讲清融合写页

> 先画 Q、Gate、K、V 四个去向。Gate 不参与归一化，V 不旋转。v0 用一整块处理一个头，归约和伙伴读取都要跨 warp。v1 的 D256 特化让每条 lane 持有八个 BF16。列 19、51 的距离恰好是四条 lane，角度又由 lane 19 提供。保留舍入边界后，可以在寄存器中交换并直接写物理槽。T1、8/1 BF16 的 Graph 每次 1.536 μs，对照的 SGLang 融合加写页为 2.496 μs。同形状的 FP8 版本反而慢于自己的 v0，因此我会按精度和 T 分开报告。

[追到实际交换指令](coding/fused_ops/FU04.md) · [核对窗口](M3.md#前处理全矩阵)

[目录](START.md)　·　[设计方法](DESIGN.md)　·　[解码优化](DECODE_OPT.md)　·　[寄存器实验](layout.html)

## 90 秒讲清训练优化

> 我先用 4K 因果方阵数工作。每块 64 行，只能发 64 个 CTA，卡上有 70 个 SM。假设只把重块排到前面，最慢那块仍要扫描 64 步。于是先用 v1 解决单块问题，给 Q 和下一份 K 复用同一个共享槽，把 K 和 V 分组提交。反向先打包 P，释放 FP32 累加器来算 dP。接着用 v2 把最重和最轻的块配对，给每对固定数量的 CTA，写出各段结果再按对数分母归并。
>
> 我会拿 [原始核指标](../src/flashattention/EVOLUTION.md) 和 [同轮计时](M2.md) 分别回答两个问题。减少寄存器溢出是否让 local 读写归零？增加分段能否抵消额外的整行写回？如果换成 32K，有多波工作可填满 SM，当前实现会复用 v1。不能把 4K 的收益直接外推。

**追问一，为什么分段后不能平均 O？** 取两段输出分别为 0 和 10，分母为 1 和 3。正确值为 7.5，直接平均得到 5。用各段 L2 先减去最大值再做 exp2，既恢复权重比例，又避免上溢。这一步与解码切历史用同一条公式。

**追问二，为什么 D256 要换布局？** 先算 64×256 个 FP32 输出除以 128 线程，平均每个线程光 O 就要 128 个寄存器。再算共享预算，Q 占 32 KiB，双槽 K、V 合计 64 KiB。用 96 KiB 买回 Q 常驻寄存器的空间，随后检查编译器有没有把所有 k16 的加载提早。最后对照宽头强基线，零 spill 不能保证获胜。

## 90 秒讲清解码优化

固定 [M3 主例](M3.md#解码全矩阵)。先报瓶颈，再给一处能当场推翻直觉的数据。

> 我看的是 RTX 5070 Ti 上的单步解码。B=4，32 个 Q 头共享 4 个 KV 头，D128，历史 128K，页长 16。写回只要 32 KiB，BF16 有效 KV 却有 1 GiB。我先把共享 KV 的八个头排成矩阵行，复用一次搬运。这样只剩 16 份独立任务，于是再切历史，每段交出归一化输出与对数分母。
>
> 早期用八个 warp 各算一个头，后来用一个 warp 做八头的矩阵乘并直接写出局部结果。v1 的共享读冲突大幅减少，图回放却从 1351 增至 1412 微秒。v2 重新分配长历史任务并特化整块路径，主例发射 1120 个 CTA。图里重复同一算子 32 次，折算每次约 1295 微秒。同轮 XQA 为 1437，FlashInfer TC 为 1302。后者差距很小。
>
> 换成 FP8 页池约为 654 微秒，两个强基线也接近这个值。我会把格式收益、实现差异和模型效果分开验证。下一步先用同一核固定格式扫切分数，查新增工作区和合并代价。

## 继续追问，画三张图

**画一条输出行，找出谁必须通信。** 在 [E01](NAIVE.md) 中，每个头自己查页，八个头对同一 KV 发出八份请求。它们可能命中缓存，不能直接说 DRAM 流量增加八倍。把组内头号映到矩阵的行，token 映到列，一次取 K 就能更新八行分数。代价是独立任务变少。沿时间轴分段后，每个分段还必须交出一份 O 和对数分母。

**画一个 warp，解释布局怎么省掉一次换手。** 在 D128、组内 8 头的 M3 路径，令 lane=4g+t。行 g 的四条 lane 各持有每个 n8 的两列，用两次 XOR 归约出行最大值。P 留在原来的寄存器位置，拼成下一次 MMA 的 A。一个 warp 独占一段时，可以直接写分段结果。H 的 v0、v1、v2 分别选 13、52、70 段，CTA 从 208 变成 832、1120。每份分段的 128 个 FP32 分量和一个对数分母都得写回，工作区按 4×32×S×129×4 B 计算，分别为 858624、3434496、4623360 B。先核对算术，再看[同轮时间和计数器](M3.md)，共享写冲突消失并不保证总时间更短。

**画两列旋转伙伴，推导融合是否值得。** 对 D256 的 Q 头，lane 2 的槽 3 对应第 19 列。NeoX 将它与第 51 列配对，后者属于 lane 6 的槽 3，故掩码是 4。若 D128 且旋转仍是前 64 列，伙伴距离相同，每条 lane 只拿 4 列，掩码变成 8。这样可以在同一个 warp 完成归一化、旋转和写出。小 T 重点看省掉一次发射的收益，大 T 再核对中间 K/V 是否真的走过 DRAM。强基线也融合了归一化和旋转，比较时必须带上它的写页核。

**追问，四步草稿会比四次单步快四倍吗？** 8 个头乘 4 步得到 32 行，16 行一块要访问历史两遍。每步最后可见的 token 不同，最后几列需要行级因果屏蔽。先把四次单步的长度分别改为 L−3、L−2、L−1、L，再比较同一总输出。对照还应包括支持多查询的 XQA 和分页因果前向，不能只拿 Python 循环作基线。

## 现场推导，每题先遮住答案

### 1 · 为什么看起来是两次 softmax？

给两段局部答案 `(o,z)=(0,0),(10,3)`，再加一段 `(NaN,−∞)`。一分钟内写出合并结果。

<details><summary>答案与追问</summary>

减最大 z 得权重 1/8、1、0，跳过空段，结果 80/9。局部归一化丢掉了各段质量，z 恢复相对权重。若还要继续合并，输出 z 为 log₂9。直接算 `0×NaN` 会污染总和。追问“何时能直接相加”，要指出同一参考最大值下的**未归一化分子**可加，例如同型 D128 的两个半 warp。

</details>

### 2 · 把一条分数放到寄存器里

FA 默认 tile，tid=11。写出该线程在第 3 个 n8 块（从零编号）持有的四个分数。再把它们交给 PV。

<details><summary>答案与追问</summary>

g=2，t=3，因此行 2 和 10，列 30 和 31，四种组合。`3=2×1+1`，对应 A 的 kb=1、kh=1，e 和 h 不变。行归约只需 lane 8..11。追问“能用同一方法得到 dS 的转置吗”，要先检查源与目标是否同线程；融合 dQ 需要跨 warp 交换。见 [C→A 推导](DESIGN.md)。

</details>

### 3 · 为什么一个线程搬 11、27 行，却保管第 7 行的分数？

给出同型 D128 的 tid=179。请画出搬运、点积和写回三张图，再令 valid_n=7。

<details><summary>答案与追问</summary>

线程布局将它映到第 11 个搬运行、列 24..31，第二次搬运行加 16。计算分工为 warp 5、lane 19、sub_lane 3，保管 `2×3+1=7`。尾块只有 7 行时，7 号无效，但它还要为 1、3、5 号 token 计算列 24..31。该 lane 的权重取零，仍执行 shuffle。段末与 tid=163 配对，只有后者写结果。用 [CPU 跟踪](coding/C05_d128.md) 验算。

</details>

### 4 · 给一个会让流水出错的交错顺序

把加载后的 CTA 屏障删掉，保留 `cp_async_wait<0>` 是否安全？删除复用前的屏障又会怎样？

<details><summary>答案与追问</summary>

一条 warp 已等完自己发出的异步组，下一条 warp 的搬运仍可能在途。前者读取后者负责的行会读到旧内容。反过来，快速 warp 可能在慢 warp 仍读槽 A 时就把下一块写入 A。指出哪道屏障同时承担两种职责。FA 多级版在循环开头保护上轮和本轮，单级还要在循环末保护下一写。用 [check_tiles](../tests/check_tiles.py) 选跨越多次槽位复用的长度。

</details>

### 5 · 为什么不每次都用融合反向？

写出 dS、dK、dV、dQ 的依赖关系。若只请求 dK 呢？

<details><summary>答案与追问</summary>

`dS=P·(dP−δ)` 中乘号表示逐元素乘，`δ=row_sum(dO⊙O)`。dK=dSᵀQ/8，dV=PᵀdO，dQ=dSK/8。分离版重复算概率，把每份输出交给唯一的 CTA；融合版共享 dS，却需转置交换、清零工作区、原子加并收尾转型。若不需要 dQ，当前实现跳过 dQ 路径，dKV 共用内核，只写请求的结果。验证时要说清训练窗口是否包含预处理与转型。

**追问**　只看 [4K 的融合梯度核](VALIDATION.md) 就能决定所有形状都用融合吗？先在采样里数发射，分离共四次，融合共六次。再看同一报告的因果训练窗口，1K 与 32K 的优劣发生反转。小任务里额外发射容易抵消少算一次分数的好处。要定自动切换阈值，还要测相邻长度、不同 B、实际需要的梯度和调用方式。

</details>

### 6 · 分析一次“带宽没变却快了一倍”

如果有人声称“使用了 FP8 Tensor Core 所以加速”，你需要哪三份证据？

<details><summary>答案与追问</summary>

先核对 [MMA 的操作数](coding/C06_fp8.md)，这里 FP8 用于缓存，算术输入是 FP16。再算字节，与同形状 Stage 1 DRAM 对照。最后看独立事件计时及短序列反例。要归因于某个优化，需在相同格式、形状、split 与测量协议下只改变该项。缺少对应消融就保留为假设。

</details>

## 最后五分钟，改一道 E06 题

把 G 从 8 改成 4，保持 Hkv=4、B=4。先预测有效 KV 字节、计算强度、工作区和并行度各怎么变，再运行下式核对。

```bash
python3 -B - <<'PY'
from scripts.lab import plan
for G in (8,4):
    B,Hkv,D,L=4,4,128,131072
    R,S,ctas,per=plan(B,L,D,Hkv)
    print(G, 2*B*L*Hkv*D*2, 2*G/2, 4*B*Hkv*G*S*(D+1), ctas)
PY
```

KV 仍为 1 GiB，理想 FLOP/B 从 8 降到 4，工作区减半，Stage 1 仍为 208 个 CTA。D128 同型路径中只有前四个 warp 算头，后四个还要搬运。E4M3 路径只有四个有效 MMA 行。若只回答“头少一半就快一倍”，遗漏了读取量和指令利用率。

## 从三算子逐步问到 35B

**如果面试官只给两分钟**，先画出一个 rank 的数据流。2048 维输入投影成 4608 列。前 4096 列由八组 Q 与 Gate 交错组成，最后 512 列是 K 和 V。旋转只动 Q、K 前 64 列。T 个 token 写入 T 个物理 slot。Prefill 需要连续、按时间排列的 K/V，Decode 用同一份池和请求页表。输出乘 sigmoid(Gate)，再经 O 投影。单卡局部投影缺少 TP 归约，整模里还要算 GDN、MoE、PLE 和通信。用 [实测](M4.md) 分开说十层与整模，分别给出基线名称、形状、时间窗口和差值。

**如何证明使用了真权重？**　先列出检查点的键和值形状。完整 BF16 张量切片前做哈希，不能只对文件名或配置取摘要。本检查点没有普通 input_layernorm。四路 HC 在各自的 2048 列上做 GemmaRMSNorm，低秩门控把四路混成一行，输出再按四个注入系数写回。草稿层单独验证。真权重子系统使用固定种子的输入，不能据此声称测了语言建模质量。

**为什么 graph 捕获没报错还可能读错页？**　捕获固定地址，重放会改变请求编号和有效长度。若用 host 取值生成页表，就把第一批请求固化了。要保留设备端索引并覆盖跨页、换请求、短长混批和 M=2 首行不可见第二行。不要把只跑 capture 当作通过 replay。

**首 token 一样就说明正确吗？**　相同首 token 只核对了第一次 argmax。保留全部 ID，找首个分歧位，之后输入历史也变了。QSA 在短提示下预算足够，但 KV 的 FP4 舍入仍影响 logits。长提示上稠密与稀疏的可见集合不同。公平比较固定稠密路径、池格式、输入与解码参数。

### 五个容易答反的追问

1. **E4M3 存储能用，为何 k32 失败？**　把量化误差写成 ΔQ。若 ΔQ·(K₂−K₁) 超过第一名的优势，argmax 可能翻转。native1 已量化 Q，native2 还量化 P。用 [尖峰反例](M3.md) 解释为何默认转回半精度 MMA。
2. **两行赢 XQA，四行为何反转？**　每个 KV 头服务八个 Q 头，两行正好填满 m16，四行要两组任务，逻辑上扫描两次历史。L2 可能缓和第二次 DRAM 读取。先分清逻辑访问与物理计数，再分池和页长看胜负。
3. **展开越多越好吗？**　NVCC 13 提前展开多轮页地址和片段时，多个临时值可能同时存活。拿 [FD 实验](../src/flashdecoding/EVOLUTION.md) 的迭代记录核对 ptxas stack、spill loads/stores，再查 NCU 的 local 扇区。缩短地址生存期后要复测时间。只看寄存器总数看不到编译器已经移到 local 的值。
4. **E19 的 long scoreboard 降了就赢了吗？**　E18 多 warp 查 TMA 相位，E19 改由单个发起线程查。其他 warp 可能在 CTA barrier 等它。需要一起查看 [反向走读](coding/C03_backward.md) 中的相位、字节和 [同轮耗时](M2.md)。
5. **D256 能否只靠降低寄存器提高驻留度？**　一个 CTA 的 Q 是 32 KiB，双缓冲 K/V 共 64 KiB，两个块需要 192 KiB。sm_120 上 96 KiB 已限到一个块，四个 warp 的理论上限为 8.33%。缩小 tile 再估算增加的循环和访存，才有第二个方案。

## 80 道口述题

先给自己 30 秒画图，再说依据。前 44 道按概念复习，后 36 道链接到每篇源码末尾的折叠答案。


### GPU 与读取

<details><summary>1．grid 有 1120 块，能同时驻留多少块？</summary>

先逐 SM 算块、warp、寄存器、共享四个上界，再结合总 SM 数和网格取小。1120 只说明发射量。　[回到推导](study/S09.md)

</details>

<details><summary>2．32 条 lane 读连续 float，为什么可能跨五个 sector？</summary>

128 B 的请求若起点相对 32 B 边界偏 4 B，末尾落到下一扇区。　[回到推导](study/S09.md)

</details>

<details><summary>3．多发几条独立 FMA 属于哪类并行？</summary>

同一线程不同数据依赖链是 ILP。另一 warp 在等待期工作属于线程级并行。　[回到推导](study/S09.md)

</details>

<details><summary>4．什么情况下不用急着追求 occupancy？</summary>

检查当前是否已有足够可发射指令。减少寄存器以提高驻留若增加 spill，整体可能变慢。　[回到推导](study/S09.md)

</details>

<details><summary>5．XOR 通信会自动相加吗？</summary>

只取对方操作数。蝶形求和需在每一步显式相加并把新值送入下一步。　[回到推导](study/S10.md)

</details>

<details><summary>6．为什么最后一次 async 等待容易错？</summary>

末轮没有新组托住当前组，允许一组在途可能放过唯一仍未完成的组。　[回到推导](study/S10.md)

</details>

<details><summary>7．原子加为什么还要清零？</summary>

操作读取目的旧值，未初始化的梯度缓冲会作为额外加数。　[回到推导](study/S10.md)

</details>

<details><summary>8．全块屏障可以随意放到 if 中吗？</summary>

必须保证该屏障的参与条件对整个所需线程集合一致，部分线程跳过则不满足同步契约。　[回到推导](study/S10.md)

</details>

<details><summary>9．快路径为什么检查行 stride？</summary>

基址对齐只保证首行，若行距不是相同对齐的倍数，下一行就可能失去向量读取条件。　[回到推导](study/S10.md)

</details>

<details><summary>10．Stride 是否总以字节表示？</summary>

CuTe 的普通元素布局以元素计。转换到指令地址时再乘元素宽度，检查指针类型是否改变。　[回到推导](study/S11.md)

</details>


### 寄存器与执行

<details><summary>11．为什么逻辑转置未必搬数据？</summary>

可用同一存储配合交换坐标的函数。若消费者要求别的 lane 持有值，仍要安排通信。　[回到推导](study/S11.md)

</details>

<details><summary>12．怎么判断 Swizzle 没破坏 16 B 向量？</summary>

BF16 要保留低三位元素索引，FP8 要保留低四位，再检查首地址对齐。　[回到推导](study/S11.md)

</details>

<details><summary>13．float4 在源码中只有一个名字，为何不能按一个字预算？</summary>

四个 32 bit 分量表示完整值需要四个字，编译器还可以分别决定生存期。　[回到推导](study/S12.md)

</details>

<details><summary>14．同名 R8 能否直接指向伙伴的值？</summary>

不同 lane 有独立上下文，使用 shuffle 或共享内存完成交接。　[回到推导](study/S12.md)

</details>

<details><summary>15．每线程寄存器增加，为什么每块反而减少？</summary>

块线程数也变了。80×256 大于 160×32，驻留还要检查粒度。　[回到推导](study/S12.md)

</details>

<details><summary>16．如何将两个 BF16 作为一次通信？</summary>

低高半字打包，保证两项来自同一伙伴，交换后取各自半字再解释为 BF16。　[回到推导](study/S13.md)

</details>

<details><summary>17．0x7362 选择哪些字节？</summary>

按低到高选 2、6、3、7，对应 a2、b2、a3、b3。　[回到推导](study/S13.md)

</details>

<details><summary>18．把 FP16 位串重解释成 BF16 会发生什么？</summary>

指数与有效位字段边界不同，数值一般改变。必须明确要保位还是保值。　[回到推导](study/S13.md)

</details>

<details><summary>19．m16n8k16 的 A 为什么每线程有四个打包字？</summary>

16×16 个半精度除以 32 得八项，每两项一字。　[回到推导](study/S14.md)

</details>

<details><summary>20．lane 11 拿到 C 的哪四项？</summary>

g=2、t=3，行 2 和 10，列 6 和 7 的笛卡尔积。　[回到推导](study/S14.md)

</details>

<details><summary>21．为什么 C 到 A 的重解释不需要跨线程？</summary>

n8 号分成两级后同一 lane 的线性槽号相同。压成 BF16 的数值转换另计。　[回到推导](study/S14.md)

</details>

<details><summary>22．何时考虑缩小展开？</summary>

已有大量同时活跃的未来片段，检查是否可把加载靠近首次使用，同时验证是否损失 ILP。　[回到推导](study/S15.md)

</details>

<details><summary>23．栈帧能否代替 spill 数据？</summary>

E03 的 64 B 栈帧与零 spill 可以同时出现。分列核对 stores、loads 和动态访问。　[回到推导](study/S16.md)

</details>

<details><summary>24．有 local 指令就一定溢出了吗？</summary>

可寻址数组也可能落到 local，先对准模板实例再看 ptxas 和指令来源。　[回到推导](study/S16.md)

</details>

<details><summary>25．压缩寄存器后什么现象会推翻收益预测？</summary>

若读取等待增加或跨过的资源阈值并未提高驻留，最终窗口可能无改善。　[回到推导](study/S17.md)

</details>


### 从算子到验证

<details><summary>26．为什么保存 LSE 可以跨 CTA 合并？</summary>

它恢复了局部均值对应的相对质量。减去共同最大值后指数可稳定地加权。　[回到推导](study/S01_online.md)

</details>

<details><summary>27．空段有什么单位元？</summary>

分母、分子为零，对数质量为负无穷。所有段为空要单独定义输出。　[回到推导](study/S01_online.md)

</details>

<details><summary>28．K 零填充后为什么还要 mask？</summary>

零分数参与 exp 会给分母加一，甚至成为新最大值。　[回到推导](study/S02_forward.md)

</details>

<details><summary>29．dV 为何无需再乘打分比例？</summary>

比例在 QK 路径上。dV 直接来自 P 转置乘 dO。　[回到推导](study/S03_backward.md)

</details>

<details><summary>30．δ 为什么只要 O 和 dO？</summary>

对 V 的加权和就是 O，将点积与权重和交换即可。　[回到推导](study/S03_backward.md)

</details>

<details><summary>31．GQA 八个头共用 K，DRAM 一定少八倍吗？</summary>

请求复用上限不等于 DRAM 缺失，先前的请求也可能命中缓存。　[回到推导](study/S04_decode.md)

</details>

<details><summary>32．半 warp 怎么使向量宽度恢复到 16 B？</summary>

128 列除以 16 得每人八个双字节元素。　[回到推导](study/S05_d128.md)

</details>

<details><summary>33．为什么 K 与 V 的比例不能对调？</summary>

K 决定 softmax 的分布，V 线性作用在最终加权结果。　[回到推导](study/S06_fp8.md)

</details>

<details><summary>34．第一处分叉怎么查？</summary>

固定槽与角度，先查拆头，再查归一化、旋转和量化，保留未写槽作为哨兵。　[回到推导](study/S07_fusion.md)

</details>

<details><summary>35．物理页打乱会改变可见历史吗？</summary>

只改变存储映射。可见性由请求内的逻辑位置和 mask 决定。　[回到推导](study/S18.md)

</details>

<details><summary>36．草稿四行最后都读到同一位置合理吗？</summary>

右下因果时每行可见长度递增，需分别核对四个后缀边界。　[回到推导](study/S18.md)

</details>

<details><summary>37．为什么保留不支持的基线？</summary>

避免选择性丢弃不利形状，换页长后性能已不再同条件。　[回到推导](study/S08_bench.md)

</details>

<details><summary>38．只看静态共享有什么风险？</summary>

遗漏启动时的动态共享，可能错误估计每 SM 驻留块数。　[回到推导](study/S19.md)

</details>

<details><summary>39．等待样本减少一定缩短时间吗？</summary>

等待可以转移到其他屏障，比例的分母也可能变化。先看完整计时。　[回到推导](study/S20.md)

</details>

<details><summary>40．如何拆开两项同时变化的因素？</summary>

用两乘二实验固定其他条件，比较每个水平下的差异，检查交互。　[回到推导](study/S21.md)

</details>

<details><summary>41．为什么标称 MFU 会大于 100%？</summary>

先检查 FLOP 和窗口，再看实际频率高于标称时峰值分母是否过小。　[回到推导](study/S21.md)

</details>

<details><summary>42．十层的 TP2 为何不代表双卡端到端？</summary>

只执行 rank 0 分片，缺少另一卡和跨卡归约，整模还有其他层和调度。　[回到推导](INTEGRATION.md)

</details>

<details><summary>43．首 ID 一致够不够？</summary>

不足。后续分歧改变后续输入，不能把不同轨迹的时间报告成同轨迹加速。　[回到推导](INTEGRATION.md)

</details>

<details><summary>44．576 行探针是否覆盖图像编码器？</summary>

没有。它构造三轴位置，只检查位置与注意力接入。　[回到推导](INTEGRATION.md)

</details>


### FlashAttention 现场推导

- 45．[FA00 · 4K 因果为什么比同长非因果更值得切段？](coding/flashattention/FA00.md#合上代码推一遍)
- 46．[FA01 · 如果只比较 DSL/C++ forward，能说明训练更快吗？](coding/flashattention/FA01.md#合上代码推一遍)
- 47．[FA02 · Q 的逻辑片段每线程占几个 32 bit 字？](coding/flashattention/FA02.md#合上代码推一遍)
- 48．[FA03 · 如果因果扫描从第二块逆序开始，第一步有几个有效 key？](coding/flashattention/FA03.md#合上代码推一遍)
- 49．[FA04 · Nk>Nq 且左上因果时，完全不可见的 K 块能直接返回吗？](coding/flashattention/FA04.md#合上代码推一遍)
- 50．[FA05 · 若把两次 fetch 合并成一组，还能照抄 wait<1> 吗？](coding/flashattention/FA05.md#合上代码推一遍)
- 51．[FA06 · ordinal 为 0、1、2、3 时等待哪一对值？](coding/flashattention/FA06.md#合上代码推一遍)
- 52．[FA07 · 假如 N=4100，能把对数分母的合并公式照搬吗？](coding/flashattention/FA07.md#合上代码推一遍)
- 53．[FA08 · nq=3、nk=1、右下因果，逐行能看到几个 key？](coding/flashattention/FA08.md#合上代码推一遍)
- 54．[FA09 · 为什么某些结果按标称峰值超过 100%？](coding/flashattention/FA09.md#合上代码推一遍)

### FlashDecoding 现场推导

- 55．[FD00 · B4、32/4、S=70。每个段都要给每个 Q 头写一个 FP32 向量和一个标量，工作区多大？](coding/flashdecoding/FD00.md#合上代码推一遍)
- 56．[FD01 · 把第一段复制为两行相同元素，局部输出变吗？](coding/flashdecoding/FD01.md#合上代码推一遍)
- 57．[FD02 · 访问位置 10127 和 10128，物理行连续吗？](coding/flashdecoding/FD02.md#合上代码推一遍)
- 58．[FD03 · 为什么更新完概率之后还要另一道屏障？](coding/flashdecoding/FD03.md#合上代码推一遍)
- 59．[FD04 · 如果把每行 Q 的 CTA 增加一倍，组内重复请求会自动减少吗？](coding/flashdecoding/FD04.md#合上代码推一遍)
- 60．[FD05 · 只剩一个 tile，若一直 wait<1> 有何危险？](coding/flashdecoding/FD05.md#合上代码推一遍)
- 61．[FD06 · 怎样检验 ILP 是否是退化主因？](coding/flashdecoding/FD06.md#合上代码推一遍)
- 62．[FD07 · S=70，线程 5 与 6 分别读几段？](coding/flashdecoding/FD07.md#合上代码推一遍)
- 63．[FD08 · 两个半 warp 分别独立归一化之后还可相加吗？](coding/flashdecoding/FD08.md#合上代码推一遍)
- 64．[FD09 · 页池是 FP8，为什么还要跟踪 FP16 指令？](coding/flashdecoding/FD09.md#合上代码推一遍)
- 65．[FD10 · 如何拆出按需加载与展开因子的贡献？](coding/flashdecoding/FD10.md#合上代码推一遍)
- 66．[FD11 · 怎样检查历史代码身份？](coding/flashdecoding/FD11.md#合上代码推一遍)
- 67．[FD12 · 若历史只有一个有效段，是看有效段数量还是 host 分配的 S 决定直接出口？](coding/flashdecoding/FD12.md#合上代码推一遍)
- 68．[FD13 · 为什么 CTA 更多，仍不能保证延迟隐藏更好？](coding/flashdecoding/FD13.md#合上代码推一遍)
- 69．[FD14 · 要判断整块优化的贡献该固定什么？](coding/flashdecoding/FD14.md#合上代码推一遍)
- 70．[FD15 · M=4 且最终总长为 100，四行分别最多看到多少个位置？](coding/flashdecoding/FD15.md#合上代码推一遍)
- 71．[FD16 · v2 的 Stage 2 DRAM 从 v0 的 874240 B 增至 4640000 B，是优化失败吗？](coding/flashdecoding/FD16.md#合上代码推一遍)

### Fused Ops 现场推导

- 72．[FU00 · Gate 为什么也要写出？](coding/fused_ops/FU00.md#合上代码推一遍)
- 73．[FU01 · 第二行 Q3 的第 19 列在输入和输出的偏移各是多少？](coding/fused_ops/FU01.md#合上代码推一遍)
- 74．[FU02 · 只融合 K 的量化与 scatter，可省哪条边？](coding/fused_ops/FU02.md#合上代码推一遍)
- 75．[FU03 · 若 x 全零，权重偏移 1 会让输出全一吗？](coding/fused_ops/FU03.md#合上代码推一遍)
- 76．[FU04 · D128 下列 19 与 51 由谁持有？](coding/fused_ops/FU04.md#合上代码推一遍)
- 77．[FU05 · Hkv=2、D256、slot=119、KV 头 1、列 19，字节偏移？](coding/fused_ops/FU05.md#合上代码推一遍)
- 78．[FU06 · 把第二道屏障改成 __syncwarp 可以吗？](coding/fused_ops/FU06.md#合上代码推一遍)
- 79．[FU07 · 如果调用者关闭 round_norm，能否无条件沿用专用核？](coding/fused_ops/FU07.md#合上代码推一遍)
- 80．[FU08 · 是否能在简历中写所有精度下 v1 都比 v0 快？](coding/fused_ops/FU08.md#合上代码推一遍)
