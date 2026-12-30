# Transformer Kernel

[优化全路线](doc/ROADMAP.md) · [概念课与寄存器](doc/study/README.md) · [三大源码专题](doc/coding/README.md) · [编译微实验](doc/lab/README.md) · [实测索引](doc/EVIDENCE.md)

用 CUDA C++ 与 CuTe 实现 FlashAttention、分页 GQA FlashDecoding 和 Qwen4 注意力前处理。沿一条输出行推导线程分工，算出必须交换的寄存器片段，最后用同输入基准与真实权重检查设计。实卡结果来自 RTX 5070 Ti（sm_120）。

| 从哪里开始 | 先做的事 | 如何检查 |
|---|---|---|
| [学习目录](doc/START.md) · [顶层设计](doc/DESIGN.md) | 手算分数片段如何成为 PV 的左操作数 | 下载仓库，在浏览器打开 [布局实验](doc/layout.html)，切到 lane 11 |
| [解码原版 E01 → E06](src/flashdecoding/versions/history/README.md) | 对照七份 CuTe C++ 源码，区分两阶段算法与双槽流水 | `python3 -B scripts/fd_history.py plan` 复算各代段数 |
| [教学小核](doc/NAIVE.md) · [解码优化](doc/DECODE_OPT.md) | 追踪位置 10119，分别推导 v0、v1、v2 的切分 | 在布局实验第 06 节核对段号，再读 [M3 强基线](doc/M3.md) |
| [接口与构建](doc/BUILD.md) · [面试白板](doc/INTERVIEW.md) | 从单算子追到 Qwen4 十层和 TP=2 引擎 | 对照 [M4 实测](doc/M4.md) 与 [计时源码](doc/coding/C08_bench.md)，复算一次性能与误差 |

当前注册入口 `get_ops()` 选择 **FA v2、FD v2、前处理 v1**。按版本找 [训练与宽头](src/flashattention/EVOLUTION.md)、[解码](src/flashdecoding/EVOLUTION.md)、[写页](src/fused_ops/EVOLUTION.md)。早期测量保留作推演对照，见 [E06](doc/VALIDATION.md)、[M1](doc/M1.md) 和 [M2](doc/M2.md)。

<!-- M4 tables -->
## 算子与 Qwen4 实测

RTX 5070 Ti。前两表取 CUDA 事件中位数，整模按流式到达时间计。倍数为对照耗时除以本项目耗时。FA 按同轮最快外部实现，FD 和前处理取 M3 图重放。strong 是 SGLang 融合加独立写页。

| 单算子 | 本项目 μs | 对照 | 对照 μs | 倍数 |
| --- | ---: | ---: | ---: | ---: |
| FA v2 · 1/1 D64 N4096 bf16 前反 | 212.688 | sdpa | 433.776 | 2.039× |
| FA v2 · 8/1 D256 N4096 bf16 前向 | 1064.176 | ragged | 903.296 | 0.849× |
| FD v2 · D128 B4 L128K P16 BF16 | 1295.008 | tc | 1302.473 | 1.006× |
| 前处理 v1 · T1 8/1 BF16 | 1.536 | strong | 2.496 | 1.625× |

十层 A 为预填充，B 为单步解码，C 为两行目标验证。只比同形状、同一权重和历史的完整流水线，包含投影与四路门控残差。TP2 这一层级取单卡本地分片。对各点最快工业栈，A 耗时更短的点数为 0/16，B 与 C 在图回放下分别为 12/16 和 2/4。小幅差异需结合原始样本解读。

| 十层注意力 | 本项目 μs | 最快工业 | 对照 μs | 倍数 |
| --- | ---: | ---: | ---: | ---: |
| A TP2 L4096 B1 P16 BF16 warm | 55914.06 | ragged | 54376.91 | 0.973× |
| B TP2 L131072 B4 P16 BF16 graph | 7341.74 | tc | 7341.04 | 1.000× |
| B TP2 L131072 B4 P16 E4M3 graph | 4193.23 | tc | 4206.22 | 1.003× |
| C TP2 L32768 B1 P16 E4M3 graph | 1196.61 | tc | 1243.14 | 1.039× |

整模按相同 prompt 与采样设置入测。时间差为对照减本项目，正值表示节省。对 triton，首 ID 一致 12/12，全串一致 0/12。对 flashinfer，首 ID 一致 12/12，全串一致 0/12。有首分歧的请求只描述观察到的延迟，不能视为同轨迹加速。

| 输入 | 稠密对照 | 本项目首包 ms | 首包差 ms | 本项目 TPOT ms | 每 token 差 ms | TPOT 比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | triton | 92.67 | +2.19 | 7.540 | -0.110 | 0.985× |
| 512 | flashinfer | 92.67 | +5.60 | 7.540 | -0.100 | 0.987× |
| 576 | triton | 89.96 | +4.45 | 7.526 | -0.085 | 0.989× |
| 576 | flashinfer | 89.96 | +7.94 | 7.526 | -0.182 | 0.976× |
| 2048 | triton | 276.19 | +9.13 | 7.571 | +0.102 | 1.013× |
| 2048 | flashinfer | 276.19 | +38.39 | 7.571 | -0.358 | 0.953× |
| 8192 | triton | 1100.09 | +45.68 | 7.706 | +0.958 | 1.124× |
| 8192 | flashinfer | 1100.09 | +104.73 | 7.706 | -0.405 | 0.947× |
<!-- M4 tables -->

**怎样读上表**　FD 的 tc 为 FlashInfer Tensor Core 路径。M3 同图重复同一算子 32 次，按次折算。M4 的十层图包含投影、注意力和门控残差。整模还会执行其余层并跨卡通信。三个窗口不能按层数直接换算。复现条件见 [Qwen4 实验](doc/BUILD.md#6-qwen4-复现)。

## 先动手

```bash
bash scripts/offline.sh                     # Python 3.10+，无需 GPU
bash scripts/check_m3_layout.sh            # 主机枚举搬运、点积、写回与 bank
bash scripts/check_layout.sh               # 主机验证 CuTe 分区、宽头布局和首尾调度
bash practice/run.sh 00                     # CUDA 热身题
bash scripts/check_gpu.sh all               # 完整回归，含 Qwen4 真权重或显式合成检查
bash scripts/check_gpu.sh flash             # 编译并对拍 FlashAttention
bash scripts/check_gpu.sh decode            # 编译并对拍 FlashDecoding
bash scripts/check_gpu.sh fused             # 编译并对拍 Qwen4 前处理
```

[v2 GQA 前向与变长示例](doc/BUILD.md#24-v2-gqa-与变长前向) 支持 D64、D128、D256 及 BF16、FP16。

D64 BF16 训练入口为 `flash_attn_func`，默认使用 DSL 的分块 torch 反向。先调用 `use_cute_bwd()` 或 `use_cute_bwd(fused=True)` 使用 C++ 反向。

GPU 命令的目标机为 RTX 5070 Ti，请先看[环境配置](doc/BUILD.md)。笔试区单独构建，可以在 RTX 2060 上练习。测量命令与样本解释见[第 8 章走读](doc/coding/C08_bench.md)。

## 按问题找入口

| 想弄清的问题 | 实现 | 检查和实测 |
|---|---|---|
| 历史 KV 太长，怎样让多个头共读并且并行归一化？ | [解码 v1/v2](src/flashdecoding/EVOLUTION.md) · [E01](src/flashdecoding/versions/naive_e01/decode.cu) | [XQA 与 Triton 同轮对照](doc/M3.md#解码全矩阵) · [E06 矩阵](doc/VALIDATION.md) |
| 不保留完整概率矩阵，怎样算训练前向和梯度？ | [CuTe C++](src/flashattention/) · [DSL 对照](src/flashattention/dsl/) | [三版训练、DSL 与 SDPA](doc/M2.md) · [改写前的消融](doc/FLASH_RESULTS.md) |
| 交错 Q/Gate 怎样旋转并追加到分页 KV？ | [前处理 v0/v1](src/fused_ops/EVOLUTION.md) · [六或八个小核](src/fused_ops/versions/naive_steps/steps.cu) | [原理](doc/study/S07_fusion.md) · [强融合对照](doc/M3.md#前处理全矩阵) · [对拍](tests/m3_check.py) |

三个算子共用根目录 CMake 工程和 torch.ops 注册。[FlashAttention](src/flashattention/EVOLUTION.md)、[FlashDecoding](src/flashdecoding/EVOLUTION.md)、[Qwen4 前处理](src/fused_ops/EVOLUTION.md) 分别记录对应版本的资源与证据。

`src/` 放实现，`tests/` 放专项验证，`bench/` 放对照、计时和外部后端适配，`scripts/` 放构建、采集与复算脚本，`records/` 放只读结果。历史构建与测试快照在 `tests/fixtures/`，只用于归档校验与还原。新构建产物和试跑数据使用 `build/`、`runs/` 或扩展的原位构建目录。`practice/` 与正式算子相互独立。

这里的成绩属于指定形状、硬件和计时窗口。长序列训练要同时看反向，短序列解码要重新选择缓存格式。单层数据和后端图循环不能代替整模测量。M4 使用本地引擎，未测 HTTP 网络或多请求吞吐。

## 复核公开数据

公开版移除了分析器日志和历史诊断 JSON 中的本机绝对路径。采样值、误差与计时均保持不变。[记录清单](records/manifest.json) 中 `sha256` 对应仓库中的文件，脱敏文件的 `source_sha256` 对应原始记录。执行 `bash scripts/offline.sh` 可在无 GPU 的环境复核数据、生成的报告和文档节选。
