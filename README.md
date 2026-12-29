# Transformer Kernel

从两种查询形状学习 CUDA 注意力核。先确定谁写输出，再推导数据布局、寄存器分工与跨块合并。**FlashAttention** 用 CuTe C++ 实现前向、分离反向和融合反向，公开接口与 DSL 对齐。**FlashDecoding** 从分页 GQA 出发，讲清长历史切分、D128 半 warp 和 E4M3 缓存。

[从 E01 和六个小核开始](doc/NAIVE.md)　·　[顶层设计](doc/DESIGN.md)　·　[解码优化](doc/DECODE_OPT.md)　·　[寄存器交互实验](doc/layout.html)　·　[面试白板题](doc/INTERVIEW.md)

[解码与前处理强基线实测](doc/M3.md)　·　[v0 → v2 设计推导](src/flashattention/EVOLUTION.md)　·　[三版训练与 GQA 实测](doc/M2.md)　·　[统一构建与 v0 结果](doc/M1.md)　·　[E06 历史实测](doc/VALIDATION.md)　·　[开始学习](doc/START.md)　·　[构建与运行](doc/BUILD.md)　·　[笔试工作区](practice/README.md)

## 先动手

```bash
bash scripts/offline.sh                     # Python 3.10+，无需 GPU
bash scripts/check_m3_layout.sh            # 主机枚举搬运、点积、写回与 bank
bash scripts/check_layout.sh               # 主机验证 CuTe 分区、宽头布局和首尾调度
bash practice/run.sh 00                     # CUDA 热身题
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

这里的成绩属于指定形状、硬件和计时窗口。长序列训练要同时看反向，短序列解码要重新选择缓存格式。单层算子与构造的后端图循环都没有测量完整模型服务。

## 复核公开数据

公开版移除了分析器日志和历史诊断 JSON 中的本机绝对路径。采样值、误差与计时均保持不变。[记录清单](records/manifest.json) 中 `sha256` 对应仓库中的文件，脱敏文件的 `source_sha256` 对应原始记录。执行 `bash scripts/offline.sh` 可在无 GPU 的环境复核数据、生成的报告和文档节选。
