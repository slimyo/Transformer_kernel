# Transformer Kernel

一套能编译、对拍、计时和读性能计数器的 CUDA 算子实验。主线是 **Paged GQA FlashDecoding**。从一条查询读 128K 历史开始，拆解分页、组内共享、沿长度切分、D128 特化与 E4M3 缓存。训练侧的 **FlashAttention 最终版采用 CuTe C++**，包含前向与一阶反向。

[开始学习](doc/START.md)　·　[构建与运行](doc/BUILD.md)　·　[笔试工作区](practice/README.md)

## 先动手

```bash
bash scripts/offline.sh                     # Python 3.10+，无需 GPU
bash practice/run.sh 00                     # CUDA 热身题
bash scripts/check_gpu.sh flash             # 编译并对拍 FlashAttention
bash scripts/check_gpu.sh decode            # 编译并对拍 FlashDecoding
bash scripts/check_gpu.sh fused             # 编译并对拍两种融合算子
```

GPU 命令的目标机为 RTX 5070 Ti，请先看[环境配置](doc/BUILD.md)。笔试区单独构建，可以在 RTX 2060 上练习。测量命令与样本解释见[第 8 章走读](doc/coding/C08_bench.md)。

## 按问题找入口

| 想弄清的问题 | 实现 | 检查和实测 |
|---|---|---|
| 历史 KV 太长，怎样让多个头共读并且并行归一化？ | [FlashDecoding](src/flashdecoding/flash_decoding_cute.cu) | [主形状复测](doc/DECODE_FOCUS.md) · [历史矩阵](doc/DECODE_RESULTS.md) |
| 不保留完整概率矩阵，怎样算训练前向和梯度？ | [CuTe C++](src/flashattention/) · [旧 DSL 对照](src/flashattention/dsl/) | [三路实测与反向消融](doc/FLASH_RESULTS.md) |
| 残差和角度能少读几次？ | [融合核](src/fused_ops/csrc/) | [RMSNorm](bench/rms/correctness.py) · [M-RoPE](bench/rope/correctness.py) |
| 历史分层后，命中槽位为何也可能读错？ | [旧单行 UVA 实验](src/qsa_uva/) | [回绕反例与适用边界](doc/coding/C07_fusion.md) |

`src/` 放实现，`tests/` 放专项验证，`bench/` 放对照、计时和外部后端适配，`scripts/` 放构建、采集与复算脚本，`records/` 放只读结果。新构建产物和试跑数据使用 `build/`、`runs/` 或扩展的原位构建目录。`practice/` 与正式算子相互独立。

这里的成绩属于指定形状、硬件和计时窗口。长序列训练要同时看反向，短序列解码要重新选择缓存格式。单层算子与构造的后端图循环都没有测量完整模型服务。

## 复核公开数据

公开版移除了分析器日志和历史诊断 JSON 中的本机绝对路径。采样值、误差与计时均保持不变。[记录清单](records/manifest.json) 中 `sha256` 对应仓库中的文件，脱敏文件的 `source_sha256` 对应原始记录。执行 `bash scripts/offline.sh` 可在无 GPU 的环境复核数据、生成的报告和文档节选。
