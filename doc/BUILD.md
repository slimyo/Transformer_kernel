# 构建、调用与测试

所有命令从项目根目录执行。优先使用激活后的 Linux CUDA 环境，确认 `python3`、`nvcc` 和目标卡正确。构建脚本不会下载依赖或安装系统软件。

## 1 选择入口

| 工作 | 环境 | 命令 |
|---|---|---|
| 核对现有结果与文档 | Python 3.10+ 标准库、Bash | `bash scripts/offline.sh` |
| 练习 CUDA 手写核 | C++17、NVCC，CMake 3.22+ 可选 | `bash practice/run.sh 00` |
| 编译、对拍全部主算子 | 下述实卡环境 | `bash scripts/check_gpu.sh all` |
| 单独构建 C++ FlashAttention | C++17、NVCC、CuTe 头 | `bash scripts/build.sh` |
| 三路计时和性能采样 | PyTorch、可选 CuTe DSL、有计数器访问权的 ncu | [第 8 章操作步骤](coding/C08_bench.md) |

本次实测在一张 RTX 5070 Ti 上完成，指定物理卡 1 后进程内看到的是 cuda:0。C++ 前向/反向用 NVCC 12.8.61、CUTLASS 4.5.0 头文件，CMake 3.31.6 和直接 nvcc 两条构建路径均验证。PyTorch 2.14.1+cu130 的扩展使用 NVCC 13.0.88。Python 3.11，FlashInfer 0.7.4，原 DSL 对照使用 nvidia-cutlass-dsl 4.8.0，NCU 2025.1。目标为 sm_120。其他 GPU 需各自核对指令和编译支持，练习区的架构设置独立于主项目。

```bash
# 激活装有 PyTorch 的环境后，先运行 nvidia-smi 确认可用卡。
export PYTHON="$(command -v python3)"
export CUDA_VISIBLE_DEVICES=0  # 示例，按实际情况修改
# 需要手动指定工具链时，设置 CUTLASS_INC 和 TORCH_CUDA_HOME。
nvidia-smi -L
nvcc --version
python3 -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name())'
bash scripts/check_gpu.sh all
```

`CUTLASS_INC` 必须包含 `cute/tensor.hpp`。未设置时脚本尝试从 FlashInfer 包获取。PyTorch 扩展还需要 setuptools 与可用的 C++ 编译器，推荐使用 ninja。`TORCH_CUDA_HOME` 仅在编译 PyTorch 扩展的子 shell 生效，未指定时优先尝试 PyTorch 环境中的 `nvidia/cuXX` 工具链。保留 PyTorch 自带版本检查。切换环境后在干净副本重新构建，避免误读旧共享库或 CMake 缓存。

## 2 FlashAttention 的接口

```bash
bash scripts/check_gpu.sh flash
python3 -B - <<'PY'
import torch
from src.flashattention.flash_cute import forward, attention
q,k,v = [torch.randn(2,n,64,device="cuda",dtype=torch.bfloat16,requires_grad=True)
         for n in (70,130,130)]
out,lse2 = forward(q,k,v,causal=True)
y = attention(q,k,v,causal=True)
assert torch.equal(out,y)
y.float().sum().backward()
print(out.shape,lse2.shape,q.grad.shape,k.grad.shape,v.grad.shape)
PY
```

- [接口](../src/flashattention/flash_cute.py) 要求 Q 为 `[B,Nq,64]`，K、V 为 `[B,Nk,64]`。B 表示独立序列数，可折叠同头数的批次和头。三者必须为同卡、连续、16 字节对齐的 BF16，行数为正，B 在 1–65535。没有任意 mask、dropout、变长批页表或内置 GQA 映射。
- `forward` 返回 BF16 O 与 FP32 的 `log2(sum(exp(score)))`。普通反向请用 `attention`，只返回 O，支持一阶梯度。计算采用固定 1/8 缩放。矩形因果按左上角 j≤i 对齐。若是单个新增 token 要看完整已提交历史，须先确定可见范围。
- [根 CMake](../CMakeLists.txt) 输出 `build/libflash_cute.so`。脚本优先 CMake，缺少时直接调用 nvcc。`FLASH_CUTE_LIB` 可在导入前显式指定另一份库，对照不同构建要另启进程。外部 C 接口直接使用指针，请通过 Python 包装器校验。
- [数值检查](../tests/flash_check.py) 包含 32 组形状、掩码及幅值组合，另查 5 种错误输入、非默认流和参考梯度。[小型同步检查](../tests/check_tiles.py) 取 197×259 的两种掩码。以下命令检查自有核，运行时可按工具版本选择名称过滤。

```bash
compute-sanitizer --tool memcheck --error-exitcode 1 python3 -B tests/flash_check.py
compute-sanitizer --tool racecheck --error-exitcode 1 python3 -B tests/check_tiles.py
compute-sanitizer --tool synccheck --error-exitcode 1 python3 -B tests/check_tiles.py
```

对应本次的 [memcheck](../records/flashattention/memcheck_fixed.log)、[racecheck](../records/flashattention/racecheck_fixed.log)、[synccheck](../records/flashattention/synccheck_fixed.log) 仅说明覆盖到的用例未报错。单缓冲反向对照可以在临时副本复建，保留原项目不变。

```bash
work=$(mktemp -d)
mkdir -p "$work/tests" "$work/bench"
cp CMakeLists.txt "$work/"
cp -r src scripts "$work/"
cp tests/flash_check.py "$work/tests/"
cp bench/flashattention.py "$work/bench/"
( cd "$work" && patch -p0 ) < records/flashattention/single-buffer.patch
( cd "$work" && unset FLASH_CUTE_LIB && bash scripts/build.sh && python3 -B bench/flashattention.py --dsl --out baseline.json )
```

## 3 Paged GQA FlashDecoding

```bash
bash scripts/check_gpu.sh decode
mkdir -p runs
run=$(mktemp -d runs/fd.XXXXXX)
python3 -B bench/flashdecoding/focus.py --out "$run/focus.json"
bash scripts/profile.sh "$run/focus.csv" decode
```

[适配器](../bench/flashdecoding/correctness.py#L255) 使用 `CuteBackend("v2")`，先 `plan(inp)`，随后 `run(inp)`。Q 与 O 连续排列为 `[B,Hq,D]`。K、V 按 `[pages,page_size,Hkv,D]` 排列，D 为 128 或 256，page_size 为 16 或 64，查询头数是 KV 头数的整数倍，组大小在 1–8。Q/O 为 BF16 或 FP16，KV 同型或 E4M3FN。后者还要给出 K、V 各自的每张量比例。只在有效长度为正的请求上使用。

上层提供同设备连续 int32 页表和长度，确保每个有效页号存在、历史长度不超分配，并提供足够的 FP32 工作区。split 在 1–256 之间。不要传入未校验的指针或页表。`run` 复用 out，保留结果时需 clone。`torch.compile` 的 Meta 注册只描述张量接口，无法检查实际页号。

扩展矩阵耗时更长，以下为可选入口。每次换一个 tag，旧驱动会替换 `runs/results` 下同名 JSON。检查各后端的 `correctness`、`speed_ref_only` 和非空 points。脚本正常退出不能单独证明所有后端合格。

```bash
tag=trial_$(date +%s)
python3 -B bench/flashdecoding/bench.py --tag "${tag}_bf" --suite bf16_fp16_full --backends cute_v2
python3 -B bench/flashdecoding/bench.py --tag "${tag}_fp8" --suite fp8_full --backends cute_v2
```

[后端图循环](../bench/flashdecoding/sglang_backend_v2.py) 需要匹配版本的 SGLang 与 FlashInfer，`SGLANG_PY` 可指向含 sglang 包的目录。本次保留历史对照，没有重跑外部服务或全矩阵。

## 4 融合算子与历史 UVA 案例

```bash
bash scripts/check_gpu.sh fused
mkdir -p runs
run=$(mktemp -d runs/fused.XXXXXX)
python3 -B bench/rms/bench.py --impl custom --out "$run/rms.json"
python3 -B bench/rope/bench.py --impl custom --out "$run/rope.json"
```

`qwen4_custom_ops._C` 通过 torch.ops 加载。RMSNorm 原位更新输入与残差，要求末维为正且为 8 的倍数。旋转核的快路径针对 256 维头的前 64 维，使用匹配的轴配置和三角表。向量化调用需保证地址对齐。本次对两者重编译并运行正确性，表中的融合性能来自历史记录。

[旧版 QSA](../src/qsa_uva/) 和 [微基准](../bench/qsa_uva/) 只供研究单行交换和跨流依赖。依赖其对应的 SGLang、压缩 KV 格式、映射锁页主存与匹配的本地库接口。[回绕反例](coding/C07_fusion.md) 已知多行或回滚场景可能读错，未纳入一键 GPU 检查。不要将修订版库混入旧接口，也不要用这一支验证服务正确性。
