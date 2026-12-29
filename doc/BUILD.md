# 构建、调用与测试

所有命令从项目根目录执行。优先使用激活后的 Linux CUDA 环境，确认 `python3`、`nvcc` 和目标卡正确。构建脚本不会下载依赖或安装系统软件。

## 1 选择入口

| 工作 | 环境 | 命令 |
|---|---|---|
| 核对现有结果与文档 | Python 3.10+ 标准库、Bash | `bash scripts/offline.sh` |
| 练习 CUDA 手写核 | C++17、NVCC，CMake 3.22+ 可选 | `bash practice/run.sh 00` |
| 编译、对拍全部主算子 | 下述实卡环境 | `bash scripts/check_gpu.sh all` |
| 统一构建三个算子 | C++20、CMake 3.22+、PyTorch、NVCC、CuTe 头 | `bash scripts/build.sh` |
| 三路计时和性能采样 | PyTorch、可选 CuTe DSL、有计数器访问权的 ncu | [第 8 章操作步骤](coding/C08_bench.md) |

## 统一构建与版本选择

M1 的 CUDA 核共用一份 `libflash_cute.so`。实测环境为 Linux、RTX 5070 Ti、Python 3.11、PyTorch 2.14.1+cu130、NVCC 13.0.88、CUTLASS 4.5.0、CMake 3.31.6。对拍 DSL 时另需 nvidia-cutlass-dsl，本次为 4.8.0。E06 的 FA 历史采样使用 NVCC 12.8，编译资源与本轮有区别。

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

`CUTLASS_INC` 指向包含 `cute/tensor.hpp` 的目录，可从 FlashInfer 包自动定位。脚本按 `TORCH_CUDA_HOME`、`CUDA_HOME`、PyTorch 环境的 `nvidia/cuXX` 和系统 PATH 查找工具链。PyTorch 与 NVCC 的 CUDA 主版本需相同。首次配置默认取当前卡的计算能力。指定物理卡后，进程内的首卡为 cuda:0。更换工具链或架构请另选构建目录。无可见卡时默认编译下列四种架构。

```bash
# 以下两种方式任选。多架构的 CUDA Toolkit 需要支持 sm_120，例如 CUDA 12.8 或 13.0。
ARCH='80;89;90;120' TK_BUILD_DIR=build/fat bash scripts/build.sh
python3 -m pip wheel --no-build-isolation --no-deps -w runs/wheels .
```

仅构建 wheel 时仍需用 pip 安装生成的文件。从源码树运行时，默认载入 `build/libflash_cute.so`，也可以导出 `FLASH_CUTE_LIB="$PWD/build/fat/libflash_cute.so"`。安装 wheel 后从源码树外导入 `transformer_kernel` 即可。wheel 包含 torch.ops 接口，DSL 对拍和教学脚本保留在源码树中。

```python
import torch
import transformer_kernel as tk

ops = tk.get_ops(version="v0")       # 不传版本也使用 v0
q,k,v,go = [torch.randn(2,97,64,device="cuda",dtype=torch.bfloat16) for _ in range(4)]
o,l2 = ops.flash_fwd(q,k,v,True)
dq,dk,dv = ops.flash_bwd(q,k,v,o,l2,go,True,True)
print(torch.ops.transformer_kernel.flash_fwd.default._schema)
print(torch.ops.cute_flashdecoding.paged_decode_fwd.default._schema)
print(torch.ops.transformer_kernel.fused_qk_rmsnorm_mrope_paged_kv_quant_append.default._schema)
```

手动梯度走显式 `flash_bwd`。可微接口和配置扫描仍使用下一节的 `flash_cute.py`。解码沿用 `torch.ops.cute_flashdecoding` 中的同型和 E4M3 接口。`CuteBackend("v2")` 的参数表示历史分段策略，与源码版本 v0 是两个维度。Ampere 缺少 E06 的 E4M3 转半精度指令，多架构构建仅在生成目录引入[兼容分支](../src/flashdecoding/fp8_conversion.cuh)，封存文件不变。

## 2 按 DSL 接口调用 CuTe C++

```bash
bash scripts/check_layout.sh             # 只在 CPU 跑 CuTe 分区，仍需 NVCC 与 CUTLASS_INC
bash scripts/check_gpu.sh flash          # 构建、FP32 对拍、接口及缓冲复用测试
python3 -B tests/flash_api.py --dsl      # 可选，额外编译 DSL 原核做交叉检查
```

[Python 接口](../src/flashattention/flash_cute.py) 使用与 [DSL 包装层](../src/flashattention/dsl/flash_attn_autograd.py) 相同的公开函数名。调用代码从 `forward` 迁移到 `flash_fwd_cute`，从 `attention` 迁移到 `flash_attn_func`。C 导出名及参数也已更新，请重新构建共享库，并在新 Python 进程中导入。

```bash
python3 -B - <<'PY'
import torch
from src.flashattention import flash_cute as fa

q,k,v = [torch.randn(2,n,64,device="cuda",dtype=torch.bfloat16,requires_grad=True)
         for n in (70,130,130)]
o,l2 = fa.flash_fwd_cute(q,k,v,is_causal=True)
run,buffer,z = fa.make_fwd_runner(q,k,v,is_causal=True)
run()
assert torch.equal(o,buffer) and torch.equal(l2,z)
fa.use_cute_bwd()                      # 切换到 C++ 分离反向；fused=True 选融合版
y = fa.flash_attn_func(q,k,v,causal=True)
y.float().sum().backward()
dq,dk,dv = fa.flash_bwd_cute(q,k,v,o,l2,torch.ones_like(o),True,need=(True,False,False))
assert torch.equal(q.grad,dq) and dk is dv is None
print(y.shape,l2.shape,dq.shape)
PY
```

| 约定 | 具体行为 |
|---|---|
| 输入 | 同卡 CUDA BF16。Q 为 [B,Nq,64]，K、V 为 [B,Nk,64]，B 可折叠 batch 与头，取值 1..65535，行数为正。非连续或起始地址未按 16 B 对齐的视图会整理为副本 |
| 前向 | 缩放 1/8，左上因果 j≤i。`flash_fwd_cute` 返回 BF16 O 和 FP32 L2=log₂∑exp(score)。没有任意掩码、dropout 或内置 GQA |
| runner | `make_fwd_runner` 返回 `(run,O,L2)`，运行前输出缓冲未初始化。重复执行复用地址和创建时的配置，输入整理过时原始视图的后续修改不会自动同步 |
| 自动求导 | `flash_attn_func` 只返回 O，支持一阶梯度。默认与 DSL 一样使用分块 torch 反向。`use_cute_bwd(fused=True)` 使用 FP32 原子加，`use_torch_bwd()` 恢复参考。前向时将反向选项绑定到该图 |
| 手动反向 | `flash_bwd_cute`、`flash_bwd_cute_fused` 接收 Q,K,V,O,L2,dO 和 is_causal，关键字 `need` 控制三个返回项，未请求的为 None。dK/dV 共用计算路径 |
| 接入外部实现 | `set_backward_impl(fn)` 要求接收 L2 和 need，`use_reference_bwd(fn)` 会将 L2 转成自然对数 LSE 再调用参考 |
| 流与构建 | 使用 Q 所在设备的 PyTorch 当前流。跨流复用缓冲要安排依赖和生存期。默认加载 `build/libflash_cute.so`，可在导入前用 `FLASH_CUTE_LIB` 指定另一路径 |

### 2.1 配置与限制

```python
from src.flashattention import flash_cute as fa
fa.set_fwd_config(bq=64,bk=64,stages=2,alias_q=True,smem_slack=0)
fa.set_fwd_config()   # 恢复默认，已经建立的 runner 不受影响
```

也可在导入前设置 `FA_FWD_KW="alias_q=1,smem_slack=0"`。C++ 为预编译实现，支持的 `(bq,bk)` 为 (32,32)、(64,32)、(64,64)、(128,64)、(128,128)。默认 64×64、两级，允许 1..3 级。实际申请为 `(Q行数+2×stages×bk)×128+smem_slack` 字节。超过目标设备的动态共享内存限制会发射失败，例如 128×128、三级采用默认余量时需要 113 KiB。请按 [DSL 的八组扫描配置](../src/flashattention/dsl/sweep_tiles.py#L16-L19) 起步。

- `reverse_blocks` 默认开启，仅用于因果。`ilp_reduce` 和 `lazy_rescale` 默认关闭。`alias_q` 默认关闭，开启时要求 bq=bk 且两级，Q 不独占空间。
- `smem_slack` 允许 0..1024 B，默认 1024。`use_swizzle=False` 只预编译了 64×64。C++ 始终保留安全谓词与零填充，关闭 `use_pred` 或 `zero_fill` 会报错。反向固定 64×64。
- [DSL](../src/flashattention/dsl/) 仍保留 JIT 构造和独立消融脚本。C++ 复用它的 Python 输入整理与 torch 参考函数，常规运行不需要安装 CuTe DSL。

### 2.2 验证范围

[数值检查](../tests/flash_check.py) 对 32 组形状、掩码和幅值组合比较 O、L2 与三个梯度，另外检查五类非法输入、非默认流、FP32 自动求导。[接口检查](../tests/flash_api.py) 覆盖 22 组前向配置与掩码、非连续和未对齐视图、runner 复用、两条反向的全部 need 组合。可选 DSL 交叉检查在 B=2、197×259 上切换两种掩码和两种反向。三路驱动另测两条反向和完整八点矩阵，见[本轮复测](VALIDATION.md)。

复测还从 DSL 目录运行原有四套测试。完成 C++ 编译后，额外运行这些脚本需要 CuTe DSL 环境。

```bash
( set -e; cd src/flashattention/dsl; for test in test_flash_attn*.py; do python3 -B "$test"; done )
```

[同步检查](../tests/check_tiles.py) 还覆盖 Q 借槽、单级与三级、分离与融合反向。下列过滤器适用于这里使用的 Compute Sanitizer 版本。

```bash
filters=(--kernel-name kns=flash_fwd --kernel-name kns=flash_grad --kernel-name kns=row_delta)
compute-sanitizer --tool memcheck --error-exitcode 1 "${filters[@]}" python3 -B tests/flash_check.py
compute-sanitizer --tool racecheck --error-exitcode 1 "${filters[@]}" python3 -B tests/check_tiles.py
compute-sanitizer --tool synccheck --error-exitcode 1 "${filters[@]}" python3 -B tests/check_tiles.py
```

### 2.3 还原历史实验

[历史计时](FLASH_RESULTS.md)、[memcheck](../records/flashattention/memcheck_fixed.log)、[racecheck](../records/flashattention/racecheck_fixed.log) 与 [synccheck](../records/flashattention/synccheck_fixed.log) 归属原 C++ 版本。[归档快照](../tests/fixtures/20261227/) 保留已被替换的文件，CMake 与原构建脚本在快照中，未变的 DSL 从主目录取。离线报告仍校验采集时记录的哈希。复建旧单缓冲对照请在临时副本运行，若复建双缓冲则跳过 patch。

```bash
work=$(mktemp -d)
cp -rL src "$work/"
cp -r tests/fixtures/20261227/. "$work/"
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

[输入生成器](../bench/flashdecoding/correctness.py) 在 FP32 张量上原位缩放，E4M3 用最小、最大值求绝对峰值。B=8、L=131072、Hkv=4、D=256 时单份 K 的 FP32 临时张量约 4 GiB。这样可省掉一次同尺寸的临时分配。[一致性检查](../tests/decode_inputs.py) 和旧生成器逐字节核对缓存、比例、页表，已纳入 `check_gpu.sh decode`。

以下命令先测两份全矩阵，再用两份专项矩阵隔离分段策略。每次换一个 tag，驱动会替换 `runs/results` 下同名 JSON。检查各后端的 `correctness`、`speed_ref_only` 和非空 points。脚本正常退出不能单独证明所有后端合格。

```bash
tag=trial_$(date +%s)
python3 -B bench/flashdecoding/bench.py --tag "${tag}_bf" --suite bf16_fp16_full --backends cute_v2
python3 -B bench/flashdecoding/bench.py --tag "${tag}_fp8" --suite fp8_full --backends cute_v2
python3 -B bench/flashdecoding/bench.py --tag "${tag}_split" --suite v1_d128_regression --backends cute_v1 cute_v2
python3 -B bench/flashdecoding/bench.py --tag "${tag}_split_fp8" --suite fp8_e00 --backends cute_v1 cute_v2
```

[后端图循环](../bench/flashdecoding/sglang_backend_v2.py) 需要匹配版本的 SGLang 与 FlashInfer，`SGLANG_PY` 可指向含 sglang 包的目录。执行 `python3 -B bench/flashdecoding/sglang_backend_v2.py` 会写入 `runs/results/E05c_sglang_32l_cg.json`，请使用干净的运行目录。复测八点在同一份输入上重复调用 32 层，用 FlashInfer TC 比较末次输出。该测量未覆盖完整模型或外部服务。

## 4 Qwen4 注意力前处理 v0

[CUDA 接口](../src/fused_ops/versions/v0_block_smem_naive_fused/append.cu) 的 `fused_qk_rmsnorm_mrope_paged_kv_quant_append` 按头读取 [T,W] 的 BF16/FP16 投影视图。W 为 `((1+has_gate)×Hq+2×Hkv)×D`，列连续，行跨度至少为 W。D 为 128 或 256。权重 [D] 两份，匹配 X 精度或同为 FP32。Gate 在每个 Q 头之后，无 Gate 时返回 [T,0,D]。

`positions` 是 int32 或 int64 的 [T] 或 [3,T]，有效位置须落在 FP32 旋转表 [L,64] 内。`out_cache_loc[T]` 指向 [P,S,Hkv,D] 或 [P×S,Hkv,D] 页池中的物理行，负值和超容量值跳过写入。非负有效槽须互异，各个输出池与输入不能重叠。除 X 外均为同设备连续张量。E4M3 池的 K/V 比例为各自反量化使用的正数，归一化默认 eps=1e-6、shift=1，转回激活精度后做旋转。

```bash
bash scripts/check_gpu.sh fused
mkdir -p runs
run=$(mktemp -d runs/prep.XXXXXX)
python3 -B tests/fused_check.py --out "$run/check.json"
python3 -B bench/fused_ops/bench.py --out "$run/bench.json"
bash scripts/profile.sh "$run/ncu.csv" append
bash scripts/sanitize.sh "$run/sanitizer"  # 三个算子各跑三种检查
```

[源码走读](coding/C07_fusion.md) · [基准与 FP32 参考](../bench/fused_ops/correctness.py) · [三算子 v0 记录](M1.md)
