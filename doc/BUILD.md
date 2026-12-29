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

构建与验证在一张 RTX 5070 Ti 上完成，指定物理卡 1 后进程内看到的是 cuda:0。C++ 前向/反向用 NVCC 12.8.61、CUTLASS 4.5.0 头文件，CMake 3.31.6 和直接 nvcc 两种构建均已验证。PyTorch 2.14.1+cu130 的扩展使用 NVCC 13.0.88。Python 3.11，FlashInfer 0.7.4，原 DSL 对照使用 nvidia-cutlass-dsl 4.8.0，NCU 2025.1。目标为 sm_120。其他 GPU 需各自核对指令和编译支持，练习区的架构设置独立于主项目。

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

[历史计时](FLASH_RESULTS.md)、[memcheck](../records/flashattention/memcheck_fixed.log)、[racecheck](../records/flashattention/racecheck_fixed.log) 与 [synccheck](../records/flashattention/synccheck_fixed.log) 归属原 C++ 版本。[归档快照](../tests/fixtures/20261227/) 保留已被替换的文件，未改动的 DSL 与 CMake 从主目录取。离线报告仍校验采集时记录的哈希。复建旧单缓冲对照请在临时副本运行，若复建双缓冲则跳过 patch。

```bash
work=$(mktemp -d)
cp CMakeLists.txt "$work/"
cp -r src scripts "$work/"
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

## 4 融合算子与历史 UVA 案例

```bash
bash scripts/check_gpu.sh fused
mkdir -p runs
run=$(mktemp -d runs/fused.XXXXXX)
python3 -B bench/rms/bench.py --impl custom --out "$run/rms.json"
python3 -B bench/rope/bench.py --impl custom --out "$run/rope.json"
```

`qwen4_custom_ops._C` 通过 torch.ops 加载。RMSNorm 原位更新输入与残差，要求末维为正且为 8 的倍数。旋转核的快路径针对 256 维头的前 64 维，使用匹配的轴配置和三角表。向量化调用需保证地址对齐。[本轮验证](VALIDATION.md) 包含两项算子的正确性和独立计时原件，历史对照仍保留原采样版本。

[旧版 QSA](../src/qsa_uva/) 和 [微基准](../bench/qsa_uva/) 只供研究单行交换和跨流依赖。依赖其对应的 SGLang、压缩 KV 格式、映射锁页主存与匹配的本地库接口。[回绕反例](coding/C07_fusion.md) 已知多行或回滚场景可能读错，未纳入一键 GPU 检查。不要将修订版库混入旧接口，也不要用这一支验证服务正确性。
