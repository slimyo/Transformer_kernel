# 构建、调用与测试

[课程入口](START.md) · [版本对应表](ROADMAP.md) · [原始记录索引](EVIDENCE.md)

**只读文档时**　执行 `bash scripts/offline.sh`，可选 `node tests/layout_page.js` 检查交互计算。另见 [R01–R08](lab/README.md) 的离线编译命令，不需要启动设备。下方的 GPU 对拍、性能和整模复测是独立步骤。

所有命令从项目根目录执行。优先使用激活后的 Linux CUDA 环境，确认 `python3`、`nvcc` 和目标卡正确。构建脚本不会下载依赖或安装系统软件。

## 1 选择入口

| 工作 | 环境 | 命令 |
|---|---|---|
| 核对现有结果与文档 | Python 3.10+ 标准库、Bash | `bash scripts/offline.sh` |
| 独立复核 [FlashDecoding 历史源码](../src/flashdecoding/versions/history/README.md) | 标准库可核对归档，实卡另需 sm_120 | `python3 -B scripts/fd_history.py verify`，再依次执行 `build e01` 和 `check e01` |
| 练习 CUDA 手写核 | C++17、NVCC，CMake 3.22+ 可选 | `bash practice/run.sh 00` |
| 编译、对拍全部主算子 | 下述实卡环境 | `bash scripts/check_gpu.sh all` |
| 统一构建三个算子 | C++20、CMake 3.22+、PyTorch、NVCC、CuTe 头 | `bash scripts/build.sh` |
| 三路计时和性能采样 | PyTorch、可选 CuTe DSL、有计数器访问权的 ncu | [第 8 章操作步骤](coding/C08_bench.md) |

## 统一构建与版本选择

三版 FlashAttention、分页解码和注意力前处理共用一份 `libflash_cute.so`。实测环境为 Linux、RTX 5070 Ti、Python 3.11、PyTorch 2.14.1+cu130、NVCC 13.0.88、CUTLASS 4.5.0、CMake 3.31.6。对拍 DSL 时另需 nvidia-cutlass-dsl，本次为 4.8.0。E06 的 FA 历史采样使用 NVCC 12.8，编译资源与本轮有区别。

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

ops = tk.get_ops(version="v2")       # v0、v1、v2 同一进程可并存
q,k,v,go = [torch.randn(2,97,64,device="cuda",dtype=torch.bfloat16) for _ in range(4)]
o,l2 = ops.flash_fwd(q,k,v,True)
dq,dk,dv = ops.flash_bwd(q,k,v,o,l2,go,True,True)
print(ops.flash_fwd.default._schema)
print(ops.paged_decode_fwd.default._schema)
print(ops.fused_qk_rmsnorm_mrope_paged_kv_quant_append_out.default._schema)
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

### 2.1 v0 的配置与限制

```python
from src.flashattention import flash_cute as fa
fa.set_fwd_config(bq=64,bk=64,stages=2,alias_q=True,smem_slack=0)
fa.set_fwd_config()   # 恢复默认，已经建立的 runner 不受影响
```

也可在导入前设置 `FA_FWD_KW="alias_q=1,smem_slack=0"`。C++ 为预编译实现，支持的 `(bq,bk)` 为 (32,32)、(64,32)、(64,64)、(128,64)、(128,128)。默认 64×64、两级，允许 1..3 级。实际申请为 `(Q行数+2×stages×bk)×128+smem_slack` 字节。超过目标设备的动态共享内存限制会发射失败，例如 128×128、三级采用默认余量时需要 113 KiB。请按 [DSL 的八组扫描配置](../src/flashattention/dsl/sweep_tiles.py#L16-L19) 起步。

- `reverse_blocks` 默认开启，仅用于因果。`ilp_reduce` 和 `lazy_rescale` 默认关闭。`alias_q` 默认关闭，开启时要求 bq=bk 且两级，Q 不独占空间。
- `smem_slack` 允许 0..1024 B，默认 1024。`use_swizzle=False` 只预编译了 64×64。C++ 始终保留安全谓词与零填充，关闭 `use_pred` 或 `zero_fill` 会报错。反向固定 64×64。
- [DSL](../src/flashattention/dsl/) 仍保留 JIT 构造和独立消融脚本。C++ 复用它的 Python 输入整理与 torch 参考函数，常规运行不需要安装 CuTe DSL。

### 2.2 E06 验证范围

[数值检查](../tests/flash_check.py) 对 32 组形状、掩码和幅值组合比较 O、L2 与三个梯度，另外检查五类非法输入、非默认流、FP32 自动求导。[接口检查](../tests/flash_api.py) 覆盖 22 组前向配置与掩码、非连续和未对齐视图、runner 复用、两条反向的全部 need 组合。可选 DSL 交叉检查在 B=2、197×259 上切换两种掩码和两种反向。三路驱动另测两条反向和完整八点矩阵，见[E06 复测](VALIDATION.md)。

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


### 2.4 v2 GQA 与变长前向

`get_ops()` 和 `set_version()` 默认选择 v2。`get_ops` 同时选择三个算子，`flash_cute.set_version` 只影响 FlashAttention。v0 保留原始训练核与配置扫描，v1 使用编译期选择的 K/V 流水和三次发射的融合反向，v2 在小因果网格分摊扫描，并增加 GQA 推理入口。已建立的训练计算图和 runner 保持创建时的版本。调用 `set_fwd_config(**kw)` 传入历史 tile 扫描参数时，显式使用 v0 的 Config 前向，清空参数后回到所选版本。v1、v2 手动反向有任意需求时一次计算三份梯度，`need` 决定返回哪些。

```python
import torch
from transformer_kernel import get_ops
from src.flashattention import flash_cute as fa

fa.set_version("v2")
def heads(n,h):
    return torch.randn(2,h,n,256,device="cuda",dtype=torch.bfloat16).transpose(1,2)

# chunked prefill，右下对齐。第 0 行可见 0..128。
q,k,v = heads(64,16), heads(192,2), heads(192,2)
o,z = fa.flash_prefill(q,k,v,causal=True)
assert o.shape == q.shape and z.shape == q.shape[:-1]

# 两个独立样本，packed 形状为 [T,H,D]。
q,k,v = heads(128,8)[0], heads(192,1)[0], heads(192,1)[0]
cq = torch.tensor([0,32,128],device="cuda",dtype=torch.int32)
ck = torch.tensor([0,64,192],device="cuda",dtype=torch.int32)
o,z = get_ops().flash_fwd(q,k,v,True,cu_seqlens_q=cq,cu_seqlens_k=ck,
                          max_seqlen_q=96,max_seqlen_k=128)
```

- 通过 `flash_prefill` 或 `get_ops("v2").flash_fwd` 调用宽头推理。支持 BF16 和 FP16，D 为 64、128 或 256。4D 使用 [B,N,H,D]，Hq 须为 Hkv 的整数倍，物理 KV 头为 `hq // (Hq // Hkv)`。末维步长 1，地址与实际参与寻址的外维跨度均按 16 B 对齐。核直接使用原始步长，输出为连续 O 和去掉 D 维的 FP32 L2。
- 4D 与打包模式默认右下对齐，条件为 `j <= i + Nk - Nq`。`bottom_right=False` 选左上对齐。3D 无前缀和时仍为 [B,N,D]，默认左上。无可见 key 的行输出 0 和负无穷 L2。训练反向仅覆盖 3D BF16 D64 左上对齐。
- 打包输入由调用方提供同设备、连续的 int32 前缀和，从 0 开始，单调不减，末项等于对应张量总 token 数。两组前缀和长度都是 B+1。最大长度为正且覆盖实际最长样本。允许批内样本长度为零，但两个打包张量本身均须非空。接口检查元数据，设备内检查边界，不在主机同步读取前缀和的值。无效前缀或过小的最大长度会导致输出未完整写入。

### 2.5 M2 同输入复测

[查看结果](M2.md) · [按版本定位源码与反例](../src/flashattention/EVOLUTION.md)

训练基准为三版 C++ 各绑定同一层 autograd 封装，直接调用显式反向。使用 Python 默认的分块 torch 反向会得到不同的结果。4D / packed 只测推理前向。测试环境 FlashInfer 0.7.4，预填充的首次运行可能需要额外的 JIT 编译时间。

在有空闲设备和计数器权限的环境执行。需提供 CuTe DSL、FlashInfer、Compute Sanitizer 和 Nsight Compute。使用同一份共享库，不要在三个独立进程之间重新编译。采样卡号按物理 GPU 编号填写，跨任务共享设备时先协调预约。

```bash
set -euo pipefail
mkdir -p runs
run=$(mktemp -d runs/fa.XXXXXXXX)
bash scripts/check_layout.sh
bash scripts/check_gpu.sh all
python3 -B tests/flash_api.py --dsl
python3 -B tests/attention_m2.py --out "$run/correctness.json"
bash scripts/sanitize_m2.sh "$run/san"
for mode in v1_split v1_fused v2_split v2_fused gqa
do
    bash scripts/profile_m2.sh "$mode" "$run/$mode.csv"
done
for mode in train prefill
do
    for trial in 0 1 2
    do
        python3 -B bench/attention_m2.py "$mode" --trial "$trial" --out "$run/${mode}_$trial.json"
    done
done
```

所有证据保留在指定的新目录。归档数据的离线复核运行 `bash scripts/offline.sh`，单独查看重算表格运行 `python3 -B scripts/m2_report.py`。

## 3 Paged GQA FlashDecoding

### 3.1 历史 E06 接口与分段复现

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

## 5 M3 版本选择与实卡复测

| 调用 | FlashAttention | FlashDecoding | 前处理 |
|---|---|---|---|
| `get_ops("v0")` | v0 | E06 | 每头一个块，只有返回值接口 |
| `get_ops("v1")` | v1 | v1 单查询 | 每头一个 warp，有预分配接口 |
| `get_ops()` 或 `get_ops("v2")` | v2 | v2 单查询或多查询 | 同 v1 |

**名字相同的两层选择**　`get_ops("v2")` 绑定的是算子实现，底层接口仍由调用者传入 S 和工作区。[M3 的 Paged("v2")](../bench/m3/decode.py) 在 `plan` 时选择 S、分配工作区，`run` 才执行。第 3 节旧驱动中的 `CuteBackend("v2")` 只选择 E06 的切分策略。复测前先记录实现、S、缓存格式与计时范围。以 B4、32/4 头、D128、128K、同型 BF16 为例，前者在 M3 选 70 段，后者选 13 段。

### 5.1 多查询

在源码根目录运行。页表是 int32 [B,页表宽度]，每行按逻辑页顺序存物理页号。历史长度包含本次草稿块。长度必须在已分配范围内，所有有效页号须合法。每个样本的 m 从 0 开始，可见长度为 L-M+m+1。需要常规草稿验证时保证 L≥M。v1/v2 允许页长 1、16、64 和组大小 1 到 16。D128、D256 支持 FP16 或 BF16，页池同型或 E4M3FN。默认 FP8 只量化页池。

```python
import torch
from transformer_kernel import get_ops
from bench.m3.decode import make, reference

a = make([129,1025], hq=8, hk=1, d=256, ps=1, fp8=True, m=2)
q = a["q"]                                      # [2,2,8,256]
o = torch.empty_like(q)
splits = 8
po = torch.empty(q.numel()*splits, dtype=torch.float32, device=q.device)
z = po.new_empty(po.numel()//q.shape[-1])
args = q, a["k_cache"], a["v_cache"], a["block_table"], a["kv_lens"], o, po, z, a["sm_scale"]
get_ops().paged_decode_fp8_fwd(*args, a["k_scale"], a["v_scale"], splits)
torch.testing.assert_close(o, reference(a), atol=.01, rtol=.01)
```

同型调用 `get_ops().paged_decode_fwd(*args, splits)`。传入 3D Q 时 M=1，4D Q 只用于 v2，M 取 1、2、4、8。张量同设备连续，向量缓冲区满足 16 B 对齐，输出与工作区相互独立且不覆盖输入。分段数 1 到 1024。FP32 工作区只作为临时存储，动态调度后的任务编号不等于原来的 (b,split)，也不能把 z 交给 E01 的自然对数合并。工作区可以在同流中复用。通过 [Paged](../bench/m3/decode.py) 先 plan 再 run 可免手工指定容量。

### 5.2 分离投影与预分配写回

```python
import torch
from transformer_kernel import get_ops, mrope_axis_mask
from bench.m3.prep import make

a = make(4,8,True)
x,wq,wk,pos,table,slots,k_pool,v_pool,hq,gate,eps,shift,rnd,ks,vs = a
qg,k,v = x.split((4096,256,256),dim=-1)           # 各行保留原投影行跨度
q_out = x.new_empty(4,8,256)
gate_out = torch.empty_like(q_out)
mask = mrope_axis_mask((16,8,8),interleaved=False)
write = get_ops().fused_qk_rmsnorm_mrope_paged_kv_quant_append_out
write(qg,wq,wk,pos,table,slots,k_pool,v_pool,q_out,gate_out,
      hq,gate,eps,shift,rnd,ks,vs,mask,k,v)
```

传整个 x 时省略末尾 k、v。分离时两者必须同时提供，形状 [T,Hkv×D]，各自的行跨度独立，列连续。输出为连续、16 B 对齐的 [T,Hq,D]，无 Gate 时传 [T,0,D]。写回调用返回 None。常规接口去掉 q_out、gate_out 参数并返回二者。表的可用类型为 FP32、BF16、FP16。三轴掩码以每个频率两位编码，默认 (11,11,10) 交错。连续模式按段取轴，交错模式按 SGLang 的 H/W 槽覆盖时间轴。位置、槽位和缓存要求见第 4 节。调用者须保证所有有效写入槽互异。

### 5.3 复测顺序

以下各步在同一个 shell 中执行。默认库位于 build/libflash_cute.so，若另有安装包，显式选择本轮构建产物。使用自定义构建目录时已设置的 TK_BUILD_DIR 会生效。

```bash
bash scripts/check_m3_layout.sh
bash scripts/check_gpu.sh all
export FLASH_CUTE_LIB="$(cd "${TK_BUILD_DIR:-build}" && pwd)/libflash_cute.so"
mkdir -p runs
run=$(mktemp -d runs/m3.XXXXXX)
python3 tests/m3_check.py ablation --out "$run/ablation.json"
bash scripts/sanitize_m3.sh "$run/san"
python3 bench/m3/run.py decode --out "$run/decode.jsonl"
python3 bench/m3/run.py prep --out "$run/prep.jsonl"
bash scripts/profile_m3.sh decode v2 "$run/v2_bf.csv"
bash scripts/profile_m3.sh decode v2 "$run/v2_fp.csv" --fp8
bash scripts/profile_m3.sh prep strong "$run/strong.csv" --fp8
```

测外部实现需要设备上可导入 FlashInfer、SGLang 与 sgl_kernel。先用 `--mode smoke` 检查适配，另加 `--mode learn` 可运行[教学矩阵](NAIVE.md)。矩阵默认轮换 12 轮。输出 JSONL 首行是环境，随后每行包含一个形状以及各实现的精度、冷缓存与图回放样本（同一算子重复 32 次，计时除以 32）。检查每项的 status，任何 unsupported、precision 或 error 都不能计作跑赢该后端。

### 5.4 复算与分段消融

在根目录运行 `python3 -B scripts/m3_report.py` 可从 [M3 记录](../records/m3/) 重算全表。`--write` 会更新 [实测报告](M3.md) 和两份演进表。运行 `python3 -B scripts/m3_schedule.py` 可离线检查所有权区间。两组实卡消融分别在 [D256](../bench/m3/splits.py) 和 [D128](../bench/m3/long_splits.py) 上固定物理池与输入，改变分段后重新对拍。

```bash
python3 -B bench/m3/splits.py --out d256-budgets.jsonl
python3 -B bench/m3/long_splits.py --out d128-budgets.jsonl
```

D128 的消融直接使用 H，结果用于选择分段，不是独立留出集。D256 的消融用 L32768 和页长 1、16，完整矩阵另含 128K、P64 和多查询。变长时使用图中的长度张量决定每个请求的实际分配，工作区上限由调用者给出的 `num_splits` 决定。

## 6 Qwen4 复现

运行前准备与 [实测版本](../records/qwen4/environment.md) 相符的环境，设置 `QWEN4_MODEL_PATH` 指向本地检查点，`SGLANG_REPO` 指向只读 SGLang 工作树。模型与第三方代码都不进版本库。只在已获使用权且复查空闲的设备上执行。共享机器须由调度端在整个进程树退出前持有同一把排他锁。以下命令假设已经完成调度，分别选择单卡或双卡。每次使用新的输出目录。

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$SGLANG_REPO/python"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export ARCH=120
bash scripts/check_gpu.sh all
export FLASH_CUTE_LIB="$PWD/build/libflash_cute.so"
out=$(mktemp -d)
```

未设置模型路径时，`all` 显式选择 `tests/qwen4_check.py --synthetic-weights`。它仍需 GPU，只能检查结构。正式三栈基准缺少模型就失败。`offline.sh` 只用标准库复算归档。默认构建保留历史编译条件，另有资源复核配置，仅在复核目录中切换冻结 FA 前向与 FD 的 ptxas 优化级别。

```bash
ARCH='80;89;90;120' TK_BUILD_DIR=build/audit bash scripts/build.sh
cmake -S . -B build/audit -DTK_AUDIT_SPILLS=ON
ARCH='80;89;90;120' TK_BUILD_DIR=build/audit bash scripts/check_gpu.sh all
```

### 6.1 单卡强基线与十层

`CUDA_VISIBLE_DEVICES` 设为一个物理卡号。采样时区必须和 Python 进程一致。预热、编译、页表规划与清扫 L2 都在事件窗外。计时时不要打开 NCU。

```bash
echo 'timestamp,index,util.gpu_pct,memory_mib,sm_clock_mhz,power_w,temp_c' > "$out/load.csv"
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" \
  --query-gpu=timestamp,index,utilization.gpu,memory.used,clocks.sm,power.draw,temperature.gpu \
  --format=csv,noheader,nounits -lms 100 >> "$out/load.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python3 -B -m bench.qwen4.prefill "$out/prefill.jsonl" --load "$out/load.csv"
kill "$monitor"
wait "$monitor" || true
trap - EXIT

for tp in 1 2; do
  for n in 4096 32768; do
    python3 -B -m bench.qwen4.tier1 "$out/tp$tp-$n.json" --tp "$tp" --length "$n"
    python3 -B -m bench.qwen4.tier1 "$out/grid$tp-$n.json" --tp "$tp" --length "$n" --grid
  done
done
python3 -B -m bench.qwen4.tier1 "$out/long.json" --tp 2 --length 131072
```

`--grid` 使用三轴时间与 32×32 空间网格，单测以短序列同时覆盖两种位置信息。128K 只为解码生成历史，不参与 A 表排名。每个 B=4 请求复制同一段已填充的真实前缀，末尾槽与新输入各自独立。M=2 用两行隐藏态模拟目标验证，MTP 注意力另测正确性，未模拟词表采样与接受率。

### 6.2 双卡 SGLang

把单卡可见性改为两张已预约的空卡，保持物理顺序为 0、1。四个命令串行执行，每次独立加载模型，`sitecustomize` 只在该子进程树的搜索路径中。整模脚本不启动 HTTP 服务。适配依赖固定版本的内部类与页池 API，升级 SGLang 时先重新核对 worker 轨迹。

```bash
export CUDA_VISIBLE_DEVICES=0,1
test -z "$(git --no-optional-locks -C "$SGLANG_REPO" status --porcelain)"
for route in tk triton flashinfer qsa; do
  python3 -B bench/qwen4/whole.py "$route" "$out/$route.json"
done
test -z "$(git --no-optional-locks -C "$SGLANG_REPO" status --porcelain)"
```

`--eager` 用于定位图捕获问题。对照时三个稠密进程必须使用相同模式。只接受单请求无前缀整段预填充。不要把本脚本作为线上分块、跨请求前缀复用或多模态服务的替换入口。


脚本给四组进程统一传入 64 MiB 的 FlashInfer 工作区上限。默认 384 MiB 的首次尝试在 8K 输入时无法再分配 PLE 所需的 128 MiB。这里保持原始视觉权重、整段长度和注意力语义，压缩静态保留空间。其他并发或上下文长度须重新估计该预算。

若需复算双卡显存峰值，沿用 6.1 的采样命令，将设备列表换成双卡，单独保存在新文件。读取每个整模 JSON 中的 `started` 到 `ended`，按物理卡分别对窗口内的 `memory_mib` 取最大值。它包含模型加载与图捕获期间的显存，采样间隔内更短的瞬时分配可能漏掉。输出文本和 ID 直接来自本地引擎。无卡复核用 `python3 -I -S -B scripts/m4_report.py`，加 `--write` 会重建 M4 文档和首页的标记区。
