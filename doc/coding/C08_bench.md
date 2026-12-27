# 第 8 章 如何证明一次优化有效（源码走读）

[学习目录](../START.md)　·　[本章概念](../study/S08_bench.md)　·　[上手笔试](../../practice/README.md)

## 1 从命令走到一行可复查的数字

本篇有两条路线。没有 GPU 时，直接复算本次记录。已按[构建指南](../BUILD.md) 编译完成，可以新建独立目录再测。目标是从一行表格找到它的原始事件、误差检查、源码和对应的 NCU 行。

```bash
bash scripts/offline.sh
python3 -I -S -B scripts/flash_report.py
python3 -I -S -B scripts/decode_report.py
python3 -I -S -B scripts/measure.py
```

三条 Python 命令只写标准输出，依次对应 [FlashAttention](../FLASH_RESULTS.md)、[FlashDecoding 主形状复测](../DECODE_FOCUS.md)、[历史测量](../DECODE_RESULTS.md)。下面的实卡命令假定 python3 在激活的 PyTorch 环境里。输出统一放到新目录。

```bash
mkdir -p runs
run=$(mktemp -d runs/bench.XXXXXX)
python3 -B tests/flash_check.py --out "$run/fa_check.json"
python3 -B tests/decode_check.py --out "$run/fd_check.json"
python3 -B bench/flashattention.py --dsl --out "$run/fa.json"
python3 -B bench/flashdecoding/focus.py --out "$run/fd.json"
```

旧 DSL 是可选对照，没装时去掉 `--dsl` 即可做 C++ 与 SDPA 两路对照。缺少一列的输出不能冒充三路归档。全部命令在同一个 shell 内执行，上一条失败应先查错误。

## 2 FlashAttention 的时间是哪一段

[bench/flashattention.py · 23–33](../../bench/flashattention.py#L23-L33)

```python
def backends(with_dsl):
    def torch_op(q,k,v,c):
        return sdpa(q[:,None],k[:,None],v[:,None],is_causal=c)[:,0]
    ops = {"cpp":fc.attention, "sdpa":torch_op}
    if with_dsl:
        sys.path.insert(0,str(ROOT/"src/flashattention/dsl"))
        import flash_attn_autograd as legacy
        legacy.set_fwd_config()
        legacy.use_cute_bwd(fused=True)
        ops["dsl"] = legacy.flash_attn_func
    return ops
```

PyTorch 端增加一个单头维度，SDPA 自动选底层实现。老版 [CuTe DSL 包装器](../../src/flashattention/dsl/flash_attn_autograd.py) 打开了融合反向。C++ 使用 `fc.attention`。三者的输入同为 `[B,N,64]`，因果参数保持一致。为了复现此表，不能擅自强制指定 SDPA 的内部后端。

[tests/flash_check.py · 63–70](../../tests/flash_check.py#L63-L70)

```python
def err(a,b):
    return float((a.detach().float()-b).abs().amax())
stats = dict(o_abs=err(out,ref[0]), lse2_abs=None if logs is None else err(logs,ref[1]),
             grad_rel=[err(a,b)/(float(b.abs().amax()) + 1e-3) for a,b in zip(grads,ref[2:])])
lim = .1 if gain > 1 else .05
if not (stats["o_abs"] <= .02 and (logs is None or stats["lse2_abs"] <= .005)
        and all(x < lim for x in stats["grad_rel"])):
    raise AssertionError((name, xs[0].shape, xs[1].shape, causal, stats))
```

先确认越界、NaN、超阈值都会使对应检查失败。输出用绝对差，梯度比较的是最大绝对差除以该参考张量最大绝对值加 0.001。大幅值专项放宽到 0.1，普通输入是 0.05。`logs is None` 用于未返回 LSE 的对照后端。[入口循环](../../bench/flashattention.py#L107-L116) 做完该点全部检查才进入计时。

[bench/flashattention.py · 55–62](../../bench/flashattention.py#L55-L62)

```python
    for i in range(30):
        for name in names[i%len(names):] + names[:i%len(names)]:
            start.record()
            step(ops[name],xs,g,causal,train)
            stop.record()
            stop.synchronize()
            data[name].append(start.elapsed_time(stop)*1000)
return {name:dict(us=times,median_us=st.median(times)) for name,times in data.items()}
```

`i=0,1,2` 轮换谁先跑。一次事件对中仅有一次 step，若 `train=True`，step 内包含前向创建的计算图和 autograd 求梯度。`elapsed_time` 的原始单位为毫秒，乘 1000 才是表里的微秒。这里不计优化器更新。

手工核对表格最后一行时，先取每进程的中位数。以下代码可离线运行。

```bash
python3 -B - <<'PY'
from scripts.flash_report import load
from statistics import median
runs=load()[2:]
for phase in ("fwd","fwd_bwd"):
    values=[median(r["points"][-1][phase]["cpp"]["us"]) for r in runs]
    print(phase, values, round(median(values),2))
PY
```

输出末列应分别是 1609.92 和 7842.51。`pass0/1` 属于单缓冲反向，不能算进最终版。想重建单缓冲，请在单独副本按[构建指南](../BUILD.md) 应用差异文件。

## 3 Decode 为什么单独开一个驱动

[bench/flashdecoding/focus.py · 16–25](../../bench/flashdecoding/focus.py#L16-L25)

```python
ref = paged_gqa_decode_ref(inputs)
runner = CuteBackend("v2")
runner.plan(inputs)
check = check_close(runner.run(inputs), ref, torch.bfloat16)
if not check["passed"]:
    raise ValueError(check)
for _ in range(10):
    flush.zero_()
    runner.run(inputs)
torch.cuda.synchronize()
```

`focus.py` 只复测 B=4、L=131072、32/4 头、D=128、16 行一页的两种 KV 格式。最大长度决定分段，plan 只做一次。计时前后都用同一份按页表展开的 FP32 参考检查。看到日志里误差为 0.007812 而 atol 只有 0.001 时，还要看 [check_close](../../bench/flashdecoding/correctness.py#L354-L361) 的 rtol 和参考幅值。

[bench/flashdecoding/focus.py · 36–46](../../bench/flashdecoding/focus.py#L36-L46)

```python
    us=[]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(30):
        flush.zero_()
        start.record()
        actual=runner.run(inputs)
        end.record()
        end.synchronize()
        us.append(start.elapsed_time(end)*1000.)
    result.update(us=us, median_us=statistics.median(us))
result["post"]=check_close(actual, ref, torch.bfloat16)
```

`flush.zero_()` 排在 start 之前，与主核在同一流。每次同步结束事件后才读时间。它按 BF16 然后 E4M3 的固定顺序测一次进程。这个入口适合快速检查主形状。要检查短序列和其他基线，可再读 [bench 的形状矩阵与计时](../../bench/flashdecoding/bench.py#L40-L126)。

## 4 怎样用 Nsight Compute 抓对核

在上面的 shell 继续执行。需要可读取设备性能计数器的 ncu。若权限受限，先用随附 CSV 学习，不能把缺失项补成零。

```bash
bash scripts/profile.sh "$run/fa.csv" flash
bash scripts/profile.sh "$run/fd.csv" decode
```

[采集脚本](../../scripts/profile.sh) 使用 `--profile-from-start off`，只分析显式打开的区间。FlashAttention 的入口在 [profile](../../bench/flashattention.py#L65-L78)，只抓 B=1、N=4096、因果的一次前向及反向。Decode 在预热完成后按格式分别划出两个区间。

[bench/flashdecoding/focus.py · 28–34](../../bench/flashdecoding/focus.py#L28-L34)

```python
if profile:
    flush.zero_()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    actual = runner.run(inputs)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
```

打开 [FlashAttention CSV](../../records/flashattention/ncu2.csv) 可以看见进程连接提示，接着才是表头和单位行。示例用 Python 按列名取值，避免模板参数里的逗号被误当作字段分隔符。

```bash
python3 -B - <<'PY'
import csv
for path in ('records/flashattention/ncu2.csv','records/flashdecoding/focus.csv'):
    with open(path) as f:
        units,*rows = csv.DictReader(x for x in f if x.startswith('"'))
    assert units['gpu__time_duration.sum']=='ns'
    for r in rows:
        print(r['Kernel Name'].split('(')[0],
              float(r['gpu__time_duration.sum'])/1000,
              r['launch__registers_per_thread'], r['dram__bytes.sum'])
PY
```

### 对着实际输出解释

| 来源 | 核 | 时间 μs | 寄存器/线程 |
|---|---|---:|---:|
| FlashAttention | flash_fwd | 90.400 | 166 |
| FlashAttention | row_delta | 3.488 | 16 |
| FlashAttention | flash_grad，dQ | 137.376 | 244 |
| FlashAttention | flash_grad，dK 与 dV | 220.224 | 255 |
| FlashDecoding | BF16 Stage 1 / Stage 2 | 1483.168 / 4.640 | 80 / 40 |
| FlashDecoding | E4M3 Stage 1 / Stage 2 | 735.360 / 4.736 | 128 / 40 |

每个 Stage 2 都紧随对应的 Stage 1，两次名称相同。如果只按名称存字典，第二条会覆盖第一条。对比 [旧 CSV](../../records/flashdecoding/F/profile/ncu_E05b_fp8_d128_L128k.csv) 时还要看 grid，旧 B=1 的 Stage 1 为 140 个块，本次 B=4 为 208 个。NCU 可能为一组指标重放核，调试时也可能影响时钟和缓存状态。性能比较请回到独立事件。

## 5 总结与复现实验

试着把 NCU 中的 dKV 对到第三章的 `KV=true` 分支，再用原始 JSON 找到该形状下的完整训练窗口。最后回答两个问题。

- 为什么单缓冲和双缓冲可以比较 dQ 的等待比例，却不能把两次采样相减作为稳定收益？每次采集只有一个目标调用，需要独立重复的事件证据。
- 如果一个补丁只优化了 4K 的 dQ，最少要复跑哪些点？先检查所有输出、梯度和非整块尾部，再复测目标、邻近长度、长序列和非因果对照。结果应保留退化的行。

---

[学习目录](../START.md)　·　[本章概念](../study/S08_bench.md)　·　[上手笔试](../../practice/README.md)
