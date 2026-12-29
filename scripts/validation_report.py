"""Recompute the layout rewrite's GPU report with Python's standard library."""
import ast
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import flash_report as fa, measure as m
from scripts.flash_report import require

EVIDENCE = ROOT / "records/validation_20261229"


def read(name):
    return json.loads((EVIDENCE / (name + ".json")).read_bytes())


def sources(hashes, expected):
    require(set(hashes) == set(expected), "missing source")
    for path, sha in hashes.items():
        # The v0 packaging step replaced both build entry points after E06.
        archived = {"src/flashattention/flash_cute.py": "src/flashattention/versions/v0_e06_baseline/flash_cute.py",
                    "CMakeLists.txt": "tests/fixtures/20261227/CMakeLists.txt",
                    "src/flashdecoding/setup.py": "src/flashdecoding/versions/v0_e06_paged_baseline/setup.py"}
        require(m.digest(ROOT / archived.get(path, path)) == sha, path)


def flash(mode):
    runs = [read(f"fa_{mode}_{i}") for i in (1, 2, 3)]
    expected = ["CMakeLists.txt", "bench/flashattention.py", "tests/flash_check.py"]
    expected += ["src/flashattention/" + f for f in ("forward.cu", "backward.cu", "tiles.cuh", "flash_cute.py")]
    expected += [str(f.relative_to(ROOT)) for f in (ROOT/"src/flashattention/dsl").glob("flash_attn*.py")]
    for run in runs:
        fa.verify(run)
        sources(run["sources"], expected)
        require(run["cpp_bwd"] == mode and run["gpu_selection"] == "1", "C++ route or device")
    return runs


def check_events(point, rounded=False):
    ts = point["us"]
    require(len(ts) == 30 and all(math.isfinite(x) and x > 0 for x in ts), "event samples")
    require(point["median_us"] == (round(median(ts), 3) if rounded else median(ts)), "median")
    for stage in ("check", "post"):
        check = point[stage]
        tol = .001 if point.get("dtype") == "fp16" else .01
        require(check["passed"] and check["finite"] and check["tol"] == tol and
                0 <= check["max_abs"] < math.inf, stage)


def decode_cases(data, kv, route="cute_v2"):
    require(data["backend"] == route and data["kv_dtype"] == kv and data["passed"]
            and data["cuda_graph_passed"] and data["torch_compile_passed"], "decode checks")
    require(len(data["cases"]) == 18 and all(c["passed"] and c["finite"] for c in data["cases"]),
            "decode reference")


def decode_sources(doc, runner):
    sources(doc["source_sha256"], ["bench/flashdecoding/" + runner, "bench/flashdecoding/correctness.py",
                                  "src/flashdecoding/flash_decoding_cute.cu", "src/flashdecoding/setup.py"])


def matrix(name, kv, count, route="cute_v2"):
    doc = read(name)
    decode_sources(doc, "bench.py")
    return verify_matrix(doc, name, kv, count, route, name)


def verify_matrix(doc, name, kv, count, route, tag):
    require(dict(tag=tag, suite=name, kv_mode=kv, gpu=m.GPU, warmup=10, iters=30,
                 seed=42, l2_flush_mib=256).items() <= doc.items(), name)
    backend = doc["backends"][route]
    require(m.valid(backend, route), "unverified or fallback")
    decode_cases(backend["correctness"], kv, route)
    # Read only the literal workload list, without importing torch or running the driver.
    tree = ast.parse((ROOT/"bench/flashdecoding/bench.py").read_text())
    suites = next(ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.AnnAssign) and n.target.id == "SUITES")
    expected = [(b, l, hq, hk, d, page, q, q if cache == "same" else cache)
                for hq, hk, d, page, q, cache, batches, lengths in suites[name]
                for b in batches for l in lengths]
    rows = backend["points"]
    keys = ("B", "L", "H_q", "H_kv", "D", "page_size", "dtype", "kv_dtype")
    require(len(rows) == count and [tuple(p[k] for k in keys) for p in rows] == expected, name)
    for p in rows:
        check_events(p, rounded=True)
        require(m.budget(**p) == p["eff_bytes"], "logical bytes")
    return rows


def focus():
    doc = read("focus")
    decode_sources(doc, "focus.py")
    return verify_focus(doc)


def verify_focus(doc):
    expected = dict(B=4, Hq=32, Hkv=4, L=131072, D=128, page_size=16, seed=42, device=m.GPU,
                    q="bf16", warmup=10, repeats=30, flush_bytes=256*1024**2)
    require(expected.items() <= doc.items() and len(doc["runs"]) == 2, "focus")
    for row, kv in zip(doc["runs"], ("same", "fp8_e4m3")):
        require(row["kv"] == kv and row["splits"] == 13, "focus split")
        check_events(row)
    return doc["runs"]


def profile(name, kernels):
    with (EVIDENCE/f"ncu_{name}.csv").open() as f:
        units, *rows = csv.DictReader(line for line in f if line.startswith('"'))
    require(units["gpu__time_duration.sum"] == "ns" and len(rows) == len(kernels), name)
    for row, (pattern, label) in zip(rows, kernels):
        require(pattern in row["Kernel Name"], pattern)
        regs = int(row["launch__registers_per_thread"])
        active = float(row["sm__warps_active.avg.pct_of_peak_sustained_active"])
        us = float(row["gpu__time_duration.sum"]) / 1000
        local = [int(row[f"l1tex__t_sectors_pipe_lsu_mem_local_op_{op}.sum"]) for op in ("ld", "st")]
        yield f"| {label} | {row['launch__grid_size']} | {regs} | {active:.2f} | {local[0]} / {local[1]} | {us:.3f} |"


def report():
    logs = (EVIDENCE/"checks.log").read_text()
    require(logs.count("PASS BQ=") == 5 and logs.count("PASS DSL {") == 4
            and logs.count("[PASS]") == 15 and "22 tile/mask combinations" in logs
            and "30/30 通过" in logs and all(f"{n} 组通过，0 组失败" in logs for n in (11, 9, 12)),
            "layout, API and DSL checks")
    for mode in ("flash", "fused", "decode"):
        require("PROFILE_PASS" in (EVIDENCE/f"ncu_{mode}.csv.log").read_text(), mode)
    split, fused = flash("split"), flash("fused")
    require(len({r["library_sha"] for r in split + fused}) == 1, "binary drift")
    require(read("cmake_check") == split[0]["suite"], "CMake vs nvcc")
    for case in read("cmake_check")["cases"]:
        fa.verify_errors(case, True)
    for check, kv in zip(read("decode_check"), ("same", "fp8_e4m3"), strict=True):
        decode_cases(check, kv)
    contexts = dict(x.split() for x in (EVIDENCE/"contexts.log").read_text().splitlines())
    for stage in ("focus", "fp8_full", "bf16_fp16_full", "v1_d128_regression", "fp8_e00",
                  "nc_flash", "nc_fused", "nc_decode", *(f"fa_{m}_{i}" for m in ("split", "fused") for i in range(1, 4))):
        require(contexts[stage] == "0", stage)
    records = "../records/" + EVIDENCE.name
    lines = [
        "# 布局改写后的实卡复测 · 2026-12-29", "",
        f"{m.GPU} · sm_120 · NVCC 12.8 · PyTorch {split[0]['torch']}。"
        f"首轮中途其他任务退出，故完整重跑。以下只统计复测。每个主计时与采样进程启动前，[计算进程数]({records}/contexts.log) 均为零。"
        f"[负载快照]({records}/load.csv) 只反映采样时刻，未锁频。不可用两天的差值断言改写收益。", "",
        f"[验证日志]({records}/checks.log) · [原始数据]({records}/) · [生成脚本](../scripts/validation_report.py) · [如何复现](coding/C08_bench.md) · [改写前](FLASH_RESULTS.md)", "",
        "## 1 先看训练窗口", "",
        "BF16，D=64，B 已合并头数，Nq=Nk。每种 C++ 路线各启动三个进程，按分离、融合交替。"
        "每个进程在同一输入上比较 C++、CuTe DSL 融合反向和 PyTorch SDPA 自动路由。"
        "每个点先对 FP32 参考，预热 10 次，轮换发射顺序，保留 30 个 CUDA Event 样本，不清 L2。"
        "下表以 μs 计，先取进程内中位数，再取三个进程的中位数。前反向含 autograd、临时张量处理及三份梯度，不含优化器。"
    ]
    def timing(runs, i, phase, op="cpp"):
        return median(r["points"][i][phase][op]["median_us"] for r in runs)

    for mode, label, runs in (("split", "分离反向", split), ("fused", "融合反向", fused)):
        checks = [c for run in runs for c in run["suite"]["cases"]]
        links = " · ".join(f"[进程 {i}]({records}/fa_{mode}_{i}.json)" for i in range(1, 4))
        lines += ["", f"### C++ {label}", "",
                  f"{links}。每进程 32 组专项，最大绝对差 O {max(c['o_abs'] for c in checks):.6g}、"
                  f"L2 {max(c['lse2_abs'] for c in checks):.6g}，三梯度最大归一化误差 {max(max(c['grad_rel']) for c in checks):.6g}。", "",
                  "| B | N | 因果 | C++ 前向 | DSL 前向 | SDPA 前向 | C++ 前反向 | DSL 前反向 | SDPA 前反向 |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
        for i, (b, n, causal) in enumerate(fa.CASES):
            values = [timing(runs, i, phase, op) for phase in ("fwd", "fwd_bwd") for op in fa.OPS]
            lines.append(f"| {b} | {n} | {'是' if causal else '否'} | " + " | ".join(f"{x:.2f}" for x in values) + " |")
    def change(i):
        return timing(fused, i, "fwd_bwd") / timing(split, i, "fwd_bwd") - 1
    lines += ["", f"**如何选反向**　B=1 因果，融合相对分离在 1024 的耗时变化为 {change(1):+.1%}，在 32768 为 {change(-1):+.1%}。"
              "融合复用 dS，省掉一次分数重算，但 dQ 需要清零、原子累加、缩放和转型。下方采样能核对额外发射。"
              "长序列的融合前反向仍慢于同组 DSL 和 SDPA。两个表分属不同进程，短调用还受主机发射影响，不能从这组点推出通用切换阈值。", "",
              "## 2 先分清缓存格式与 split 策略", "",
              "CuTe v2，随机页表，种子 42。每种存储先跑 18 个专项、CUDA Graph、torch.compile。"
              "全矩阵每点都按自身缓存解码成 FP32 参考，在计时前和最后一次事件后检查输出。BF16 的 atol 与 rtol 均为 0.01，FP16 均为 0.001。"
              "每次事件前写 256 MiB，plan 和清缓存排在窗口外，预热 10 次后记录 30 次。", "",
              "| 全矩阵 | 形状数 | 对拍通过的点 | 最大绝对差 |",
              "|---|---:|---:|---:|"]
    for name, kv, count in (("bf16_fp16_full", "same", 63), ("fp8_full", "fp8_e4m3", 71)):
        rows = matrix(name, kv, count)
        err = max(p[stage]["max_abs"] for p in rows for stage in ("check", "post"))
        lines.append(f"| [{name}]({records}/{name}.json) | {count} | {len(rows)} | {err:.6g} |")

    lines += ["", f"**固定主形状比较格式**　[单独进程]({records}/focus.json)，B=4，L=131072，32/4 头，D=128，页长 16，Q/O 为 BF16，13 段。"
              "先 BF16 后 E4M3。逻辑字节只计有效 KV 和一次 Q/O，FP8 的参考使用同一份量化缓存。", "",
              "| KV | 中位 μs | 逻辑 GB/s | 计时前 / 后最大绝对差 |", "|---|---:|---:|---:|"]
    for r, kv in zip(focus(), (m.Q, m.X)):
        t = r["median_us"]
        rate = m.budget(**m.H, kv_dtype=kv) / (1000 * t)
        lines.append(f"| {kv} | {t:.3f} | {rate:.2f} | {r['check']['max_abs']:.6g} / {r['post']['max_abs']:.6g} |")
    lines += ["", "**固定格式比较切分**　下表只看上面的主形状。驱动的 `cute_v1` 标签选择 wave70 分段规则，"
              "与 `cute_v2` 共用当前核。前者给 140 个目标 CTA，后者给 210 个，均除以 B×Hkv=16 再向下取整。"
              "先测 wave70 再测 v2，各一次进程内的矩阵扫描。两种格式各自在同一驱动中比较。样本来自单次扫描，微小差异可能受顺序和抖动影响。", "",
              "| KV 与原件 | 每策略检查点数 | 8 段，128 CTA μs | 13 段，208 CTA μs | 耗时变化 |",
              "|---|---:|---:|---:|---:|"]
    for name, kv, count in (("v1_d128_regression", "same", 35), ("fp8_e00", "fp8_e4m3", 48)):
        a, b = [m.one(matrix(name, kv, count, route), **m.H)["median_us"] for route in ("cute_v1", "cute_v2")]
        lines.append(f"| [{kv}]({records}/{name}.json) | {count} | {a:.3f} | {b:.3f} | {b/a-1:+.1%} |")

    lines += ["", "## 3 用单次采样核对线程分工", "",
              "训练 B=1、N=4096、因果。解码沿用主形状。表中每行是一条发射，保留实际顺序。"
              "活动 warp 比例使用 NCU 的 sustained active 分母，local 以扇区计。重放可能改变时钟与缓存状态，不能相加代替上面的独立事件。", "",
              "| 发射 | CTA | 寄存器/线程 | 活动 warp % | local 读 / 写 | μs |",
              "|---|---:|---:|---:|---:|---:|"]
    fwd = "flash_fwd<64, 64, 1>"
    lines += profile("flash", [(fwd, "分离 · 前向"), ("row_delta", "δ"), ("flash_grad<1, 0>", "dKV"),
                               ("flash_grad<0, 0>", "dQ")])
    lines += profile("fused", [(fwd, "融合 · 前向"), ("FillFunctor", "清零 dQ"), ("row_delta", "δ"),
                               ("flash_grad<1, 1>", "融合梯度"), ("AUnaryFunctor", "缩放 dQ"),
                               ("bfloat16_copy", "转回 BF16")])
    lines += profile("decode", [("stage1_d128", "BF16 · Stage 1"), ("stage2_v4", "BF16 · Stage 2"),
                                ("fp8_stage1", "E4M3 · Stage 1"), ("stage2_v4", "E4M3 · Stage 2")])
    lines += ["", f"[分离 CSV]({records}/ncu_flash.csv) · [融合 CSV]({records}/ncu_fused.csv) · [解码 CSV]({records}/ncu_decode.csv)", "",
              "面试时先解释 4K 的网格。64 行一个 CTA，总共 64 块，在 70 个 SM 上无法让每个 SM 都拿到一个块。"
              "即使大幅减少寄存器，单头这次发射仍受网格大小限制。要验证寄存器是否主导吞吐，应再固定 N 增大 B，并控制共享内存与 tile。", "",
              "## 4 其余检查与边界", "",
              f"- CMake 和直接 NVCC 两条路径均完成前向与反向对拍。DSL 独立测试通过前向 30 例、自动求导 11 组、分离反向 9 组、融合反向 12 组。[memcheck]({records}/memcheck.log) 覆盖 32 组专项，"
              f"[racecheck]({records}/racecheck.log) 与 [synccheck]({records}/synccheck.log) 覆盖尾块和缓冲复用，仅过滤本项目的三个训练核名。",
              f"- [解码专项]({records}/decode_check.json) 覆盖变长、未对齐、不同页长和高幅值。[输入对照]({records}/inputs.log) 验证降低生成器峰值后 12 组数据一致。"]
    graph = read("graph32")
    points = graph["cuda_graph_32layer_loop"]
    require(graph["all_passed"] and len(points) == 8 and
            all(x["num_layers"] == 32 and x["passed"] for x in points), "graph")
    lines += [f"- [32 层图循环]({records}/graph32.json) 共 8 点，校验目标为 FlashInfer TC。此处是合成后端调用，"
              "未评估真实服务吞吐和模型质量。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(report(), end="")
