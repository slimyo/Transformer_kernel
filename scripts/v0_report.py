"""从 M1 的版本目录复算基线。只用标准库，时延、NCU 和编译资源各取原始记录。"""
import csv
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import flash_report, validation_report, measure
from scripts.flash_report import require

VERSIONS = {"flashattention": "v0_e06_baseline", "flashdecoding": "v0_e06_paged_baseline",
            "fused_ops": "v0_block_smem_naive_fused"}
FA, FD, PREP = [ROOT/"records"/op/version for op,version in VERSIONS.items()]
COMMON = ROOT/"records/m1"


def read(path):
    return json.loads(path.read_bytes())


def verify_files(hashes):
    require(bool(hashes), "missing sources")
    for path,sha in hashes.items():
        # M1 的构建和默认路由按原字节保留，v0 的封存 Python 入口和当前入口独立演进。
        snapshot = ROOT/"tests/fixtures/m1"/path
        if path == "src/flashattention/flash_cute.py":
            snapshot = ROOT/"src/flashattention/versions/v0_e06_baseline/flash_cute.py"
        require(measure.digest(snapshot if snapshot.is_file() else ROOT/path) == sha, path)


def verify_append(data, test):
    expected = set(product(((16,2),(8,1)), (128,256), (True,False), (True,False),
                           ("torch.bfloat16","torch.float16"), (True,False), (True,False)))
    cases = test["cases"]
    actual = {((r["hq"],r["hk"]), r["d"], r["gate"], r["axes"], r["dtype"],
               r["fp8"], r["round_norm"]) for r in cases}
    require(actual == expected and len(cases) == len(expected), "fused matrix")
    require(test["rejected"] == 11 and test["edge_tokens"] == [0,1,3,32] and
            test["cuda_graph"] and test["torch_compile"] and test["side_stream"], "fused coverage")
    require(data["version"]=="v0" and data["warmup"]==10 and data["repeats"]==30
            and not data["flush"] and data["gpu"] == measure.GPU, "fused timing protocol")
    points = data["points"]
    require([(p["hq"],p["tokens"],p["kv"]) for p in points] ==
            list(product((8,16),(1,16,128,1024),("bf16","fp8_e4m3"))), "fused timing points")
    for p in points:
        require(p["d"]==256 and p["hq"]==8*p["hkv"] and p["axes"]==3 and p["gate"] and p["seed"]==432,
                "fused timing inputs")
        require(len(p["us"])==30 and all(math.isfinite(t) and t>0 for t in p["us"]) and
                median(p["us"])==p["median_us"], "fused timing")
    for r in cases + [p[k] for p in points for k in ("check","post")]:
        errors = r["max_abs"]
        require(r["passed"] and len(errors)==4 and all(math.isfinite(x) and x>=0 for x in errors)
                and errors[1]==errors[3]==0 and (not r.get("fp8") or errors[2]==0), "append oracle")
    return points


def check():
    checks = (COMMON/"checks.log").read_text()
    require(checks.count("PASS DSL {")==4 and "PASS 36 decode" in checks and
            "PASS fused v0 128" in checks and "PASS 32 shapes" in checks, "GPU suite")
    require((COMMON/"layout.log").read_text().count("PASS BQ=")==5, "CuTe layouts")
    fatbin = (COMMON/"cross_arch.log").read_text()
    for name,sm in product(("forward","backward","flash_decoding_portable","append"), (80,89,90,120)):
        require(f"{name}.sm_{sm}.cubin" in fatbin, (name,sm))
    verify_files(read(COMMON/"sources.json"))
    for folder in (FA,FD,PREP):
        for tool in ("memcheck","racecheck","synccheck"):
            log = (folder/f"{tool}.log").read_text()
            passed = "0 hazards displayed (0 errors, 0 warnings)" if tool=="racecheck" else "ERROR SUMMARY: 0 errors"
            require(passed in log and "PASS " in log, (folder,tool))
    binary = (COMMON/"lib.sha256").read_text().split()[0]
    runs = [read(FA/"bench.json"),read(FA/"fused.json")]
    prep = read(PREP/"bench.json")
    for r in runs + [prep]:
        verify_files(r["sources"])
        require(r["library_sha"]==binary, "wrong library")
    for r,route in zip(runs,("split","fused")):
        flash_report.verify(r)
        require(r["cpp_bwd"]==route,route)
    for name,kv,count in (("bf16_fp16_full","same",63), ("fp8_full","fp8_e4m3",71)):
        scan = read(FD/f"{name}.json")
        verify_files(scan["source_sha256"])
        validation_report.verify_matrix(scan,name,kv,count,"cute_v2","m1_"+name)
    decode = read(FD/"bench.json")
    verify_files(decode["source_sha256"])
    return runs, validation_report.verify_focus(decode), verify_append(prep,read(PREP/"correctness.json"))


def profile(folder, stem, kernels):
    """按发射顺序检查 NCU，并让关键模板实例和 ptxas 分配逐行互证。"""
    require("PROFILE_PASS" in (folder/f"{stem}.csv.log").read_text(),stem)
    with (folder/f"{stem}.csv").open() as f:
        units,*rows = csv.DictReader(line for line in f if line.startswith('"'))
    require(len(rows)==len(kernels) and units["gpu__time_duration.sum"]=="ns", "profile window")
    log=(folder/"ptxas.log").read_text().splitlines()
    for row,(pattern,symbol,label) in zip(rows,kernels):
        require(pattern in row["Kernel Name"],pattern)
        if not symbol:
            continue
        i, = [i for i,l in enumerate(log) if "Compiling entry" in l and symbol in l]
        regs = int(row["launch__registers_per_thread"])
        require(f"Used {regs} registers" in log[i+3],label)
        st,ld = re.findall(r"(\d+) bytes spill (?:stores|loads)",log[i+2])
        def pair(key):
            return " / ".join(row[key.format(op)] for op in ("ld","st"))
        bank=pair("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{}.sum")
        local=pair("l1tex__t_sectors_pipe_lsu_mem_local_op_{}.sum")
        wait=row["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"]
        yield (f"| {label} | {row['launch__grid_size']} | {regs} | {row['launch__shared_mem_per_block_static']} | "
               f"{ld} / {st} | {local} | {bank} | {wait} | {row['dram__bytes.sum']} |")


def report():
    runs,focus,prep = check()
    lines = ["# M1 · 三个 v0 的复测与资源", "",
             "RTX 5070 Ti，NVCC 13.0.88，sm_120。FA 与解码采用 E06 封存源码，前处理使用首版共享内存归约。"
             "每个计时进程先对拍，预热 10 次，记录 30 次，表格取 CUDA Event 中位数。"
             "每条路线一个进程，本轮没有做版本优化或多进程统计。", "",
             "[检查输出](../records/m1/checks.log) · [负载快照](../records/m1/load.csv) · [四架构编译](../records/m1/cross_arch.log) · [构建](BUILD.md) · [历史 E06](VALIDATION.md)", "",
             "## FlashAttention", "",
             "B=1，D=64，BF16，因果。C++、DSL 融合与 SDPA 同进程轮换，未清 L2。前反向含 autograd。"
             "两条路线分别通过 32 组专项和全部 8 个计时点。这里只列短序列、主形状与最长点。", "",
             "| C++ 反向 | N | C++ 前向 μs | C++ 前反向 μs | DSL 前反向 μs | SDPA 前反向 μs |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in runs:
        for i in (1,4,7):
            p = r["points"][i]
            values = [p["fwd"]["cpp"]] + [p["fwd_bwd"][op] for op in flash_report.OPS]
            lines.append(f"| {r['cpp_bwd']} | {p['n']} | " + " | ".join(f"{v['median_us']:.3f}" for v in values)+" |")
    lines += ["", "## 分页解码和前处理", "",
              "解码 B=4、L=131072、32/4 头、D=128、页长 16，13 段。每次测量前写 256 MiB，plan 在窗口外。"
              "同型 63 点与 E4M3 71 点全矩阵均检查计时前后输出。FP8 参考使用同一量化缓存。", "",
              "| KV | 主形状 μs | 计时前 / 后最大绝对差 |","|---|---:|---:|"]
    for p in focus:
        lines.append(f"| {p['kv']} | {p['median_us']:.3f} | {p['check']['max_abs']:.6g} / {p['post']['max_abs']:.6g} |")
    lines += ["", "前处理 BF16 输入、D=256、三轴位置、带 Gate。含输出分配，使用已分配的池，未清 L2。"
              "128 组专项检查后，以下 16 个点在自己的基准进程再次对拍。", "",
              "| Q/KV 头 | T | BF16 池 μs | E4M3 池 μs |","|---|---:|---:|---:|"]
    for a,b in zip(prep[::2],prep[1::2]):
        lines.append(f"| {a['hq']}/{a['hkv']} | {a['tokens']} | {a['median_us']:.3f} | {b['median_us']:.3f} |")
    lines += ["", "## 编译与单次 NCU", "",
              "训练取 4K，解码取上面的主形状，前处理取 T=16、16/2、FP8 池。只列项目核。"
              "共享列为静态字节，FA 默认前向另有 41984 B 动态分配。spill 为 ptxas 每线程字节，local 为 NCU 扇区，"
              "bank 为共享内存冲突计数，两项的次序都是读 / 写。等待列为 long scoreboard 百分比。", "",
              "| 入口 | CTA | 寄存器 | 共享 B | spill | local | bank | 等待 % | DRAM B |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fwd = ("flash_fwd<64, 64, 1>", "flash_fwdILi64ELi64ELb1", "FA 前向")
    delta = ("row_delta", "row_delta", "δ")
    lines += profile(FA,"ncu",[fwd,delta,("flash_grad<1, 0>","flash_gradILb1ELb0","dKV"),
                               ("flash_grad<0, 0>","flash_gradILb0ELb0","dQ")])
    lines += profile(FA,"fused",[fwd,("FillFunctor",None,""),delta,("flash_grad<1, 1>","flash_gradILb1ELb1","融合梯度"),
                                ("AUnaryFunctor",None,""),("bfloat16_copy",None,"")])
    merge = ("stage2_v4","stage2_v4_kernelI13__nv_bfloat16Li128","合并")
    lines += profile(FD,"ncu",[("stage1_d128","stage1_d128_v2_kernelI13__nv_bfloat16","BF16 第一阶段"),
                               merge,("fp8_stage1","fp8_stage1_mma_kernelI13__nv_bfloat16Li128","FP8 第一阶段"),merge])
    lines += profile(PREP,"ncu",[("append_kernel","append_kernelIN3c108BFloat16ELi256","前处理")])
    lines += ["", "## 版本、原件与检查范围", ""]
    for op,slug in VERSIONS.items():
        lines.append(f"- [{op} 演进](../src/{op}/EVOLUTION.md) · [{slug} 记录](../records/{op}/{slug}/)")
    lines += ["", "每个目录保留 bench.json、ncu.csv、ptxas.log 及三项 Sanitizer 日志。"
              "sm_80/89/90 仅编译，sm_120 实卡通过。没有测量端到端模型、跨版本加速或模型质量。"]
    return "\n".join(lines)+"\n"


def evolution_tables(text):
    """Share the measured tables with the per-operator notes. No hand-entered timing rows."""
    tables = [s.splitlines() for s in text.split("\n\n") if s.startswith("| ")]
    fa,fd,prep,ncu = tables
    for op,events,start,end in (("flashattention",fa,2,9), ("flashdecoding",fd,9,13),
                                ("fused_ops",prep,13,14)):
        yield op, "\n".join(events+[""]+ncu[:2]+ncu[start:end])+"\n"


if __name__ == "__main__":
    print(report(),end="")
