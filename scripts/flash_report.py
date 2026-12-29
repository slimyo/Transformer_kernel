"""Offline review of the frozen CuTe C++ / DSL / SDPA experiment."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "records/flashattention"
OPS = ("cpp","dsl","sdpa")
CASES = [(1,1024,False),(1,1024,True),(4,2048,True),(1,4096,False),
         (1,4096,True),(1,8192,True),(1,16384,True),(1,32768,True)]


def require(x, why):
    if not x:
        raise ValueError(why)


def verify_errors(row, cpp):
    require(row["pass"] and 0 <= row["o_abs"] <= .02,"output")
    if cpp:
        require(0 <= row["lse2_abs"] <= .005,"lse2")
    limit = .1 if row.get("gain",1) > 1 else .05
    require(len(row["grad_rel"])==3 and all(0 <= x < limit for x in row["grad_rel"]), "gradient")


def verify(run):
    require(run["device"] == "NVIDIA GeForce RTX 5070 Ti" and run["cc"]==[12,0], "device")
    require(run["warmup"]==10 and run["repeats"]==30, "protocol")
    suite = run["suite"]
    require(len(suite["cases"])==32 and suite["oracle_autograd"] and suite["side_stream"]
            and suite["bad_inputs_rejected"]==5,"suite")
    for r in suite["cases"]:
        verify_errors(r,True)
    require(len(run["points"]) == len(CASES),"point count")
    for i,p in enumerate(run["points"]):
        require((p["b"],p["n"],p["causal"]) == CASES[i] and p["seed"]==4200+i, "workload")
        for op in OPS:
            verify_errors(p["checks"][op], op=="cpp")
            for phase in ("fwd","fwd_bwd"):
                obs = p[phase][op]
                ts = obs["us"]
                require(len(ts)==30 and all(math.isfinite(t) and t>0 for t in ts)
                        and statistics.median(ts)==obs["median_us"], "timing")


def load():
    runs = [json.loads((F/f"pass{i}.json").read_bytes()) for i in range(5)]
    for i,run in enumerate(runs):
        verify(run)
        require(run["sources"].keys()==runs[2]["sources"].keys(),"source list")
        for name,sha in run["sources"].items():
            # The original benchmark hashes predate the layout rewrite. The original
            # CMake project is archived too. Unchanged DSL files remain in the working tree.
            archived = ROOT/"tests/fixtures/20261227"/name
            path = archived if archived.is_file() else ROOT/name
            if i<2 and name.endswith("backward.cu"):
                require(sha != runs[2]["sources"][name],"missing ablation")
                continue
            require(hashlib.sha256(path.read_bytes()).hexdigest()==sha,name)
    require(runs[0]["sources"]==runs[1]["sources"],"baseline mismatched")
    require(len({r["library_sha"] for r in runs[2:]})==1,"binary drift")
    return runs


def profile(num):
    with (F/f"ncu{num}.csv").open() as f:
        units,*rows = list(csv.DictReader(x for x in f if x.startswith('"')))
    require(units["gpu__time_duration.sum"]=="ns", "NCU units")
    require(len(rows)==4,"launch count")
    data = []
    for name,row in zip(("flash_fwd<1>","row_delta","flash_grad<0, 1>","flash_grad<1, 1>"),rows):
        require(name in row["Kernel Name"],"NCU routing")
        data.append((name,float(row["gpu__time_duration.sum"])/1e3,
                     row["launch__registers_per_thread"],row["launch__shared_mem_per_block_static"],
                     row["sm__warps_active.avg.pct_of_peak_sustained_active"],
                     row["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"]))
    return data


def report():
    runs = load()
    def timing(i,phase,op,arms):
        return statistics.median(runs[j]["points"][i][phase][op]["median_us"] for j in arms)
    final = (2,3,4)
    lines = [
        "# FlashAttention 历史实测 · 2026-12-27",
        "",
        "以下 C++ 数据属于[改写前的源码](../tests/fixtures/20261227/src/flashattention/)。当前版已改用 CuTe 分区、分组流水和新的反向接口，见[分离与融合两路复测](VALIDATION.md)。",
        "",
        "RTX 5070 Ti · GPU 1 · BF16 · D=64 · NVCC 12.8 · PyTorch "+runs[2]["torch"]+"。B 是折叠后的批与头数量。Nq=Nk=N。下表单位为微秒，越小越好。",
        "",
        "每个形状同一批输入先对 FP32 参考。C++ 还检查以 2 为底的 LSE。三个后端各预热 10 次，再逐轮循环平移发射顺序，保留 30 个 CUDA Event 样本，取每进程中位数后再取三个进程的中位数。不清 L2，不含首次编译。包含事件之间的发射等待，不等于独立核耗时。DSL 为原 CuTe DSL 前向及融合反向，SDPA 使用 PyTorch 自动路由，未固定底层实现。",
        "",
        "| B | N | 因果 | C++ 前向 | DSL 前向 | SDPA 前向 | C++ 前反向 | DSL 前反向 | SDPA 前反向 |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for i,(b,n,c) in enumerate(CASES):
        times = [timing(i,phase,op,final) for phase in ("fwd","fwd_bwd") for op in OPS]
        lines.append(f"| {b} | {n} | {'是' if c else '否'} | " + " | ".join(f"{x:.2f}" for x in times)+" |")
    lines += ["","## 反向缓冲区对照","",
        "仅改变反向分块的存取与预取方式。单缓冲测两进程，双缓冲测三进程，顺序为先旧后新。以下是前向加反向的窗口，不能直接当成单个反向核收益。两个版本间的对比属于工程观察，未随机化试验顺序。","","| B | N | 因果 | 单缓冲 μs | 双缓冲 μs | 耗时变化 |","|---:|---:|---|---:|---:|---:|"]
    for i,(b,n,c) in enumerate(CASES):
        a,d = [timing(i,"fwd_bwd","cpp",arms) for arms in ((0,1),final)]
        lines.append(f"| {b} | {n} | {'是' if c else '否'} | {a:.2f} | {d:.2f} | {d/a-1:+.1%} |")
    lines += ["","## NCU 单次诊断","","B=1，N=4096，因果。每份 CSV 只选择通过同形状正确性检查后的一次前向与反向。NCU 在另一进程中采集。活动 warp 比例与 long scoreboard 相对于各自的硬件计数分母，不能解读为整次调用的耗时占比。","","| 版本 | 核 | μs | 寄存器/线程 | 静态共享 B | 活动 warp % | long scoreboard % |","|---|---|---:|---:|---:|---:|---:|"]
    for n,label in ((0,"单"),(2,"双")):
        for name,*values in profile(n):
            lines.append(f"| [{label}](../records/flashattention/ncu{n}.csv) | `{name}` | "+" | ".join(map(str,values))+" |")
    results=[row for k in final for row in runs[k]["suite"]["cases"]]
    lines += ["","## 正确性与原件","",
              "每进程 32 个专项用例、5 种非法输入、非默认流及 FP32 autograd 交叉检查。三个双缓冲进程的专项用例最大绝对误差为 O %.6g，LSE2 %.6g。反向按张量最大绝对差除以参考最大绝对值加 0.001，最差 %.6g。每个定时点另行校验全部输出及三份梯度。"%(max(x["o_abs"] for x in results),max(x["lse2_abs"] for x in results),max(max(x["grad_rel"]) for x in results)),
              "", "单缓冲 " + " · ".join(f"[pass{i}](../records/flashattention/pass{i}.json)" for i in range(2))+" · [还原差异](../records/flashattention/single-buffer.patch)。先按[构建说明](BUILD.md)恢复历史源码，再在临时副本应用补丁。",
              "", "历史双缓冲版 " + " · ".join(f"[pass{i}](../records/flashattention/pass{i}.json)" for i in final)+" · [运行与解读](coding/C08_bench.md)"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    print(report(),end="")
