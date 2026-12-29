"""用标准库复算 M4。从事件、物理频率、累计误差与 token ID 生成 Markdown。"""
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import m3_report as m3
from scripts.flash_report import require
from scripts.measure import digest

RAW = ROOT / "records/qwen4"
MARK = "<!-- M4 tables -->"
table = m3.table
read = m3.read


def samples(values, minimum):
    require(len(values) >= minimum and all(math.isfinite(t) and t > 0 for t in values),
            "invalid timing samples")
    return median(values)


def telemetry():
    """从存档的同一份设备采样复核频率、显存峰值、测量窗口和释放记录。"""
    import csv
    from collections import defaultdict
    from datetime import datetime

    samples_by_run = defaultdict(list)
    with (RAW / "load.csv").open() as f:
        for row in csv.DictReader(f):
            run = row["run"]
            sample = (float(row["epoch"]), int(row["index"]), int(row["sm_clock_mhz"]),
                      int(row["util_pct"]), int(row["memory_mib"]))
            samples_by_run[run].append(sample)
    jobs = {"prefill"} | {p.relative_to(RAW).with_suffix("").as_posix()
                          for name in ("whole", "tier1") for p in (RAW/name).glob("*.json")}
    require(jobs == set(samples_by_run), "missing load samples")
    log = (RAW / "contexts.log").read_text().splitlines()
    require(len(log) == 3 * len(jobs), "incomplete device log")
    for name, rows in samples_by_run.items():
        events = [line.split() for line in log if name in line.split()]
        require(len(events) == 3, name)
        first, check, last = events
        require(first[2] == check[1] == last[1] == name and last[2] == "released" and
                check[2] == last[3] and check[-1] == last[-1] == "contexts=0", name)
        cards = {int(c) for c in check[2].split("=")[1].split(",")}
        require(all(f"card{i}=0" in first for i in cards) and
                cards == {r[1] for r in rows} and len(cards) == 1 + name.startswith("whole/"), name)
        start, end = [datetime.fromisoformat(x[0]).timestamp() for x in (check, last)]
        require(start <= rows[0][0] < rows[-1][0] <= end + 1, name)
        if name == "prefill":
            count = 0
            for line in (RAW/"prefill.jsonl").read_text().splitlines():
                shape = json.loads(line)
                for key in ("forward", "train"):
                    if key in shape:
                        w = shape[key]
                        actual = [[t, mhz, util] for t, i, mhz, util, _ in rows
                                  if i == w["card"] and w["start"] <= t <= w["end"]]
                        require(actual == w["clocks"] and w["end"] - w["start"] >= 1.5, key)
                        count += len(actual)
            require(count == len(rows), name)
        else:
            run = read(RAW / (name + ".json"))
            require(run["started"] <= rows[0][0] and rows[-1][0] <= run["ended"], name)
            if name.startswith("whole/"):
                peaks = [max(mem for _, i, _, _, mem in rows if i == card) for card in (0, 1)]
                require(peaks == run["peak_mib"] and len(rows) == run["samples"], name)



def resource_report():
    counts = []
    for build in ("default", "audit"):
        entries = read(RAW / (build + ".json"))
        arches = {a for a in entries}
        require(arches == {"80", "89", "90", "120"}, "missing architecture")
        for arch in sorted(arches, key=int):
            kernels = entries[arch]
            require(len(kernels) == 126, "partial build")
            spills = [name for name, item in kernels.items() if any(item[1:])]
            require(all(re.fullmatch(r"_ZN(?:2fa9flash_fwd|7cute_fd).*", name)
                        for name in spills), "new spill")
            if build == "audit":
                require(not spills, "spill in resource profile")
            counts.append([build, arch, len(kernels), len(spills),
                           sum(item[1] for item in kernels.values()),
                           sum(item[2] for item in kernels.values())])
        if build == "default":
            original = entries
        else:
            for a, current in entries.items():
                require(set(current) == set(original[a]), "audit lost a kernel")
                for symbol in current:
                    if not symbol.startswith(("_ZN2fa9flash_fwd", "_ZN7cute_fd")):
                        require(current[symbol] == original[a][symbol], "changed kernel resources")
    return table(["配置", "SM", "入口", "有溢出", "spill 写 B", "spill 读 B"], counts)


def rate(row, window, key):
    t = row[window]
    clocks = t["clocks"]
    require(len(clocks) >= 3 and all(t["start"] <= stamp <= t["end"] and mhz > 0
                                      for stamp, mhz, util in clocks), "clock outside interval")
    mhz = median(x[1] for x in clocks)
    peak = row["sm"] * 512 * mhz / 1e6
    n, h, d = row["n"], row["h"], row["d"]
    flop = 4 * h * d * (n * (n + 1) // 2) * (3 if window == "train" else 1)
    us = samples(t["us"][key], 30)
    tf = flop / us / 1e6
    require(tf <= peak, ("exceeds clock ceiling", key, d, n, tf, peak))
    return us, mhz, tf, peak


def prefill():
    rows = [json.loads(line) for line in (RAW / "prefill.jsonl").read_text().splitlines()]
    expected = {(1, 64, 4096, "bf16"), (32, 128, 4096, "bf16"), (32, 128, 16384, "bf16")}
    expected.update((h, 256, n, "bf16") for h, n in product((8, 16), (1024, 4096, 16384, 32768)))
    expected.update((h, 256, 4096, "fp16") for h in (8, 16))
    details, speed, failures, featured = [], [], [], []
    names = ["v0", "v1", "v2", "cudnn", "sdpa", "fa4", "ragged", "trt", "cudnn_aten"]
    for row in rows:
        h, d, n, dt = (row[k] for k in ("h", "d", "n", "dtype"))
        shape = (h, d, n, dt)
        require(shape in expected and row["hk"] == max(1, h//8) and row["sm"] == 70, shape)
        expected.remove(shape)
        require(row["cudnn"] // 100 == 924, "cuDNN version")
        checks = row["checks"]
        require(set(checks).isdisjoint(row["rejected"]) and
                set(checks) | set(row["rejected"]) == set(names[:-1] if d == 64 else names[2:-1] if d == 128 else names[2:]), shape)
        require({"sdpa", "v2", "ragged", "fa4", "cudnn_aten" if d == 256 else "cudnn"}
                <= set(checks), shape)
        if "trt" in row["rejected"]:
            require("Unsupported architecture" in row["rejected"]["trt"], "TRT probe failed")
        if "cudnn" in row["rejected"]:
            require(d == 256 and "head_dim should be no more than 128" in row["rejected"]["cudnn"],
                    "cuDNN rejection")
        if d == 64:
            require({"v0", "v1", "cudnn"} <= set(checks), shape)
        label = f"{h}/{row['hk']} D{d} N{n} {dt}"
        for k, why in row["rejected"].items():
            failures.append(f"- {label} · {k} · " + why.replace("\n", " ").replace("`", "'")
                            .replace("<path>", "[路径已移除]"))
        for window in (["forward", "train"] if d == 64 else ["forward"]):
            times = row[window]["us"]
            required = set(checks) if window == "forward" else set(names[:5])
            require(set(times) == required and len({len(a) for a in times.values()}) == 1,
                    ("unpaired", shape))
            title = label + (" 前反" if window == "train" else " 前向")
            for key in times:
                test = checks[key]
                require(test["passed"] and 0 <= test["o_abs"] <= (.02 if dt == "bf16" else .002),
                        (key, "accuracy"))
                if window == "train":
                    grad = test["backward"]
                    require(grad["pass"] and len(grad["grad_rel"]) == 3 and
                            max(grad["grad_rel"]) < .05, (key, "training"))
                us, mhz, tf, peak = rate(row, window, key)
                details.append([title, key, f"{us:.3f}", f"{mhz:g}", f"{tf:.3f}", f"{peak:.3f}",
                                f"{100*tf/87.9:.2f}%", f"{100*tf/peak:.2f}%"])
            best, backend = min((median(a), k) for k, a in times.items() if not k.startswith("v"))
            self_us = median(times["v2"])
            speed.append([title, *[f"{median(times[k]):.3f}" if k in times else "—" for k in names],
                          f"{best/self_us:.3f}×"])
            if window == "train" or shape == (8, 256, 4096, "bf16"):
                featured.append(["FA v2 · " + title, f"{self_us:.3f}", backend, f"{best:.3f}",
                                 f"{best/self_us:.3f}×"])
    require(not expected, expected)
    ratios = [rate(row, win, key) for row in rows for win in ("forward", "train") if win in row
              for key in row[win]["us"]]
    highest = max(100*tf/peak for _,_,tf,peak in ratios)
    low, high = min(x[1] for x in ratios), max(x[1] for x in ratios)
    nominal = sum(tf > 87.9 for _,_,tf,_ in ratios)
    block = table(["形状", *names, "最快外部 / v2"], speed)
    block += ["### 逐窗口时钟与利用率", "",
              "有效 FLOP 为 4HD×N(N+1)/2，前反向乘三。标称 87.9 TFLOP/s，实测分母为 "
              "70×512×窗口中位 MHz/10⁶ TFLOP/s。动态时钟可高于标称 Boost，故标称列可能超过 100%。"
              "保留全部时钟和原始值，未截断。", "",
              f"{len(ratios)} 个结果中有 {nominal} 个高于标称值，实测窗口中位频率为 "
              f"{low:g}–{high:g} MHz。按对应频率换算，最高利用率为 {highest:.2f}%。", ""]
    block += table(["形状", "实现", "μs", "MHz", "TFLOP/s", "时钟峰值", "标称 MFU", "时钟 MFU"], details)
    block += ["### 调用限制与精度排除", "", *(failures or ["所有探测均通过。"]), ""]
    return block, featured


def validate_error(row):
    require(0 <= row["max_abs"] < math.inf and 0 <= row["rel_l2"] < .05 and
            .999 < row["cosine"] < 1.00001, ("cumulative error", row))


def error_text(row):
    return f"{row['max_abs']:.4g} / {row['rel_l2']:.4g} / {row['cosine']:.7f}"


def precision_report():
    rows = read(RAW / "precision.json")
    trials = {(r["length"], r["grid"], r["mode"]): r for r in rows}
    require(len(trials) == len(rows) == 16, "rounding probe")
    details = []
    for n, grid in [(128, False), (4096, False), (4096, True), (32768, False), (32768, True)]:
        row = [str(n) + (" 栅格" if grid else " 文本")]
        for mode in ("b", "r", "h", "rh"):
            if n == 32768 and "h" not in mode:
                row.append("—")
                continue
            r = trials[n, grid, mode]
            if mode == "h":
                validate_error(r)
            if n == 4096 and mode in ("b", "r"):
                require(r["cosine"] <= .999, "lost counterexample")
            row.append(f"{r['cosine']:.7f}")
        details.append(row)
    return ["### 反例 · 写 FP8 前的舍入", "",
            "TP1 真权重单独诊断，表内为第十层对 FP32 的余弦。b 沿用 BF16 中间值，"
            "r 提高 HC 混合与残差累积精度，h 只提高 QKV 投影输出精度，rh 同时使用两项。"
            "4K 的 b 和 r 均低于 0.999，不计性能。32K 只复查两种过线方法。"
            "这里没有把诊断数据混入主表。", "",
            *table(["输入", "b", "r", "h", "rh"], details),
            "正式三栈均选 h。FP8 预填充以 BF16 激活和 BF16 矩阵相乘，保留 FP32 累加值，"
            "转 FP16 送入前处理，在旋转前按 FP16 舍入。Q、Gate 转回 BF16。"
            "这减少了写页前的二次舍入误差，相关转换都在计时内。"
            "BF16 页池及解码新行仍按 BF16 处理。该精度选择只用于十层基准。", ""]



def tier1():
    runs = sorted((RAW / "tier1").glob("*.json"))
    require(len(runs) == 9, "incomplete TP/grid matrix")
    weights = read(RAW / "weights.json")
    require(weights["synthetic"] is False and len(weights["sha256"]) == 110, "real weights")
    for key, sha in weights["sha256"].items():
        require(re.fullmatch("[a-f0-9]{64}", sha) and "/" not in key, "weight digest")
    shapes = set()
    for tp, n, fp in product((1, 2), (4096, 32768), (False, True)):
        for grid in (False, True):
            shapes.add(("A", tp, n, grid, fp, 1, 16))
        shapes.add(("B", tp, n, False, fp, 1, 16))
    for b, fp in product((1, 4), (False, True)):
        shapes.add(("C", 2, 32768, False, fp, b, 16))
        for p in (1, 16):
            shapes.add(("B", 2, 131072, False, fp, b, p))
    time_rows, parts, quality, head, exclusions = [], [], [], [], []
    ratios = {}
    for path in runs:
        run = read(path)
        require(run["weights"] == weights and run["started"] < run["ended"], path)
        for row in run["rows"]:
            shape = tuple(row[k] for k in ("stage", "tp", "length", "grid", "fp8", "b", "page"))
            require(shape in shapes, ("unexpected", shape))
            shapes.remove(shape)
            stage, tp, n, grid, fp, b, p = shape
            label = (f"{stage} TP{tp} L{n} B{b} P{p} " + ("E4M3" if fp else "BF16")
                     + (" 栅格" if grid else ""))
            ref = row["fp32"]
            compare = row["against_v2"]
            labels = (["v2", "cudnn", "cudnn_aten", "fa4", "ragged", "sdpa"] if stage == "A" else
                      ["v2", "xqa", "tc", "triton"])
            valid = set(row["parts_us"])
            wanted = set(labels) - ({"xqa"} if p == 1 else set())
            require(valid | set(row["rejected"]) == wanted and
                    not valid.intersection(row["rejected"]) and "v2" in valid, shape)
            require(wanted - {"cudnn"} <= valid, ("missing comparable backend", shape))
            require(valid <= set(ref) <= wanted and set(compare) == set(ref) - {"v2"}, "accuracy set")
            validate_error(row["mtp"])
            if fp:
                require(.99 < row["vs_bf16"]["cosine"] < 1.00001, "fp8 vs bf16")
            else:
                require(row["vs_bf16"] is None, "wrong reference")
            for k in valid:
                for stats in ([ref[k]] if k == "v2" else [ref[k], compare[k]]):
                    require(len(stats) == 10, "ten layers")
                    for r in stats:
                        validate_error(r)
            for key, why in row["rejected"].items():
                exclusions.append(f"- {label} · {key} · " + why.replace("\n", " ").replace("`", "'"))
            for key in labels:
                if key not in valid:
                    continue
                blocks = row["parts_us"][key]
                fields = ("qkv", "o", "prep", "attention", "hc_gate")
                require(len(blocks) == 3 and all(set(x) == set(fields) for x in blocks), "parts")
                parts.append([label, key, *[f"{samples([x[k] for x in blocks], 3):.2f}" for k in fields]])
            for w in (["warm"] if stage == "A" else ["cold", "graph"]):
                values = row[w + "_us"]
                require(set(values) == valid, "inconsistent windows")
                us = {k: samples(v, 6 if stage == "A" else 12) for k, v in values.items()}
                industry = [k for k in labels[1:-1] if k in us]
                require(industry, ("no strong baseline", shape))
                best = min(industry, key=us.get)
                def fmt(k):
                    return f"{us[k]:.2f}" if k in us else "—"
                name = label + " " + w
                ratios.setdefault((stage, w), []).append(us[best] / us["v2"])
                speed = f"{us[best]/us['v2']:.3f}×"
                time_rows.append([name, *[fmt(k) for k in ("v2", "cudnn", "cudnn_aten", "fa4", "ragged",
                                                           "xqa", "tc", labels[-1])], best, speed])
                if w != "cold":
                    quality.append([label, error_text(ref["v2"][-1]), best, error_text(compare[best][-1]),
                                    f"{row['vs_bf16']['cosine']:.7f}" if fp else "—",
                                    f"{row['mtp']['cosine']:.7f}"])
                if (tp == 2 and not grid and p == 16 and w != "cold" and
                        ((stage == "A" and n == 4096 and not fp) or
                         (stage == "B" and n == 131072 and b == 4) or
                         (stage == "C" and b == 1 and fp))):
                    head.append([name, fmt("v2"), best, fmt(best), speed])
    require(not shapes, ("missing", shapes))
    lines = ["## 十层注意力子系统", "",
             "A 是整段因果 Prefill，B 追加一行，C 验证两行。B、C 的 L 是追加前的长度。"
             "单卡 TP2 取 rank 0 分片，没有跨卡归约。十层从固定种子的激活出发，沿四路 HC 递推。"
             "各路线统一关闭 BF16 GEMM 的低精度中间归约。草稿层从该行的十层输出另做一次独立对拍，"
             "耗时不混入十层。权重键名和完整 BF16 字节摘要见 [清单](../records/qwen4/weights.json)。", "",
             "每列是十层总时间中位数，单位 μs。v2 含前处理 v1，工业栈含 SGLang 融合与 C++ 写页。"
             "分离栈在 A 用 Default SDPA，在 B/C 用 Triton，C 按行推进。TC 的两行验证用因果 paged prefill。"
             "最快工业 / 本项目大于 1 表示本项目更快。清 L2 的 eager 与单张图重放分列。", ""]
    wins = []
    for (phase, window), speeds in sorted(ratios.items()):
        wins.append([phase, window, len(speeds), sum(r > 1 for r in speeds),
                     f"{min(speeds):.3f}×", f"{median(speeds):.3f}×", f"{max(speeds):.3f}×"])
    lines += table(["阶段", "窗口", "点数", "耗时更短", "最低", "比值中位数", "最高"], wins)
    lines += ["按未取整的中位耗时逐点比较。不同长度权重相同，统计不代表生产流量分布。"
              "没有用置信区间检验，接近 1 的差值不宜判为稳定优势。", ""]
    lines += table(["输入", "v2", "cuDNN", "ATen", "FA4", "Ragged", "XQA", "TC", "分离栈", "最快工业", "倍数"], time_rows)
    lines += ["### 第十层累计误差", "",
              "各单元依次是最大绝对差、相对 L2、余弦。每层相对 L2 < 0.05 且余弦 > 0.999。"
              "FP32 基准在相同历史上独立重算新行，FP8 路径的新增 KV 也按 E4M3 舍入。"
              "两种池的末态余弦另核对 > 0.99。每层结果和所有工业对照见 [原始输出](../records/qwen4/tier1/)。", ""]
    lines += table(["输入", "对 FP32", "对照", "对工业栈", "FP8 对 BF16 余弦", "草稿层余弦"], quality)
    lines += precision_report()
    lines += ["### 分阶段时间", "", "额外插桩三次，各列取中位 μs。HC 包含归一化、混合和残差注入。"
              "A 的 FP8 页回读转 BF16 归入注意力列。分段计时开销及中位数性质使各项之和可能不同于总时间。", ""]
    lines += table(["输入", "栈", "QKV", "O", "前处理", "注意力", "HC 与 Gate"], parts)
    lines += ["### 未计入比较的组合", "", *(exclusions or ["所有计划内组合均通过。"]), ""]
    def wins_for(key):
        values = ratios[key]
        return f"{sum(r > 1 for r in values)}/{len(values)}"
    conclusion = (f"对各点最快工业栈，A 耗时更短的点数为 {wins_for(('A', 'warm'))}，"
                  f"B 与 C 在图回放下分别为 {wins_for(('B', 'graph'))} 和 {wins_for(('C', 'graph'))}。"
                  "小幅差异需结合原始样本解读。")
    return lines, sorted(head), conclusion


def first_delta(a, b):
    require(len(a) == len(b) == 64 and all(type(x) is int and x >= 0 for x in a+b),
            "incomplete greedy output")
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def whole():
    configs, answers, latencies = {}, {}, {}
    logs, snippets, deltas = [], [], []
    prompts = {}
    roots = set()
    for tag in ("tk", "triton", "flashinfer", "qsa"):
        run = read(RAW / "whole" / (tag + ".json"))
        require(run["route"] == tag and run["flashinfer_workspace"] == 64 << 20, "unexpected route")
        require(run["sglang"] in (RAW/"environment.md").read_text().splitlines(), "engine revision")
        roots.add(run["sglang"])
        config = run["config"].copy()
        backend = config.pop("attention_backend")
        require(backend == ("flashinfer" if tag == "flashinfer" else "triton"), backend)
        require(config["tp_size"] == 2 and config["disable_radix_cache"] and
                .90 <= config["mem_fraction_static"] <= .92, "engine conditions")
        if tag != "qsa":
            require(config["disable_cuda_graph"] is False, "graph coverage")
            require(config["page_size"] == 1 and config["kv_cache_dtype"] == "bf16", "KV format")
            configs[tag] = config
        for rank in range(2):
            events = [x for x in run["workers"] if x["rank"] == rank]
            layers = [x for x in events if "layer" in x]
            require(all(x["qsa"] == (tag == "qsa") and (tag == "qsa" or not x["fp4_round_trip"])
                        for x in layers), "dense route")
            for group in ([x for x in layers if x["grid"] and x["axes"] == 2],
                          [x for x in layers if x["decode"] and x["graph"] != config["disable_cuda_graph"]]):
                require({x["layer"] for x in group} == set(range(3, 40, 4)), "missing layer")
            lengths = [512, 576, 2048] if tag == "qsa" else [512, 576, 2048, 8192]
            for length in lengths:
                require({x["layer"] for x in layers if x["n"] == length and not x["decode"]} ==
                        set(range(3, 40, 4)), ("missing prefill", length))
            if not config["disable_cuda_graph"]:
                require(any(x.get("replay") for x in events), "missing graph replay")
        mode = "eager" if config["disable_cuda_graph"] else "graph"
        peaks = run["peak_mib"]
        require(len(peaks) == 2 and all(0 < x <= 16384 for x in peaks), "invalid memory")
        lengths = [512, 576, 2048] if tag == "qsa" else [512, 576, 2048, 8192]
        require([x["n"] for x in run["cases"]] == lengths, "prompt matrix")
        for case in run["cases"]:
            n = case["n"]
            require(re.fullmatch("[a-f0-9]{64}", case["prompt_sha256"]), "prompt digest")
            require(case["grid"] == (n == 576) and
                    prompts.setdefault(n, case["prompt_sha256"]) == case["prompt_sha256"], "input IDs")
            trials = case["trials"]
            require(len(trials) == 3, "repeats")
            for trial in trials:
                ticks = trial["ticks"]
                require(ticks[0][0] == 1 and ticks[-1][0] == 64 and
                        all(x[0] < y[0] and x[1] <= y[1] for x, y in zip(ticks, ticks[1:])),
                        "broken stream")
                require(trial["ttft_ms"] == ticks[0][1] and
                        math.isclose(trial["tpot_ms"], (ticks[-1][1]-ticks[0][1])/63),
                        "incorrect latency")
            ttft, tpot = (samples([r[key] for r in trials], 3) for key in ("ttft_ms", "tpot_ms"))
            latencies[n, tag] = ttft, tpot
            seqs = [t["ids"] for t in trials]
            if tag == "tk":
                answers[n] = seqs
            delta = [first_delta(x, y) for x, y in zip(answers[n], seqs)]
            diffs = "/".join("同" if d is None else str(d+1) for d in delta)
            stable = sum(s == seqs[0] for s in seqs)
            if tag != "tk":
                first = delta[0]
                pair = "全同" if first is None else f"{answers[n][0][first]} / {seqs[0][first]}"
                deltas.append([n, tag, sum(x[0] == y[0] for x,y in zip(answers[n], seqs)),
                               delta.count(None), pair])
            logs.append([n, tag, mode, f"{ttft:.2f}", f"{tpot:.3f}", f"{1000/tpot:.2f}",
                         f"{peaks[0]} / {peaks[1]}", diffs, f"{stable}/3"])
            if n <= 2048:
                answer = case["text"].split("</think>")[-1]
                text = " ".join(answer.strip().split()).replace("*", "").replace("<", "&lt;").replace("`", "'")
                snippets.append(f"- {n} · {tag} · 首 ID {seqs[0][0]} · {text[:160]}")
    require(len(roots) == 1 and configs["triton"] == configs["tk"] == configs["flashinfer"],
            "different engine conditions")
    head = []
    for n in prompts:
        ttft, tpot = latencies[n, "tk"]
        for backend in ("triton", "flashinfer"):
            ft, pt = latencies[n, backend]
            head.append([n, backend, f"{ttft:.2f}", f"{ft-ttft:+.2f}", f"{tpot:.3f}",
                         f"{pt-tpot:+.3f}", f"{pt/tpot:.3f}×"])
    diagnostics = read(RAW / "diagnostics.json")
    require(diagnostics["qsa_tilelang_cold_jit"] and
            diagnostics["flashinfer_default_workspace_8192"], "cold run diagnostics")
    lines = ["## 35B TP2 整模", "",
             f"SGLang `{roots.pop()}`，单请求，关闭前缀缓存。三条稠密路线固定 BF16 页池、P1、贪心 "
             "64 tokens。四进程均将 FlashInfer 工作区设为 64 MiB。流式首 token 计入 TTFT，后 63 个间隔计算 TPOT。576 行包含三轴位置探针，"
             "没有输入图像。QSA 沿用默认 KV 策略，只作短文本对照。", "",
             "首次整模试跑的 [诊断摘录](../records/qwen4/diagnostics.json) 保留两项限制。"
             "FlashInfer 默认工作区在 8K 遇到显存不足，缩小工作区后四路线全部重跑。"
             "原生 QSA 冷编译时上游 TileLang 在两处 logits 写入报告潜在数据竞争，"
             "未判定是否为误报。这里只核对观测到的回答，未验证该外部核的并发安全。", "",
             "每个长度预热一次，记录三次中位数。分歧列是逐轮相对 tk 首个不同 ID 的位置，从 1 开始。"
             "同表示 64 个 ID 全同。自洽列为与本路线首轮完全一致的次数。显存是加载与生成期间"
             "两卡各自的 nvidia-smi 采样峰值，单位 MiB。", ""]
    lines += table(["输入", "路线", "模式", "TTFT ms", "TPOT ms", "tok/s", "显存", "首分歧", "自洽"], logs)
    lines += ["### 与注入版的输出对拍", "",
              "一致次数按同序号的三次请求配对。最后一列记录首轮第一次分歧处的两个 token ID，"
              "顺序为注入版和对照。即使首 ID 一样也可能只命中了统一的生成格式。", ""]
    lines += table(["输入", "对照", "首 ID 同轮数", "整串同轮数", "首轮分歧 ID"], deltas)
    lines += ["### 短请求首轮输出", "",
              "问题是三角形有几条边。下列节选去掉模型的思考标签与标签内文本，原始 ID 按完整 64 个比较。"
              "QSA 的预算是 2048，输入恰好 2048 时仅首步在预算内。默认缓存数值路径仍有差异。", "",
              *snippets, "",
              "同一路线的自洽列低于 3/3 表示重复执行本身也发生了差异。贪心采样固定选取最高分，"
              "没有强制底层矩阵积、归约和 MoE 选择完全确定。未保存全量 logits，不能定位首次变化的层。"
              "同一首 ID 不能证明全文一致，生成分歧之后的 token 前缀不同。"
              "TTFT 与 TPOT 是请求级观测，不能用有分歧的序列声称同轨迹算子提速。"
              "10 层全注意力之外还有 30 层 GDN、40 层 MoE、PLE 与跨卡通信。"
              "设被替换路径原占比为 f、局部加速比为 s，理想整模加速比为 1 / (1 − f + f / s)。"
              "未单独测量整模内的 f，且真实路由还需整理页表，十层与整模的倍数不能直接相乘。", ""]
    summary = []
    for tag in ("triton", "flashinfer"):
        comparisons = [d for d in deltas if d[1] == tag]
        count = 3 * len(comparisons)
        first = sum(d[2] for d in comparisons)
        exact = sum(d[3] for d in comparisons)
        summary.append(f"对 {tag}，首 ID 一致 {first}/{count}，全串一致 {exact}/{count}。")
    return lines, head, "".join(summary)


def micro(head):
    fd, prep = m3.matrix(m3.FD, True), m3.matrix(m3.OP, False)
    for row, tk, refs, text in [
            (fd[((131072,)*4, 32, 4, 128, 16, False, 1)], "v2",
             ("xqa", "tc", "triton"), "FD v2 · D128 B4 L128K P16 BF16"),
            (prep[(1, 8, False)], "v1", ("strong",), "前处理 v1 · T1 8/1 BF16")]:
        us = m3.timing(row, tk, "graph")
        comp, baseline = min((m3.timing(row, k, "graph"), k) for k in refs)
        head.append([text, f"{us:.3f}", baseline, f"{comp:.3f}", f"{comp/us:.3f}×"])


def render():
    sources = read(RAW / "sources.json")
    expected = {p.relative_to(ROOT).as_posix() for p in (ROOT / "bench/qwen4").rglob("*.py")}
    require(set(sources) == expected | {"tests/qwen4_check.py", "CMakeLists.txt", "scripts/check_gpu.sh"},
            "source coverage")
    for name, sha in sources.items():
        require(digest(ROOT/name) == sha, ("source drift", name))
    assertions = read(RAW / "checks.json")
    require(set(assertions) == {"smoke", "check", "audit", "synthetic"}, "test coverage")
    for group, entry in assertions.items():
        expected = "synthetic" if group == "synthetic" else "real"
        require(entry["contexts"] == entry["exit_code"] == 0 and
                "QWEN4 PASS 18 " + expected in entry["checks"], group)
    telemetry()
    clock, head = prefill()
    micro(head)
    tier, system, scope = tier1()
    engine, compare, agreement = whole()
    summary = ["## 算子与 Qwen4 实测", "",
               "RTX 5070 Ti。前两表取 CUDA 事件中位数，整模按流式到达时间计。倍数为对照耗时除以本项目耗时。"
               "FA 按同轮最快外部实现，FD 和前处理取 M3 图重放。strong 是 SGLang 融合加独立写页。", ""]
    summary += table(["单算子", "本项目 μs", "对照", "对照 μs", "倍数"], head)
    summary += ["十层 A 为预填充，B 为单步解码，C 为两行目标验证。只比同形状、同一权重和历史的完整流水线，"
                "包含投影与四路门控残差。TP2 这一层级取单卡本地分片。" + scope, ""]
    summary += table(["十层注意力", "本项目 μs", "最快工业", "对照 μs", "倍数"], system)
    summary += ["整模按相同 prompt 与采样设置入测。时间差为对照减本项目，正值表示节省。"
                + agreement + "有首分歧的请求只描述观察到的延迟，不能视为同轨迹加速。", ""]
    summary += table(["输入", "稠密对照", "本项目首包 ms", "首包差 ms", "本项目 TPOT ms",
                      "每 token 差 ms", "TPOT 比"], compare)
    intro = ["# M4 · 从 Prefill 强基线到 Qwen4 整模", "",
             "[复现步骤](BUILD.md) · [原理](study/S08_bench.md) · [调用链](coding/C08_bench.md) · "
             "[运行环境](../records/qwen4/environment.md) · [归档](../records/qwen4/) · [生成器](../scripts/m4_report.py)", ""]
    build = ["## 四架构", "", "default 保留冻结版编译条件，溢出仅出现在两份历史源码中。"
             "audit 仅对这两份翻译单元调整 ptxas 优化级别，不修改源码。性能表使用 default。"
             "除 sm_120 外只做编译复核。两套构建分别运行完整回归，见 [检查摘录](../records/qwen4/checks.json)"
             "和 [主机布局](../records/qwen4/host-layout.log)。", ""] + resource_report()
    pre = ["## Prefill 同轮比较", "", "单位 μs，每个后端先预热十次，再共同持续预热至少 2 秒，计时至少 1.5 秒且不少于三十轮。cuDNN 强制 SDPA 分派，cudnn_aten 直接请求相同库的底层算子，"
           "SDPA 使用框架默认分派，Ragged 和 TRT 分别调用 FlashInfer 的连续与分页接口。"
           "空白项对应未计划或下列限制。", "",
           "计时片段在 [采样](../records/qwen4/load.csv) 中用 Unix 时间戳和物理卡号关联。"
           "从同一文件复算整模显存，按 [上下文日志](../records/qwen4/contexts.log) 检查取卡与释放。", ""]
    return "\n".join(intro + summary + pre + clock + tier + engine + build), "\n".join(summary)


if __name__ == "__main__":
    doc, short = render()
    if sys.argv[1:] == ["--write"]:
        (ROOT / "doc/M4.md").write_text(doc)
        readme = ROOT / "README.md"
        before, after = readme.read_text().split(MARK)[::2]
        readme.write_text(before + MARK + "\n" + short + MARK + after)
    else:
        print(doc, end="")
