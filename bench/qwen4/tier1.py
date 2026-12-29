"""真权重三栈轮换。A 填页，B 消费真实历史，C 在同一前缀上验证两行。"""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
import time

import torch
from bench.qwen4.chain import Case
from bench.qwen4.prefill import failure
from bench.qwen4.weights import load


def metrics(got, want):
    # 分段累加，避免在长历史上同时展开多个 FP32 差值张量。
    values = []
    for a, b in zip(got.split(2048), want.split(2048)):
        a, b = a.float().reshape(-1), b.float().reshape(-1)
        delta = a - b
        values.append(torch.stack((delta.abs().max(), delta.square().sum(),
                                   a.square().sum(), b.square().sum(), (a*b).sum())))
    buf = torch.stack(values).double()
    high, diff, aa, bb, ab = torch.cat([buf[:, :1].amax(0), buf[:, 1:].sum(0)]).tolist()
    return dict(max_abs=high, rel_l2=(diff / bb)**.5, cosine=ab / (aa*bb)**.5)


def passes(r):
    return r["rel_l2"] < .05 and r["cosine"] > .999


def names(case):
    if not case.history:
        return ["v2", "sdpa", "cudnn", "cudnn_aten", "fa4", "ragged"]
    return ["v2", "triton", "tc"] + (["xqa"] if case.page == 16 else [])


def prepare(case):
    plans, rejected = {}, {}
    for tag in names(case):
        try:
            attn = case.executor(tag)
            case.layer(case.hidden, 0, tag, attn)
            torch.cuda.synchronize()
            plans[tag] = attn
        except Exception as e:
            if tag == "v2":
                raise
            torch.cuda.synchronize()
            rejected[tag] = failure(e)
    return plans, rejected


def assess(case, plans):
    # 各自递推自己的残差。逐层累计误差包括线性层和门控。相同历史的新槽每次均重新覆盖。
    states = dict.fromkeys(plans, case.hidden)
    fp32 = case.hidden.float()
    stats = {key: [] for key in plans}
    pairs = {key: [] for key in plans if key != "v2"}
    for i in range(10):
        fp32 = case.layer(fp32, i, "fp32", None)
        for key in plans:
            states[key] = case.layer(states[key], i, key, plans[key])
            stats[key].append(metrics(states[key], fp32))
            if key != "v2":
                pairs[key].append(metrics(states["v2"], states[key]))
    return states, stats, pairs


def event():
    return torch.cuda.Event(enable_timing=True)


def profile(case, key, plan):
    """分段事件单独跑一遍，不把插桩成本放进主比较。"""
    rows = []
    for _ in range(3):
        markers = [event() for _ in range(71)]
        labels = []

        def mark(label):
            labels.append(label)
            markers[len(labels)].record()
        markers[0].record()
        case.run(key, plan, mark)
        markers[-1].synchronize()
        parts = {}
        for label, a, b in zip(labels, markers, markers[1:]):
            parts[label] = parts.get(label, 0) + a.elapsed_time(b) * 1000
        rows.append(parts)
    return rows


def rotate(calls, repeats, cold=False):
    # L2 清扫在同一流中排在起点事件之前，每个调用都执行一次。
    flush = torch.empty(128 << 20, dtype=torch.uint8, device="cuda") if cold else None
    a, b = event(), event()
    keys = list(calls)
    samples = {key: [] for key in calls}
    for call in calls.values():
        for _ in range(3):
            call()
    torch.cuda.synchronize()
    for i in range(repeats):
        for key in keys[i % len(keys):] + keys[:i % len(keys)]:
            if cold:
                flush.fill_(i)
            a.record()
            calls[key]()
            b.record()
            b.synchronize()
            samples[key].append(a.elapsed_time(b) * 1000)
    return samples


def graphs(case, plans, expected):
    result, held = {}, []
    for key, plan in plans.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = case.run(key, plan)
        graph.replay()
        torch.testing.assert_close(out, expected[key], rtol=0, atol=0)
        held.append((graph, out, expected[key]))
        result[key] = graph.replay
    times = rotate(result, 12)
    for graph, out, ref in held:
        graph.replay()
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    return times


def benchmark(case, bf16, check_only=False):
    plans, rejected = prepare(case)
    expected, stats, pairs = assess(case, plans)
    out = expected["v2"]
    comparison = metrics(out, bf16) if bf16 is not None else None
    result = dict(fp32=stats, against_v2=pairs, rejected=rejected, vs_bf16=comparison)
    for key in list(plans):
        if not all(map(passes, stats[key])) or key in pairs and not all(map(passes, pairs[key])):
            rejected[key] = "accuracy"
            del plans[key]
    if "v2" not in plans:
        raise AssertionError(("v2", stats["v2"]))
    if comparison:
        assert comparison["cosine"] > .99, comparison
    if not check_only:
        result["parts_us"] = {key: profile(case, key, op) for key, op in plans.items()}
        calls = {key: lambda k=key: case.run(k, plans[k]) for key in plans}
        if case.history:
            result["cold_us"] = rotate(calls, 12, cold=True)
            result["graph_us"] = graphs(case, plans, expected)
        else:
            result["warm_us"] = rotate(calls, 6)
        for key, call in calls.items():
            torch.testing.assert_close(call(), expected[key], rtol=0, atol=0)
    # B/C 共用上一阶段 v2 真实填入的缓存。最后一次显式重跑避免误用轮换的末项。
    final = case.run("v2", plans["v2"])
    torch.testing.assert_close(final, out, rtol=0, atol=0)
    draft = case.layer(final, 10, "v2", plans["v2"])
    draft_ref = case.layer(final.float(), 10, "fp32", None)
    result["mtp"] = metrics(draft, draft_ref)
    assert passes(result["mtp"])
    return result, final


def run_family(tp, length, grid, weights, emit, check_only=False):
    # 每组先 BF16 后 FP8。跨精度只保留用于余弦比较的末层结果。
    baseline = {}
    for fp8 in (False, True):
        prefix = Case(weights, tp, length, fp8, grid)
        common = dict(tp=tp, length=length, grid=grid, fp8=fp8)

        def run(case, stage):
            key = (stage, case.batch, case.page)
            result, out = benchmark(case, baseline.pop(key, None), check_only)
            if not fp8:
                baseline[key] = out
            emit(dict(common, stage=stage, b=case.batch, page=case.page, **result))
        if length != 131072:
            run(prefix, "A")
        else:
            # 128K 是 B 的真前缀，不计入 A 强基线表。仍须逐层生成，禁止用随机 KV。
            plan = prefix.executor("v2")
            x = prefix.run("v2", plan)
            draft = prefix.layer(x, 10, "v2", plan)
            assert torch.isfinite(draft).all()
            del x, draft, plan
        if grid and not check_only:
            continue
        shapes = [(1, 16, 1)]
        if tp == 2 and (length == 131072 or check_only):
            shapes = [(b, p, 1) for b in (1, 4) for p in (1, 16)]
        if tp == 2 and (length == 32768 or check_only):
            shapes += [(b, 16, 2) for b in (1, 4)]
        for b, page, m in shapes:
            case = Case(weights, tp, m, fp8, batch=b, page=page, prefix=prefix)
            run(case, "C" if m == 2 else "B")
            del case
        del prefix
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--tp", type=int, choices=[1, 2], required=True)
    ap.add_argument("--length", type=int, choices=[4096, 32768, 131072], required=True)
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    # BF16 是存储类型。投影和 HC 的长 K 归约仍需 FP32 累加。
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_stream(torch.cuda.Stream())
    weights, info = load(args.tp)
    result = dict(weights=info, started=time.time(), rows=[])

    def emit(row):
        result["rows"].append(row)
        times = row.get("warm_us", row.get("graph_us"))
        print(row["stage"], row["b"], row["page"], row["fp8"], row["rejected"],
              {k: round(median(v), 3) for k, v in times.items()}, flush=True)
    run_family(args.tp, args.length, args.grid, weights, emit)
    result.update(ended=time.time(), peak_bytes=torch.cuda.max_memory_allocated())
    args.out.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
