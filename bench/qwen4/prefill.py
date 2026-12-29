"""E55。单请求无前缀，所有实现共用 Q/K/V 和 FP32 判据。用 -m bench.qwen4.prefill 启动。"""
import argparse
from contextlib import nullcontext
import csv
import datetime
import json
import os
from pathlib import Path
import re
import statistics
import warnings
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

from bench.attention_m2 import native, oracle, verify, get_ops, inputs, reference, evaluate, step

CASES = [(1, 64, 4096, "bf16"), (32, 128, 4096, "bf16"), (32, 128, 16384, "bf16")]
CASES += [(h, 256, n, dt) for h in (8, 16) for dt in ("bf16", "fp16")
          for n in ((1024, 4096, 16384, 32768) if dt == "bf16" else (4096,))]
EXTERNAL = ("cudnn", "sdpa", "fa4", "ragged", "trt")


def failure(error):
    # 外部 JIT 异常可能带有源码、模型与缓存路径。脱敏后保留异常类型与具体限制。
    causes = []
    while error and len(causes) < 3:
        message = re.sub(r"(?<!\w)/(?:[^\s/]+/)+[^\s]*", "<path>", str(error))
        causes.append(type(error).__name__ + ": " + message[:380])
        error = error.__cause__
    return " <- ".join(causes)


def plan(tag, n, h, hk, d, dtype):
    """静态数据只建一次。返回的闭包接受动态张量，可直接接收上一层的真实结果。"""
    if tag == "cudnn_aten":
        # 明确分列 ATen 直调与强制 SDPA。前者可区分框架分派限制和底层执行计划限制。
        op = torch.ops.aten._scaled_dot_product_cudnn_attention.default

        def direct(q, k, v):
            tensors = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
            return op(*tensors, None, False, 0., True)[0][0].transpose(0, 1)
        return direct
    if tag in ("sdpa", "cudnn"):
        def attention(q, k, v):
            context = sdpa_kernel(SDPBackend.CUDNN_ATTENTION) if tag == "cudnn" else nullcontext()
            with context:
                tensors = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
                out = sdpa(*tensors, is_causal=True, enable_gqa=h != hk)
                return out[0].transpose(0, 1)
        return attention
    if tag.startswith("v"):
        op = get_ops(tag).flash_fwd
        if d == 64:
            return lambda q, k, v: op(q.transpose(0, 1), k.transpose(0, 1),
                                       v.transpose(0, 1), True)[0].transpose(0, 1)
        return lambda q, k, v: op(q[None], k[None], v[None], True)[0][0]
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    if tag == "fa4":
        from sglang.kernels.ops.attention.flash_attention_v4_sm120 import flash_attn_varlen_func

        def fa4(q, k, v):
            result = flash_attn_varlen_func(q, k, v, cu, cu, max_seqlen_q=n, max_seqlen_k=n,
                                           causal=True)
            return result[0] if isinstance(result, tuple) else result
        return fa4
    import flashinfer
    workspace = torch.zeros(128 << 20, device="cuda", dtype=torch.uint8)
    if tag == "ragged":
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
        wrapper.plan(cu, cu, h, hk, d, causal=True, q_data_type=dtype, kv_data_type=dtype)
        return wrapper.run
    if tag != "trt" or n % 16:
        raise ValueError("TRT probe requires complete pages of 16")
    from flashinfer.prefill import trtllm_batch_context_with_kv_cache
    pages = torch.arange(n // 16, dtype=torch.int32, device="cuda")[None]

    def trt(q, k, v):
        cache = (k.view(-1, 16, hk, d), v.view(-1, 16, hk, d))
        return trtllm_batch_context_with_kv_cache(q, cache, workspace, pages, cu[1:],
                                                  n, n, d**-.5, 1., 1, cu, cu,
                                                  kv_layout="NHD", causal=True)
    return trt


def clock_rows(path, card, start, end):
    # nvidia-smi 与此进程共用主机时区。保留窗口内全部采样，不按高频或利用率筛选。
    with path.open() as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            stamp = datetime.datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if start <= stamp <= end and int(row["index"]) == card:
                yield [stamp, int(row["sm_clock_mhz"]), int(row["util.gpu_pct"])]


def measure(ops, load):
    for call in ops.values():
        for _ in range(10):
            call()
    torch.cuda.synchronize()
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    b.record()
    b.synchronize()
    samples = {key: [] for key in ops}
    keys = list(ops)
    # 驱动可能数百毫秒后才更新 SM 频率。每个窗口先给所有后端同样的持续负载，
    # 再按固定墙钟长统计全部采样，不能事后筛选高频点。
    warm = time.monotonic()
    while time.monotonic() - warm < 2.0:
        for key in keys:
            ops[key]()
        torch.cuda.synchronize()
    i, start = 0, time.time()
    while i < 30 or time.time() - start < 1.5:
        for key in keys[i % len(keys):] + keys[:i % len(keys)]:
            a.record()
            ops[key]()
            b.record()
            b.synchronize()
            samples[key].append(a.elapsed_time(b) * 1000)
        i += 1
    end = time.time()
    card = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[torch.cuda.current_device()])
    clocks = list(clock_rows(load, card, start, end))
    assert len(clocks) >= 3, "sample clocks at 100 ms or faster"
    return dict(us=samples, start=start, end=end, clocks=clocks, card=card)


def run(index, load):
    h, d, n, name = CASES[index]
    hk = max(1, h // 8)
    dt = torch.bfloat16 if name == "bf16" else torch.float16
    seed = 4204 if d == 64 else 6600 + index
    if d == 64:
        xs, g = inputs(1, n, n, seed)
        ref = reference(xs, g, True)
        tensors = [x.detach().transpose(0, 1) for x in xs]
        want = [x.transpose(0, 1) for x in ref[:2]]
    else:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        tensors = [torch.randn(n, heads, d, device="cuda", dtype=dt, generator=gen)
                   for heads in (h, hk, hk)]
        want = oracle(*tensors)
    result = dict(h=h, hk=hk, d=d, n=n, dtype=name, seed=seed, sm=torch.cuda.get_device_properties(0).multi_processor_count,
                  cudnn=torch.backends.cudnn.version(), checks={}, rejected={})
    calls, train = {}, {}
    versions = ("v0", "v1", "v2") if d == 64 else ("v2",)
    for tag in versions + EXTERNAL + (("cudnn_aten",) if d == 256 else ()):
        hints = []
        try:
            fn = plan(tag, n, h, hk, d, dt)
            with warnings.catch_warnings(record=True) as hints:
                warnings.simplefilter("always")
                value = fn(*tensors)
            torch.cuda.synchronize()
            result["checks"][tag] = verify(value, None, want, dt)
            calls[tag] = lambda op=fn: op(*tensors)
        except Exception as exc:
            if tag in versions or tag == "sdpa":
                raise
            torch.cuda.synchronize()
            note = str(hints[-1].message).split(" (Triggered")[0] if hints and tag == "cudnn" else ""
            result["rejected"][tag] = failure(exc) + (" · " + failure(RuntimeError(note)) if note else "")
            continue
        if d == 64 and (tag in versions or tag in ("sdpa", "cudnn")):
            def adapt(q, k, v, causal, op=fn):
                return op(*(x.transpose(0, 1) for x in (q, k, v))).transpose(0, 1)
            grad = native(tag, True) if tag in versions else adapt
            result["checks"][tag]["backward"] = evaluate(xs, g, True, ref, tag, grad)
            train[tag] = lambda op=grad: step(op, xs, g, True, True)
    result["forward"] = measure(calls, load)
    if train:
        result["train"] = measure(train, load)
    for key, call in calls.items():
        verify(call(), None, want, dt)
    for key, call in train.items():
        for a, b in zip(call(), ref[2:]):
            assert float((a.float()-b).abs().max() / (b.abs().max()+.001)) < .05
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--load", required=True, type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.out.open("x") as f:
        for i in range(len(CASES)):
            data = run(i, args.load)
            print(json.dumps(data, allow_nan=False), file=f, flush=True)
            print(i, CASES[i], data["rejected"],
                  {k: round(statistics.median(v), 2) for k, v in data["forward"]["us"].items()},
                  flush=True)
